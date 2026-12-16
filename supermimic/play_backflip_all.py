"""Five-policy G1 Play comparison. Fresh MuJoCo Warp rollouts, saved poses and MP4.
Commands: check, evaluate [--gpu N], render --folder <previous output>.
No training. Reference + E0/E1/E2/E3/E4, first-frame starts, synchronized video.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic')
TASK = 'SuperMimic-GenCoord-G1'
RUN_NAME = 'backflip_evaluation'
REVISIONS = {
    'supermimic': '5fb92297ab4fe3d86629d9f0c635334791bb0d5f',
    'mjlab_research': '379c55e88b1dec73f93943e524a879b2ebbf45c5',
}


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=str, allow_nan=False)
        handle.write('\n')


def package_versions():
    # MuJoCo 4's import remains `mujoco`, but this project's distribution is
    # `mujoco-core`; missing legacy metadata must not discard a finished report.
    result = {}
    for name in ('torch', 'numpy', 'mujoco', 'mujoco-core', 'mujoco-warp', 'warp-lang', 'wandb'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def configure_cache(output, gpu):
    cache = output / 'cache'
    mapping = {
        'TMPDIR': 'tmp', 'TORCHINDUCTOR_CACHE_DIR': 'inductor',
        'TRITON_CACHE_DIR': 'triton', 'XDG_CACHE_HOME': 'xdg',
        'CUDA_CACHE_PATH': 'cuda', 'TORCH_EXTENSIONS_DIR': 'torch_extensions',
        'WANDB_CACHE_DIR': 'wandb_cache', 'WANDB_DATA_DIR': 'wandb_data',
    }
    for variable, folder in mapping.items():
        destination = cache / folder
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(destination)
    os.environ['TEMP'] = os.environ['TMP'] = os.environ['TMPDIR']
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    os.environ['WANDB_MODE'] = 'offline'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


BASELINE = ROOT/'logs/lafan40_retrains/20261211_092634_562598'
WEIGHT_HASHES = {
    'actor.pt': '66916e36eb90603a1f1683c049ac0b406411d300f00a16834c6ec7fd6ebf900a',
    'world_model.pt': 'd2823919a6fb144fca341e5ce69414bb5fddecb12e8d3ef7d92f9fd20be486cf',
}
MOTIONS = [
    ('/mnt/data/GMR_Motion_Pipeline_full_lyxy/projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261213_training_adapt_trial_v2/supermimic_reference/cmu90_19_G1_50fps.npz',
     'be65fd7e171da057efe08946e399adfbd41435e02340359f6c0a0d711e80ae0b'),
    ('/mnt/data/GMR_Motion_Pipeline_full_lyxy/projects/06_multiple_backflips/outputs/unitree_g1/cmu_85_14/run_20261214_full_balanced_trial_v1/supermimic_reference/cmu85_14_G1_50fps.npz',
     '0816de1bec17a878236f920bba16c1d9f5f7056d44f60226a4845e78b054fe04'),
]

class PhysicsOverflowGuard:
    """Read flags after every sim data change, before env auto-reset clears them.

    Existing iteration-limit flags are recorded separately; all other overflow
    flags abort scoring. This uses the pinned sim's public data-listener hook.
    """

    def __init__(self, sim, flag_type):
        if not hasattr(sim.wp_data, 'overflow') or not hasattr(sim, 'add_data_listener'):
            raise RuntimeError('This simulator cannot expose overflow flags at physics substeps')
        self.sim = sim
        self.flags = flag_type
        self.solver_mask = int(flag_type.ITERATIONS) | int(flag_type.LS_ITERATIONS)
        self.fatal_mask = int(flag_type.ALL) & ~self.solver_mask
        self.checks = 0
        self.solver_limit_checks = 0
        self.seen_flags = 0
        self.last_failure = None

    def check(self):
        # numpy() synchronizes this small flag array with the GPU. It must run
        # at sim.step/forward notification, not only after env.step auto-resets.
        values = self.sim.wp_data.overflow.numpy().reshape(-1)
        self.checks += 1
        combined = 0
        for value in values:
            combined |= int(value)
        self.seen_flags |= combined
        self.solver_limit_checks += bool(combined & self.solver_mask)
        if not combined & self.fatal_mask:
            return
        members = getattr(self.flags, '__members__', {})
        names = [name for name, flag in members.items()
                 if name not in ('NONE', 'ALL') and int(flag) & combined & self.fatal_mask]
        self.last_failure = {
            'flags': names, 'combined_bitmask': combined,
            'world_indices': [i for i, value in enumerate(values) if int(value) & self.fatal_mask],
            'check_count': self.checks,
        }
        for name in ('ncollision', 'nacon', 'nefc'):
            array = getattr(self.sim.wp_data, name, None)
            if hasattr(array, 'numpy'):
                self.last_failure[name] = array.numpy().tolist()
        raise RuntimeError(f'Physics overflow; no score is valid: {self.last_failure}')

    def summary(self):
        return {'checks': self.checks, 'observed_bitmask': self.seen_flags,
                'solver_limit_checks': self.solver_limit_checks,
                'fatal_overflow_detected': self.last_failure is not None,
                'fatal_overflow': self.last_failure,
                'check_scope': 'Every step/forward/reset notification, including physics substeps before auto-reset',
                'solver_limit_note': 'ITERATIONS/LS_ITERATIONS retained at original limits and recorded, not treated as buffer overflow'}


import base64
import csv
import xml.etree.ElementTree as ET

XML = ROOT.parent/'mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml'
PREVIOUS = ROOT/'logs/backflip_evaluations/20261215_121150_303150/summary.json'


def encode(x, dtype='<f4'):
    return base64.b64encode(x.astype(dtype, copy=False).tobytes()).decode('ascii')


def mesh_assets(names, xml=XML):
    """Original visual geometry, expressed in each body's coordinate frame."""
    import numpy as np
    tree = ET.parse(xml)
    files = {a.get('name'): a.get('file') for a in tree.findall('asset/mesh')}
    parts = []
    for b in tree.findall('.//worldbody//body'):
        for g in b.findall("geom[@class='visual']"):
            if g.get('quat','1 0 0 0') != '1 0 0 0':
                raise ValueError('Unexpected mesh orientation')
            stl = xml.parent/'assets'/files[g.get('mesh')]
            raw = stl.read_bytes()
            n = int.from_bytes(raw[80:84],'little')
            if n*50+84 != len(raw):
                raise ValueError('Expected binary STL: '+str(stl))
            triangles = np.frombuffer(raw, dtype=[('normal','<3f'), ('p','<f4',(3,3)),('attr','<u2')],offset=84)['p']
            p = triangles.reshape(-1,3) + np.fromstring(g.get('pos','0 0 0'),sep=' ')
            # Snap only display vertices to a 0.1 mm grid, then index shared vertices.
            vertices, faces = np.unique(np.rint(p*10000).astype('<i2'),axis=0,return_inverse=True)
            parts.append(dict(i=names.index(b.get('name')),dark=g.get('material')=='black',
                              v=encode(vertices,'<i2'), f=encode(faces,'<u4')))
    if len(parts)<25:
        raise RuntimeError('G1 visual meshes missing')
    return parts


def reference_pose(command, model):
    """Use FK on the unmodified source poses. This never advances physics."""
    import numpy as np
    import mujoco
    ix = command.robot.indexing
    body = ix.body_ids.cpu().numpy()
    base = ix.free_joint_q_adr.cpu().numpy()
    joints = ix.joint_q_adr.cpu().numpy()
    motion = command.motion
    xyz, quat, q = [x.detach().cpu().numpy() for x in
                    (motion.root_pos_w,motion.root_quat_w,motion.joint_pos)]
    data = mujoco.MjData(model)
    ref = np.empty((len(xyz),len(body),7),dtype='<f4')
    for j in range(len(xyz)):
        data.qpos[base[:3]] = xyz[j]
        data.qpos[base[3:]] = quat[j]
        data.qpos[joints] = q[j]
        mujoco.mj_kinematics(model,data)
        ref[j,:,:3] = data.xpos[body]
        ref[j,:,3:] = data.xquat[body]
    if not np.isfinite(ref).all():
        raise RuntimeError('Invalid FK results')
    return ref


def evaluate(output, manifest, manifest_hash, checkpoint, seed, contact_capacity=256):
    import numpy as np
    import torch
    import mjlab.tasks  # noqa: F401
    import supermimic.tasks  # noqa: F401
    import mujoco_warp as mjw
    from mjlab.tasks.registry import load_env_cfg
    from mjlab.utils.torch import configure_torch_backends
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
    from supermimic.scripts.train_utils import create_env
    from supermimic.tasks.task_spec import build_actor_obs_td

    if not torch.cuda.is_available():
        raise RuntimeError('Selected GPU is not available')
    torch.manual_seed(seed)
    np.random.seed(seed)
    configure_torch_backends()
    # Reconstruct this known launch command, retaining all other pinned defaults.
    cfg = SuperMimicRunnerCfg()
    cfg.actor_obs, cfg.history_length, cfg.sampling_mode = 'proprio', 10, 'return'
    cfg.run_name, cfg.wandb_project = RUN_NAME, 'supermimic'
    cfg.max_iterations, cfg.log_interval, cfg.save_interval = 50000, 10, 4000
    weights = torch.load(checkpoint['source'], map_location='cpu', weights_only=True)
    if not weights or any(not torch.isfinite(value).all().item() for value in weights.values()):
        raise RuntimeError('Checkpoint is empty or contains non-finite tensors')

    env_cfg = load_env_cfg(TASK, play=True)
    env_cfg.seed = seed
    original_contact_capacity = env_cfg.sim.nconmax
    env_cfg.sim.nconmax = contact_capacity
    buffer_config = {'source_nconmax': original_contact_capacity,
                     'evaluation_nconmax': contact_capacity,
                     'njmax': env_cfg.sim.njmax, 'num_envs': 2,
                     'note': 'Only contact-buffer allocation changed; original solver limits and physical parameters retained'}
    write_json(output / 'physics_buffers.json', buffer_config)
    print(f'[PHYSICS] nconmax {original_contact_capacity} -> {contact_capacity}; njmax={env_cfg.sim.njmax}; checking overflow at physics substeps.', flush=True)
    motion_cfg = env_cfg.commands['motion']
    motion_cfg.motion_file = [row['npz'] for row in manifest['clips']]
    motion_cfg.sampling_mode = 'start'
    motion_cfg.pose_range = {}
    motion_cfg.velocity_range = {}
    motion_cfg.joint_position_range = (0.0, 0.0)
    motion_cfg.resampling_time_range = (1e9, 1e9)
    # No COM/encoder randomization; constant friction 1; no sensor noise.
    friction = env_cfg.events['foot_friction']
    friction.params['ranges'] = (1.0, 1.0)
    env_cfg.events = {'foot_friction': friction}
    env_cfg.observations['actor'].enable_corruption = False
    env = create_env(env_cfg, 2, 'cuda:0')
    started = time.monotonic()
    overflow_guard = None
    try:
        if not hasattr(mjw, 'OverflowType'):
            raise RuntimeError('MuJoCo Warp OverflowType is unavailable; cannot validate physics capacity')
        overflow_guard = PhysicsOverflowGuard(env.unwrapped.sim, mjw.OverflowType)
        env.unwrapped.sim.add_data_listener(overflow_guard.check)
        overflow_guard.check()
        options = env.unwrapped.sim.wp_model.opt
        deterministic = hasattr(mjw, 'DeterminismType') and hasattr(options, 'deterministic')
        if deterministic:
            options.deterministic = mjw.DeterminismType.ALL
        else:
            print('[WARN] This MuJoCo Warp build lacks the deterministic option; report will disclose this.', flush=True)
        suppressed = []
        if hasattr(mjw, 'OverflowType') and hasattr(options, 'warn_overflow'):
            for name in ('ITERATIONS', 'LS_ITERATIONS'):
                flag = getattr(mjw.OverflowType, name, None)
                if flag is not None:
                    options.warn_overflow &= ~flag
                    suppressed.append(name)
        env.unwrapped.sim.create_graph()
        wm = build_world_model(cfg, env, 'cuda:0')
        actor = build_actor(cfg, wm, 'cuda:0')
        actor.load_state_dict(weights, strict=True)
        actor.eval()
        command = env.unwrapped.command_manager.get_term('motion')
        names = list(command.motion.motion_names)
        if set(names) != {row['name'] for row in manifest['clips']} or len(names) != 2:
            raise RuntimeError('Simulator motion inventory differs from the two-clip manifest')
        if abs(env.unwrapped.step_dt - 0.02) > 1e-8 or command.motion.fps != 50:
            raise RuntimeError('Expected 50 Hz control and motion')
        ends = command.motion.motion_ends
        starts = torch.cat([ends.new_zeros(1), ends[:-1]])
        lengths = ends - starts
        expected_lengths = {row['name']: row['output_frames'] for row in manifest['clips']}
        if any(int(lengths[index]) != expected_lengths[name] for index, name in enumerate(names)):
            raise RuntimeError('Loaded clip lengths differ from the conversion manifest')
        if env.unwrapped.max_episode_length <= int(lengths.max()):
            raise RuntimeError('Episode timeout would truncate a full reference')
        body_names=list(command.robot.body_names)
        write_json(output/'body_names.json',body_names)
        if output.name=='E0':
            ref=reference_pose(command,env.unwrapped.sim.mj_model)
            for i, name in enumerate(names):
                np.save(output/(name+'_ref.npy'),ref[int(starts[i]):int(ends[i])])
        pose_trace, metric_trace, reward_trace=[],[],[]
        env.reset()
        for index, frame in enumerate(starts.tolist()):
            command.reset_to_frame(torch.tensor([index], device='cuda:0'), frame)
        env.unwrapped.scene.write_data_to_sim()
        env.unwrapped.sim.forward()
        command.update_relative_body_poses()
        env.unwrapped.sim.sense()
        obs = env.get_observations()
        history = obs['actor'].unsqueeze(1).repeat(1, cfg.history_length, 1)
        active = torch.ones(2, dtype=torch.bool, device='cuda:0')
        failed = torch.zeros_like(active)
        returns = torch.zeros(2, device='cuda:0')
        steps = torch.zeros(2, dtype=torch.long, device='cuda:0')
        termination_reasons = {name: torch.zeros_like(active) for name in env_cfg.terminations}
        error_sums = {name: torch.zeros(2, device='cuda:0') for name in ('error_anchor_pos', 'error_anchor_rot', 'error_body_pos', 'error_body_rot', 'error_joint_pos')}
        reward_ceiling = env.unwrapped.step_dt * sum(term.weight for term in env.cfg.rewards.values() if term.weight > 0)
        motion_task = next(spec for spec in actor.task_specs if spec.name == 'motion')
        print('[EVAL] Loaded actor. Evaluating two clips from their first frames.', flush=True)
        for tick in range(int(lengths.max().item()) + 2):
            if not active.any().item():
                break
            with torch.inference_mode():
                if not torch.equal(command.time_steps[active], (starts + tick)[active]):
                    raise RuntimeError('Unexpected reference skip or reset')
                if not torch.isfinite(obs['full_state'][active]).all().item():
                    raise RuntimeError('Non-finite simulator state in an active clip')
                # Measure errors on the pre-action state, before any auto-reset.
                command._update_metrics()
                pose=command.robot.data.body_link_pose_w.clone()
                pose[:,:,:3] -= env.unwrapped.scene.env_origins[:,None,:]
                pose_trace.append(pose)
                metric_trace.append(torch.stack([command.metrics[k] for k in
                    ('error_body_pos','error_body_rot')],dim=1))
                for name, values in error_sums.items():
                    values[active] += command.metrics[name][active]
                aux = wm.representation.extract_aux_state(obs['full_state'])
                goal = motion_task.extract_training_goal(command.motion, command.time_steps.clone(), aux)
                actions = actor(build_actor_obs_td({'motion': goal}, history))
                if not torch.isfinite(actions[active]).all().item():
                    raise RuntimeError('Actor produced non-finite actions')
                obs, rewards, dones, _ = env.step(actions)
                if not torch.isfinite(rewards[active]).all().item():
                    raise RuntimeError('Simulator produced non-finite rewards')
                reward_trace.append(rewards.detach().clone())
                returns[active] += rewards[active]
                steps[active] += 1
                manager = env.unwrapped.termination_manager
                failed |= active & manager.terminated
                for name, values in termination_reasons.items():
                    values |= active & manager.get_term(name)
                finished = active & dones.bool()
                success = finished & ~failed
                if (success & (~manager.get_term('motion_end') | (steps != lengths))).any().item():
                    raise RuntimeError('Unexpected full-clip step count; do not publish a mismatched score')
                active &= ~finished
                history = torch.cat([history[:, 1:], obs['actor'].unsqueeze(1)], dim=1)
            if tick % 500 == 0 or not active.any().item():
                print(f'[EVAL] control step {tick + 1}; finished {int((~active).sum())}/2; failed {int(failed.sum())}', flush=True)
        if active.any().item():
            raise RuntimeError('Not all reference clips reached their endpoint or termination')
        traces=[torch.stack(a).detach().cpu().numpy() for a in (pose_trace,metric_trace,reward_trace)]
        for i,name in enumerate(names):
            trace={key:x[:int(steps[i]),i] for key,x in zip(('poses','metrics','rewards'),traces)}
            np.savez_compressed(output/(name+'.npz'),**trace)
        scores = returns / (lengths * reward_ceiling)
        rows = []
        for index, name in enumerate(names):
            row = {'name': name, 'normalized_return': scores[index].item(),
                   'failed': failed[index].item(), 'steps': steps[index].item(),
                   'full_clip_steps': lengths[index].item(),
                   'completion_fraction': (steps[index] / lengths[index]).item(),
                   'reference_duration_seconds': lengths[index].item() * env.unwrapped.step_dt,
                   'tracked_duration_seconds': steps[index].item() * env.unwrapped.step_dt,
                   'termination_reasons': [key for key, values in termination_reasons.items() if values[index].item()]}
            row.update({key: (values[index] / steps[index]).item() for key, values in error_sums.items()})
            rows.append(row)
        report = {
            'checkpoint': checkpoint, 'dataset_manifest_sha256': manifest_hash,
            'seed': seed, 'clip_count': 2, 'completed_without_failure': int((~failed).sum()),
            'failed_clips': int(failed.sum()), 'mean_normalized_return': scores.mean().item(),
            'clips': rows, 'physics_deterministic_option_enabled': deterministic,
            'solver_warning_prints_suppressed': suppressed,
            'physics_buffers': buffer_config,
            'physics_overflow_checks': overflow_guard.summary(),
            'normalization': 'sum of rewards before first termination / (NPZ frame count * dt * sum of positive reward weights)',
            'protocol': 'One env per clip; reference first frame; no perturbations/noise/DR; friction 1. Native motion_end gives one control step per reference frame. After failure, remaining rewards are zero.',
            'comparison_limit': 'Local evaluator, not the authors released Fig4 scorer. Report frame convention and physics determinism before numerical comparison. Completing without failure alone does not imply accurate tracking.',
            'configuration_source': 'Known launch command plus the exact clean source revisions; actor state_dict loaded strictly.',
            'runner_cfg': asdict(cfg), 'revisions': REVISIONS,
            'evaluator_sha256': sha256(Path(__file__).resolve()),
            'evaluation_wall_seconds_excluding_environment_startup': time.monotonic() - started,
            'packages': package_versions(),
        }
        if sha256(checkpoint['source']) != checkpoint['sha256']:
            raise RuntimeError('Weights changed during evaluation')
        write_json(output / 'report.json', report)
        return report
    finally:
        try:
            if overflow_guard is not None:
                write_json(output / 'physics_checks.json', overflow_guard.summary())
        finally:
            env.close()


PAIR = ROOT / 'logs/backflip_compare/20261214_215611_621259'
ABLATION = ROOT/'logs/backflip_ablation/20261215_193442_166435'
OUT = ROOT/'logs/backflip_play_all'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify():
    if Path.cwd().resolve() != ROOT.resolve() or Path(sys.prefix).resolve() != (ROOT/'.venv').resolve():
        raise RuntimeError(f'Run from {ROOT} with .venv/bin/python -B')
    for name, expected in REVISIONS.items():
        path = ROOT.parent/name
        if subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'], text=True).strip() != expected:
            raise RuntimeError(f'Unexpected code revision in {path}')
        subprocess.run(['git','-C',str(path),'diff','--quiet','HEAD','--','src'],check=True)
    manifest = read(PAIR/'E1/data_manifest.json')
    if manifest != read(PAIR/'E2/data_manifest.json'):
        raise RuntimeError('Data manifests differ')
    for row, (path, digest) in zip(manifest['clips'], MOTIONS, strict=True):
        if (row['npz'], row['npz_sha256']) != (path, digest) or sha256(path) != digest:
            raise RuntimeError(f'Motion has changed: {path}')
    checkpoints = {}
    initial = {}
    for arm, folder in [('E0',BASELINE), ('E1',PAIR/'E1'), ('E2',PAIR/'E2'), ('E3',ABLATION/'E3'), ('E4',ABLATION/'E4')]:
        if arm == 'E0':
            actor = folder/'actor.pt'
            digest = sha256(actor)
            if digest != WEIGHT_HASHES['actor.pt']:
                raise RuntimeError('Unexpected LAFAN40 baseline Actor')
            print('[E0] original 40-motion Actor verified; no adaptation')
        else:
            final = read(folder/'finished.json')
            saved = read(folder/'latest_checkpoint.json')

            init = read(folder/'initialization.json')
            profile=read(folder/'experiment.json')
            if (read(folder/'data_manifest.json')!=manifest or profile['seed']!=0 or
                profile['num_envs']!=8192 or profile['raw_steps_budget']!=50000 or
                final['policy_update_calls']!=39995 or final['world_model_update_calls']!=39995 or
                final['log_blocks_written']!=5000):
                raise RuntimeError(f'{arm}: experiment protocol differs')

            expected = {'E1':[], 'E2':['actor','world_model'], 'E3':['actor'], 'E4':['world_model']}[arm]
            if (final['completed_budget'] is not True or final['status']!='budget_complete'
                    or final['raw_steps_completed']!=50000 or saved['raw_steps_completed']!=50000
                    or (folder/'failure.json').exists()):
                raise RuntimeError(f'{arm}: missing or inconsistent final training state')
            if init['loaded_components']!=expected or not init['critic_unchanged_during_loading']:
                raise RuntimeError(f'{arm}: unexpected initialization')
            initial[arm] = init['critic_random_initial_state_sha256']
            # Verify the exact file named by the checkpoint metadata.
            canonical = folder/'checkpoints/raw_000050000/actor.pt'
            if sha256(canonical)!=saved['actor_sha256']:
                raise RuntimeError(f'{arm}: final checkpoint hash mismatch')
            actor, digest = canonical, saved['actor_sha256']
            print(f"[{arm}] verified step 50000, policy updates={final['policy_update_calls']}, loaded={expected}")
        checkpoints[arm] = {'source':str(actor), 'sha256':digest}
    if len(set(initial.values()))!=1:
        raise RuntimeError('Initial critics differ')
    print('[CHECK] E1-E4 initial critics match. Both CMU motion hashes verified.')
    return manifest, checkpoints


def gpu_uuid(index):
    line = subprocess.check_output(['nvidia-smi',f'--id={index}',
        '--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'], text=True)
    uuid, free = [v.strip() for v in line.strip().split(',')]
    print(f'[GPU] physical GPU {index} | free {free} MiB')
    return uuid



import math
import ctypes as C
import ctypes.util
from PIL import Image, ImageDraw
import shutil
W,H=1920,360
COLORS=['#c4d2ee','#ffab8c','#87b8ff','#72e7c7','#edc074','#d1abff']
TITLES=['REFERENCE','E0 | ZERO-SHOT','E1 | FROM SCRATCH','E2 | ACTOR + WORLD MODEL','E3 | ACTOR ONLY','E4 | WORLD MODEL ONLY']
ARMS=('E0','E1','E2','E3','E4')
VERTEX='''#version 300 es
layout(location=0) in vec3 vertex;
uniform vec3 pos,right,up,eye;
uniform vec4 q;
uniform vec2 scale;
out vec3 v;
void main(){vec3 p=vertex+2.*cross(q.yzw,cross(q.yzw,vertex)+q.x*vertex)+pos;
v=p;gl_Position=vec4(dot(right,p)*scale.x,dot(up,p)*scale.y,-dot(eye,p)*0.12,1.);}
'''
FRAGMENT='''#version 300 es
precision highp float;
in vec3 v; out vec4 outCol;
uniform vec3 tint,eye; uniform int mode;
void main(){if(mode==2){outCol=vec4(.23,.31,.4,1.);return;}
vec3 n=normalize(cross(dFdx(v),dFdy(v)));if(dot(n,eye)<0.)n=-n;
float d=.52+.45*dot(n,normalize(vec3(.4,-.55,1.)));
float rim=pow(1.-max(dot(eye,n),0.),3.);
vec3 color=mode==1?vec3(.17,.21,.29):mix(tint,vec3(.95),.36);
outCol=vec4(color*clamp(d,.26,1.)+tint*.20*rim+vec3(.06),1.);}
'''


def decode(s,dtype):
    import numpy as np
    return np.frombuffer(base64.b64decode(s),dtype=dtype)


class Renderer:
    def __init__(self,parts):
        import numpy as np
        mesa=Path('/usr/share/glvnd/egl_vendor.d/50_mesa.json')
        if not mesa.is_file():
            raise RuntimeError('Mesa EGL vendor file missing. No package was installed. Send this error for another export route.')
        os.environ.update(EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='true',
                          __EGL_VENDOR_LIBRARY_FILENAMES=str(mesa),LP_NUM_THREADS='2')
        self.egl=C.CDLL(ctypes.util.find_library('EGL') or 'libEGL.so.1')
        self.gl=C.CDLL(ctypes.util.find_library('GLESv2') or 'libGLESv2.so.2')
        def bind(lib,name,restype,args):
            f=getattr(lib,name)
            f.restype=restype
            f.argtypes=args
            return f
        self.bind=bind
        void=C.c_void_p
        ip=C.POINTER(C.c_int)
        self.display=bind(self.egl,'eglGetDisplay',void,[void])(None)
        assert bind(self.egl,'eglInitialize',C.c_uint,[void,ip,ip])(self.display,None,None),'eglInitialize failed'
        conf=void()
        count=C.c_int()
        attrs=(C.c_int*15)(0x3033,1,0x3040,64,0x3024,8,0x3023,8,0x3022,8,0x3021,8,0x3025,24,0x3038)
        assert bind(self.egl,'eglChooseConfig',C.c_uint,[void,ip,C.POINTER(void),C.c_int,ip])(self.display,attrs,C.byref(conf),1,C.byref(count)) and count.value
        self.ctx=bind(self.egl,'eglCreateContext',void,[void,void,void,ip])(self.display,conf,None,(C.c_int*3)(0x3098,3,0x3038))
        self.surface=bind(self.egl,'eglCreatePbufferSurface',void,[void,void,ip])(self.display,conf,(C.c_int*5)(0x3057,W,0x3056,H,0x3038))
        assert bind(self.egl,'eglMakeCurrent',C.c_uint,[void,void,void,void])(self.display,self.surface,self.surface,self.ctx),'eglMakeCurrent failed'
        U,I,F=C.c_uint,C.c_int,C.c_float
        defs={'glCreateProgram':(U,[]),'glCreateShader':(U,[U]),'glShaderSource':(None,[U,I,C.POINTER(C.c_char_p),ip]),
        'glCompileShader':(None,[U]),'glGetShaderiv':(None,[U,U,ip]),'glGetShaderInfoLog':(None,[U,I,ip,void]),
        'glAttachShader':(None,[U,U]),'glLinkProgram':(None,[U]),'glGetProgramiv':(None,[U,U,ip]),
        'glGetProgramInfoLog':(None,[U,I,ip,void]),'glUseProgram':(None,[U]),'glGetUniformLocation':(I,[U,C.c_char_p]),
        'glGenVertexArrays':(None,[I,C.POINTER(U)]),'glBindVertexArray':(None,[U]),
        'glGenBuffers':(None,[I,C.POINTER(U)]),'glBindBuffer':(None,[U,U]),'glBufferData':(None,[U,C.c_ssize_t,void,U]),
        'glEnableVertexAttribArray':(None,[U]),'glVertexAttribPointer':(None,[U,I,U,C.c_ubyte,I,void]),
        'glEnable':(None,[U]),'glClearColor':(None,[F,F,F,F]),'glClear':(None,[U]),'glViewport':(None,[I,I,I,I]),
        'glScissor':(None,[I,I,I,I]),'glUniform3f':(None,[I,F,F,F]),'glUniform4f':(None,[I,F,F,F,F]),
        'glUniform2f':(None,[I,F,F]),'glUniform1i':(None,[I,I]),'glDrawElements':(None,[U,I,U,void]),
        'glDrawArrays':(None,[U,I,I]),'glReadPixels':(None,[I,I,I,I,U,U,void]),'glGetError':(U,[]),
        'glGetString':(C.c_char_p,[U]),'glFinish':(None,[])}
        for name,(ret,args) in defs.items():
            setattr(self,name,bind(self.gl,name,ret,args))
        print('[RENDERER]',self.glGetString(0x1F01).decode(),flush=True)
        self.program=self.glCreateProgram()
        for ty,text in [(0x8B31,VERTEX),(0x8B30,FRAGMENT)]:
            sh=self.glCreateShader(ty)
            text=C.c_char_p(text.encode())
            self.glShaderSource(sh,1,C.byref(text),None)
            self.glCompileShader(sh)
            ok=C.c_int()
            self.glGetShaderiv(sh,0x8B81,C.byref(ok))
            if not ok.value:
                log=C.create_string_buffer(4096)
                self.glGetShaderInfoLog(sh,4096,None,log)
                raise RuntimeError(log.value.decode())
            self.glAttachShader(self.program,sh)
        self.glLinkProgram(self.program)
        ok=C.c_int()
        self.glGetProgramiv(self.program,0x8B82,C.byref(ok))
        if not ok.value:
            log=C.create_string_buffer(4096)
            self.glGetProgramInfoLog(self.program,4096,None,log)
            raise RuntimeError(log.value.decode())
        self.glUseProgram(self.program)
        self.u={k:self.glGetUniformLocation(self.program,k.encode()) for k in ['pos','q','scale','right','up','eye','mode','tint']}
        self.mesh=[]
        for p in parts:
            v=decode(p['v'],'<i2').astype('float32')/10000
            f=decode(p['f'],'<u4')
            self.mesh.append((self.vao(v,f),len(f),p['i'],p['dark']))
        grid=[]
        for i in np.arange(-5,5.1,.5):grid.extend([-5,i,0,5,i,0,i,-5,0,i,5,0])
        self.grid=self.vao(np.array(grid,dtype='float32'))
        self.grid_n=len(grid)//3
        self.glEnable(0x0B71)
        self.glEnable(0x0C11)
        self.glClearColor(.075,.10,.15,1)
        self.pixels=np.empty((H,W,4),dtype='uint8')

    def vao(self,v,f=None):
        vao=C.c_uint()
        self.glGenVertexArrays(1,C.byref(vao))
        self.glBindVertexArray(vao.value)
        for target,arr in [(0x8892,v),(0x8893,f)]:
            if arr is None:continue
            buf=C.c_uint()
            self.glGenBuffers(1,C.byref(buf))
            self.glBindBuffer(target,buf.value)
            self.glBufferData(target,arr.nbytes,arr.ctypes.data,0x88E4)
        self.glEnableVertexAttribArray(0)
        self.glVertexAttribPointer(0,3,0x1406,0,0,None)
        return vao.value

    def frame(self,poses,k,pelvis,angle,palette=None):
        from PIL import Image
        ax,ay=math.cos(angle),math.sin(angle)
        tilt=.11
        s,t=math.sin(tilt),math.cos(tilt)
        self.glUniform3f(self.u['right'],ax,ay,0)
        self.glUniform3f(self.u['up'],-ay*s,ax*s,t)
        self.glUniform3f(self.u['eye'],ay*t,-ax*t,s)
        width=W//4
        self.glUniform2f(self.u['scale'],2/(2.8*(W/4)/H),2/2.8)
        for i,p in enumerate(poses):
            p=p[min(k,len(p)-1)]
            px,py=p[pelvis,:2]
            self.glScissor(i*width,0,width,H)
            self.glViewport(i*width,0,width,H)
            self.glClear(0x00004000|0x00000100)
            c=(palette or COLORS)[i]
            self.glUniform3f(self.u['tint'],*[int(c[j:j+2],16)/255 for j in (1,3,5)])
            self.glUniform1i(self.u['mode'],2)
            self.glUniform4f(self.u['q'],1,0,0,0)
            self.glUniform3f(self.u['pos'],round(px*2)/2-px,round(py*2)/2-py,-.95)
            self.glBindVertexArray(self.grid)
            self.glDrawArrays(1,0,self.grid_n)
            for vao,n,body,dark in self.mesh:
                pose=p[body]
                self.glBindVertexArray(vao)
                self.glUniform3f(self.u['pos'],pose[0]-px,pose[1]-py,pose[2]-.95)
                self.glUniform4f(self.u['q'],*pose[3:])
                self.glUniform1i(self.u['mode'],int(dark))
                self.glDrawElements(4,n,0x1405,None)
        self.glReadPixels(0,0,W,H,0x1908,0x1401,self.pixels.ctypes.data)
        err=self.glGetError()
        if err:raise RuntimeError(f'OpenGL error {err}')
        return Image.fromarray(self.pixels[::-1,:,:3].copy())

    def close(self):
        self.bind(self.egl,'eglMakeCurrent',C.c_uint,[C.c_void_p]*4)(self.display,None,None,None)
        self.bind(self.egl,'eglDestroySurface',C.c_uint,[C.c_void_p]*2)(self.display,self.surface)
        self.bind(self.egl,'eglDestroyContext',C.c_uint,[C.c_void_p]*2)(self.display,self.ctx)
        self.bind(self.egl,'eglTerminate',C.c_uint,[C.c_void_p])(self.display)


def font(size):
    from PIL import ImageFont
    for path in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf']:
        if Path(path).is_file():return ImageFont.truetype(path,size)
    return ImageFont.load_default()


def encoder():
    binary=shutil.which('ffmpeg')
    if not binary:
        try:
            import imageio_ffmpeg
            binary=imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            raise RuntimeError('ffmpeg/imageio_ffmpeg missing. No dependency was installed.')
    output=subprocess.check_output([binary,'-hide_banner','-encoders'],text=True,stderr=subprocess.STDOUT)
    if 'libx264 ' not in output:
        raise RuntimeError('Existing ffmpeg has no H.264 encoder')
    return binary


def trajectory_data(dest):
    import numpy as np
    summary=read(dest/'summary.json')
    if set(summary)!=set(ARMS):raise ValueError('Expected five policies')
    names=read(dest/'E0/body_names.json')
    model={'names':names,'parts':mesh_assets(names),'clips':[]}
    frame_file=dest/'frames.csv'
    if frame_file.exists():frame_file=dest/('frames_'+datetime.now().strftime('%H%M%S_%f')+'.csv')
    with frame_file.open('x',encoding='utf-8-sig',newline='') as f:
        table=csv.writer(f)
        table.writerow(['clip','arm','control_step_1based','pre_action_time_seconds','error_body_pos_cm',
                        'error_body_rot_rad','reward'])
        for clip in sorted(summary['E0'],key=lambda c:c['full_clip_steps']):
            name=clip['name']
            ref=np.load(dest/'E0'/(name+'_ref.npy'),allow_pickle=False)
            actors=[]
            rows=[next(r for r in summary[a] if r['name']==name) for a in ARMS]
            common=min(r['steps'] for r in rows)
            if len(ref)!=clip['full_clip_steps']:raise ValueError('Reference length changed')
            for arm,row in zip(ARMS,rows,strict=True):
                if read(dest/arm/'body_names.json')!=names:raise ValueError('Body order changed')
                with np.load(dest/arm/(name+'.npz'),allow_pickle=False) as tr:
                    pose,err,reward=tr['poses'],tr['metrics'],tr['rewards']
                if (pose.shape!=(row['steps'],len(names),7) or len(reward)!=len(pose) or
                    not all(np.isfinite(x).all() for x in (pose,err,reward))):
                    raise ValueError('Invalid saved trajectory')
                if not np.isclose(err[:,0].mean(),row['error_body_pos'],rtol=1e-4,atol=1e-6):
                    raise ValueError('Per-frame errors differ from the evaluation report')
                for k in range(len(pose)):
                    table.writerow([name,arm,k+1,k/50,100*float(err[k,0]),float(err[k,1]),float(reward[k])])
                actor=dict(id=arm,poses=encode(pose),cm=(err[:,0]*100).tolist(),
                           prefix_cm=100*float(err[:common,0].mean()),**row)
                actors.append(actor)
                print(f"[PLAY] {arm} {name} {row['steps']}/{len(ref)} return={row['normalized_return']:.5f} "
                      f"body={100*row['error_body_pos']:.2f}cm reason={row['termination_reasons']}",flush=True)
            model['clips'].append(dict(name=name,n=len(ref),ref=encode(ref),arms=actors,common=common))
    write_json(dest/'replay_data.json',model)
    return model


def curve(clip):
    im=Image.new('RGB',(1440,144),'#111a28')
    d=ImageDraw.Draw(im)
    high=max(.1,max(max(a['cm']) for a in clip['arms']))*1.05
    X=lambda k:60+1340*k/(clip['n']-1)
    Y=lambda v:112-v/high*70
    d.text((12,4),'Body position error (cm) | pre-action snapshots | curves end at first termination',font=font(17),fill='#c9d7eb')
    for j in range(3):
        value=j*high/2;y=Y(value)
        d.line((60,y,1400,y),fill='#2c3a4c')
        d.text((5,y-9),f'{value:.1f}',font=font(14),fill='#a7b9d0')
    for i,a in enumerate(clip['arms']):
        d.line([(X(k),Y(v)) for k,v in enumerate(a['cm'])],fill=COLORS[i+1],width=2)
    if clip['arms'][0]['failed']:
        x=X(clip['arms'][0]['steps']-1)
        d.line((x,30,x,115),fill=COLORS[1],width=2)
    d.text((60,119),'0 s',font=font(13),fill='#a7b9d0')
    d.text((1320,119),f'{(clip["n"]-1)/50:.2f} s',font=font(13),fill='#a7b9d0')
    return im


def movie(clip,data,r,dest,binary,preview=False):
    from PIL import ImageDraw
    count=len(data['names'])
    poses=[decode(clip['ref'],'<f4').reshape(-1,count,7)]+[
        decode(a['poses'],'<f4').reshape(-1,count,7) for a in clip['arms']]
    if len(poses)!=6 or len(poses[0])!=clip['n']:raise ValueError('Wrong clip inventory')
    pelvis=data['names'].index('pelvis')
    v=poses[0][-1,pelvis,:2]-poses[0][0,pelvis,:2]
    angle=math.atan2(v[1],v[0])-.15
    graph=curve(clip)
    def frame(k):
        first=r.frame(poses[:4],k,pelvis,angle,palette=COLORS[:4])
        second=r.frame(poses[4:],k,pelvis,angle,palette=COLORS[4:])
        im=Image.new('RGB',(1440,1080),'#101722')
        d=ImageDraw.Draw(im)
        title='90_19 | RUN-UP BACKFLIP' if '90' in clip['name'] else '85_14 | MULTIPLE BACKFLIPS'
        d.text((15,10),title+' | PLAY / MUJOCO WARP',font=font(23),fill='#edf4ff')
        d.text((1090,14),f't={k/50:.2f} s | frame {k+1}/{clip["n"]}',font=font(17),fill='#c2d1e6')
        for i in range(6):
            x=(i%3)*480;y=55+(i//3)*415
            src=first if i<4 else second
            j=i if i<4 else i-4
            im.paste(src.crop((j*480,0,(j+1)*480,H)),(x,y+49))
            d.text((x+12,y+1),TITLES[i],font=font(19),fill=COLORS[i])
            if i:
                a=clip['arms'][i-1]
                idx=min(k,a['steps']-1)
                stopped=a['failed'] and k>=a['steps']-1
                text=('STOP: '+','.join(a['termination_reasons'])) if stopped else f'error {a["cm"][idx]:.2f} cm'
                d.text((x+12,y+26),text,font=font(15),fill=COLORS[i])
                if stopped:
                    d.rounded_rectangle((x+100,y+200,x+380,y+237),radius=7,fill='#352224')
                    d.text((x+115,y+208),'TRACKING STOPPED',font=font(20),fill='#ffb39c')
            d.rectangle((x,y,x+479,y+409),outline='#344257',width=1)
        im.paste(graph,(0,890))
        d=ImageDraw.Draw(im)
        x=60+1340*k/(clip['n']-1)
        d.line((x,920,x,1005),fill='white',width=2)
        d.text((15,1042),'All views share the reference clock. Each camera follows its own pelvis. Ended policies freeze.',font=font(16),fill='#b1c3d9')
        return im
    frame(0).save(dest/(clip['name']+'_preview.png'))
    if preview:
        frame(min(clip['n']-1,clip['arms'][0]['steps']+20)).save(dest/(clip['name']+'_termination.png'))
        return
    video=dest/(clip['name']+'_E0_E4_Play.mp4')
    temp=video.with_suffix('.partial.mp4')
    log=dest/(clip['name']+'_ffmpeg.log')
    command=[binary,'-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo',
        '-pix_fmt','rgb24','-s','1440x1080','-r','25','-i','pipe:0','-an','-c:v','libx264',
        '-threads','2','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    with log.open('xb') as f:
        proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=f)
        try:
            ticks=list(range(0,clip['n'],2))
            if ticks[-1]!=clip['n']-1:ticks.append(clip['n']-1)
            for j,k in enumerate(ticks):
                pixels=frame(k).tobytes()
                proc.stdin.write(pixels)
                if j%100==0:print(f'[VIDEO] {clip["name"]} frame {j+1}/{len(ticks)}',flush=True)
            for _ in range(50):proc.stdin.write(pixels)
            proc.stdin.close()
            if proc.wait():raise RuntimeError(log.read_text())
        except BaseException:
            if proc.poll() is None:proc.terminate()
            proc.wait()
            raise
    temp.rename(video)
    print('[MP4]',video,flush=True)


def render_all(folder,preview=False):
    file=folder/'replay_data.json'
    data=read(file) if file.exists() else trajectory_data(folder)
    binary=encoder()
    dest=folder/('videos_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir(exist_ok=False)
    renderer=Renderer(data['parts'])
    try:
        for clip in data['clips']:movie(clip,data,renderer,dest,binary,preview)
    finally:renderer.close()
    print('[VIDEOS]',dest,flush=True)
    print('[WINDOWS CMD]')
    print('scp cx@100.114.139.82:'+str(dest)+'/*.mp4 "%USERPROFILE%\\Downloads"')
    print('explorer "%USERPROFILE%\\Downloads"')


def choose_gpu(index):
    if index is not None:return index
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                 '--format=csv,noheader,nounits'],text=True)
    rows=[[float(x.strip()) for x in line.split(',')] for line in raw.splitlines() if line.strip()]
    i,free,util=max(rows,key=lambda x:(x[1],-x[2]))
    print(f'[AUTO GPU] {int(i)} free={free:.0f} MiB utilization={util:.0f}%',flush=True)
    return int(i)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('check','evaluate','render'))
    parser.add_argument('--gpu',type=int,default=None,help='Physical GPU index; default selects most free VRAM at startup')
    parser.add_argument('--folder',type=Path,help='Existing timestamped play_all output for render')
    parser.add_argument('--preview-only',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.command=='render':
        if not args.folder:parser.error('render requires --folder')
        folder=args.folder.resolve()
        if folder.parent!=OUT.resolve():parser.error('Expected a timestamped logs/backflip_play_all directory')
        return render_all(folder,args.preview_only)
    manifest,checkpoints=verify()
    encoder()
    import ctypes.util
    if not Path('/usr/share/glvnd/egl_vendor.d/50_mesa.json').is_file():
        raise RuntimeError('Mesa software rendering is unavailable; no package was installed')
    if not ctypes.util.find_library('EGL') or not ctypes.util.find_library('GLESv2'):
        raise RuntimeError('EGL/GLES rendering libraries missing')
    print('[CHECK] E0-E4 and MP4 export prerequisites verified.',flush=True)
    if args.command=='check':return 0
    gpu=choose_gpu(args.gpu)
    identity=gpu_uuid(gpu)
    folder=OUT/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True,exist_ok=False)
    configure_cache(folder,identity)
    os.environ['WANDB_MODE']='disabled'
    write_json(folder/'plan.json',dict(arms=list(checkpoints),motions=manifest,seed=0,
        gpu=gpu,gpu_uuid=identity,checkpoints=checkpoints,source_sha256=sha256(Path(__file__)),
        protocol='Pinned Play evaluator, two envs per policy, no noise or perturbations, first reference frame'))
    print('[OUTPUT]',folder,flush=True)
    summary={}
    for arm,weights in checkpoints.items():
        out=folder/arm
        out.mkdir()
        try:
            report=evaluate(out,manifest,manifest['sha256'],weights,seed=0)
        except BaseException as exc:
            write_json(out/'error.json',{'error':repr(exc)})
            raise
        summary[arm]=report['clips']
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    write_json(folder/'summary.json',summary)
    print('[EVALUATION COMPLETE] Five policies, two clips each.',flush=True)
    render_all(folder,args.preview_only)
    print('[DONE] Play evaluation and synchronized videos complete.',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
