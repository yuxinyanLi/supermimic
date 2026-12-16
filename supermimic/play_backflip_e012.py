"""Offline G1 visual comparison. Run with: .venv/bin/python -B play_backflip_e012.py evaluate --gpu 1
Uses a fresh evaluation. Records native pre-action body poses, never auto-reset states.
No policy, training script, dataset or previous evaluation is overwritten.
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


def write_replay(dest, summary):
    import numpy as np
    names=read(dest/'E0/body_names.json')
    previous=read(PREVIOUS) if PREVIOUS.exists() else {}
    all_clips=[]
    suffix = ''
    if (dest/'matched_frames.csv').exists() or (dest/('G1_Play_'+dest.name+'.html')).exists():
        suffix = '_' + datetime.now().strftime('%H%M%S_%f')
    with (dest/('matched_frames'+suffix+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        table=csv.writer(f)
        table.writerow(['clip','actor','step_1based','pre_action_t_s','body_pos_cm','body_rot_rad',
                        'pelvis_z_m','ref_pelvis_z_m','reward','terminal'])
        for clip in summary['E0']:
            name=clip['name']
            ref=np.load(dest/'E0'/(name+'_ref.npy'),allow_pickle=False)
            actors=[]
            common=min(next(i['steps'] for i in rows if i['name']==name) for rows in summary.values())
            for arm, rows in summary.items():
                if read(dest/arm/'body_names.json')!=names:
                    raise ValueError('Robot body order changed')
                row=next(r for r in rows if r['name']==name)
                with np.load(dest/arm/(name+'.npz'),allow_pickle=False) as tr:
                    pose, err, reward=tr['poses'],tr['metrics'],tr['rewards']
                if (pose.shape!=(row['steps'],len(names),7) or len(ref)!=row['full_clip_steps']
                    or not all(np.isfinite(a).all() for a in [pose,err,reward])):
                    raise ValueError('Trajectory mismatch')
                if not np.allclose(err[:,0].mean(),row['error_body_pos'],rtol=0.0001,atol=1e-6):
                    raise ValueError('Per-frame errors disagree with evaluation summary')
                z=names.index('pelvis')
                for i in range(len(pose)):
                    table.writerow([name,arm,i+1,i/50,100*float(err[i,0]),float(err[i,1]),
                        float(pose[i,z,2]),float(ref[i,z,2]),float(reward[i]),
                        '+'.join(row['termination_reasons']) if i+1==len(pose) else ''])
                old=next((v for v in previous.get(arm,[]) if v['name']==name),None)
                change=''
                if old:
                    change=f" | vs prior: steps {len(pose)-old['steps']:+d}, return {row['normalized_return']-old['normalized_return']:+.5f}"
                    if old['termination_reasons']!=row['termination_reasons']:
                        change+=' | END REASON CHANGED'
                prefix=100*float(err[:common,0].mean())
                print(f"[PLAY] {arm} {name} {len(pose)}/{len(ref)} {row['termination_reasons']} "
                      f"return={row['normalized_return']:.4f} first {common} steps body={prefix:.2f} cm{change}")
                actors.append(dict(id=arm,poses=encode(pose),cm=(err[:,0]*100).round(4).tolist(),
                        rot=err[:,1].round(5).tolist(),reward=reward.reshape(-1).astype(float).tolist(),prefix=prefix,**row))
            pair_n=min(len(a['reward']) for a in actors[1:])
            peak=None
            if pair_n>=50:
                delta=np.subtract(actors[2]['reward'][:pair_n],actors[1]['reward'][:pair_n])
                windows=np.convolve(delta,np.ones(50),mode='valid')
                peak=int(np.argmax(np.abs(windows)))
                print(f"[GAP] {name} largest absolute E2-E1 reward gap in 1 s: "
                      f"{peak/50:.2f} to {(peak+50)/50:.2f} s, signed sum={windows[peak]:+.5f}")
            all_clips.append(dict(name=name,n=len(ref),common=common,ref=encode(ref),arms=actors,peak=peak))
    all_clips.sort(key=lambda x: x['n'])
    model=dict(names=names,parts=mesh_assets(names),clips=all_clips)
    filename=dest/('G1_Play_'+dest.name+suffix+'.html')
    with filename.open('x',encoding='utf-8') as f:
        f.write(PAGE.replace('__DATA__',json.dumps(model,allow_nan=False,separators=(',',':')).replace('</','<\\/')))
    print('[HTML]',filename)
    print('[WINDOWS] Copy this command to Windows PowerShell:')
    print('scp cx@100.114.139.82:'+str(filename)+' "$env:USERPROFILE/Downloads/"')
    print('Start-Process "$env:USERPROFILE/Downloads/'+filename.name+'"')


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
    for arm, folder in [('E0',BASELINE), ('E1',PAIR/'E1'), ('E2',PAIR/'E2')]:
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
            expected = [] if arm=='E1' else ['actor','world_model']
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
    if initial['E1']!=initial['E2']:
        raise RuntimeError('Initial critics differ')
    print('[CHECK] Initial critics match. Both CMU motion hashes verified.')
    return manifest, checkpoints


def gpu_uuid(index):
    line = subprocess.check_output(['nvidia-smi',f'--id={index}',
        '--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'], text=True)
    uuid, free = [v.strip() for v in line.strip().split(',')]
    print(f'[GPU] physical GPU {index} | free {free} MiB')
    return uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('check','evaluate'),nargs='?',default='check')
    parser.add_argument('--gpu',type=int,default=1)
    parser.add_argument('--render',type=Path,help='Build HTML from an existing play directory without running CUDA')
    args = parser.parse_args()
    if args.render:
        folder=args.render.resolve()
        if folder.parent!=(ROOT/'logs/backflip_play').resolve():
            parser.error('Pass an existing timestamped backflip_play directory')
        return write_replay(folder,read(folder/'summary.json'))
    manifest, checkpoints = verify()
    if args.command == 'check':
        return
    gpu = gpu_uuid(args.gpu)
    dest = ROOT/'logs/backflip_play'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True, exist_ok=False)
    print('[OUTPUT]',dest,flush=True)
    configure_cache(dest,gpu)
    os.environ['WANDB_MODE']='disabled'
    summary = {}
    for name, checkpoint in checkpoints.items():
        out = dest/name
        out.mkdir()
        print(f'[EVAL] {name} | {checkpoint["source"]}',flush=True)
        try:
            report = evaluate(out, manifest, manifest['sha256'], checkpoint, seed=0)
        except Exception as exc:
            write_json(out/'error.json',{'error':repr(exc)})
            raise
        summary[name] = report['clips']
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    write_json(dest/'summary.json', summary)
    print('[RESULT] 1 rollout per clip per Actor | errors over tracked frames only')
    for name,rows in summary.items():
        for row in rows:
            status = 'FAIL' if row['failed'] else 'END'
            print(f"{name} {row['name']} {status} steps={row['steps']}/{row['full_clip_steps']} "
                  f"({row['completion_fraction']:.1%}) return={row['normalized_return']:.4f} "
                  f"body_pos={100*row['error_body_pos']:.2f}cm body_rot={row['error_body_rot']:.4f}rad "
                  f"reason={','.join(row['termination_reasons'])}")
    print('[REPORT]', dest/'summary.json')
    write_replay(dest,summary)


PAGE = r'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 · 后空翻追踪对比</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151e;color:#eaf0f6;font:14px system-ui,"Microsoft YaHei",sans-serif}main{margin:auto;max-width:1560px;padding:24px 3vw}header,.row,.controls,nav,footer{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header,.row,footer{justify-content:space-between}h1{font-size:24px;letter-spacing:.45px;margin:4px 0}small,.sub,footer{color:#9cacc2;font-size:13px}small{font-weight:650;letter-spacing:1.5px}button,select{font:inherit;border:1px solid #394453;background:#1b2432;border-radius:7px;padding:8px 13px;color:inherit;cursor:pointer}button:hover,select:hover{background:#303c4c}button.on,#play{background:#80e3cf;color:#0a2929;font-weight:650;border-color:transparent}section{margin-top:17px;background:#161e2a;border:1px solid #303b4a;border-radius:12px;overflow:hidden}#stage{position:relative;height:clamp(315px,43vh,510px);background:linear-gradient(#202b3d,#18212f 68%,#1c2939);touch-action:none;cursor:grab}#gl,#labels{position:absolute;width:100%;height:100%;inset:0}#labels{display:grid;grid-template-columns:repeat(4,1fr);pointer-events:none}.card{border-right:1px solid #394352;padding:14px;display:flex;flex-direction:column;justify-content:space-between;font-variant-numeric:tabular-nums;position:relative}.card:last-child{border:0}.card b{font-size:16px}.card span{display:block;font-size:13px;color:#becde0;padding-top:3px}.card div{background:#101924e0;align-self:flex-start;padding:6px 9px;border-radius:5px}.card.stop{background:#0c121e61}.card.stop span{color:#ffab94}.card em{position:absolute;top:48%;left:50%;transform:translate(-50%,-50%);white-space:nowrap;background:#332324e8;padding:7px 10px;color:#ffb29b;border-radius:6px;font-style:normal}.panel{padding:14px 18px}#seek{width:100%;margin:16px 0 9px;accent-color:#80e3cf;cursor:pointer}#time{font:15px monospace;color:#c8d9ed}#time b{color:#fff}#jump{color:#ffb29b}#plot{width:100%;height:140px;cursor:crosshair;display:block;margin-top:8px;touch-action:none}.legend{display:flex;gap:15px}table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}th,td{padding:10px 12px;border-top:1px solid #303b4a}th{font-weight:500;color:#aec1d6}th:first-child,td:first-child{text-align:left;padding-left:18px}td:last-child,th:last-child{padding-right:18px}footer{margin:15px 0;line-height:1.8}.sub{line-height:1.7}.grow{flex:1}#err{color:#ffb59e}#err:empty{display:none}@media(max-width:850px){#labels{grid-template-columns:repeat(2,1fr)}#stage{height:640px}.card{border-bottom:1px solid #394352}.card div{padding:4px 6px}.card{padding:8px}.card b{font-size:14px}.card span{font-size:12px}main{padding:12px}button,select{padding:7px 9px}}
</style>
<main>
<header><div><small>SUPERMIMIC　/　UNITREE G1　·　50 Hz</small><h1>后空翻追踪对比</h1></div><nav><button id="a">90_19　助跑后空翻</button><button id="b">85_14　连续后空翻</button></nav></header>
<p id="err"></p>
<section><div id="stage"><canvas id="gl"></canvas><div id="labels"></div></div>
<div class="panel"><div class="controls"><button id="play">播放</button><button id="prev">← 上一帧</button><button id="next">下一帧 →</button><select id="speed" aria-label="速度"><option value=".1">0.1×</option><option value=".25">0.25×</option><option value=".5" selected>0.5×</option><option value="1">1×</option><option value="2">2×</option></select><button id="jump">E0 终止前 1 秒</button><button id="gap" title="共同追踪期间，两组逐秒累计奖励差值绝对值最大的窗口">E1、E2 奖励差最大的一秒</button><div class="grow"></div><button id="side">侧视</button><button id="front">正视</button><button id="reset">重置视角</button></div>
<input id="seek" aria-label="帧" type="range" min="0" value="0" step="1"><div class="row"><div id="time"></div><div class="sub">拖动旋转 · 滚轮缩放 · 空格播放 · 方向键逐帧</div></div></div></section>
<section><div class="panel"><div class="row"><nav><b>逐帧比较</b><select id="metric"><option>身体位置误差 (cm)</option><option>骨盆高度 (m)</option><option>身体旋转误差 (rad)</option><option>单步奖励</option></select></nav><div class="legend" id="legend"></div></div>
<canvas id="plot"></canvas><div class="sub" id="note"></div></div>
<div style="overflow:auto"><table><thead><tr><th>策略</th><th>追踪步数</th><th>终止原因</th><th>归一化回报</th><th id="prefix">共同阶段误差</th><th>已追踪段误差</th></tr></thead><tbody id="tbl"></tbody></table></div></section>
<footer>每组每段仅测试一次。单步奖励图的高亮区为 E1、E2 共同追踪期间累计奖励差绝对值最大的 50 步，仅供定位。<br>画面取每步执行前的姿态，终止后停在最后一帧。各视窗水平跟随自身骨盆，地面网格间隔 0.5 m。<br>位置误差采用训练环境的身体相对位置指标，按骨盆水平位置与朝向对齐。回报按完整动作时长归一化。</footer>
</main>
<script>
'use strict';
const $=id=>document.getElementById(id);
window.onerror=(msg)=>{$('err').textContent=msg};
const data=__DATA__;
const colors=['#c4d2ee','#ffab8c','#87b8ff','#72e7c7'],titles=['参考动作','E0 · 零样本','E1 · 从零训练','E2 · 联合迁移'];
const unpack=(s,T=Float32Array)=>{const b=atob(s),a=new Uint8Array(b.length);for(let j=0;j<b.length;j++)a[j]=b.charCodeAt(j);return new T(a.buffer)};
const B=data.names.length, pelvis=data.names.indexOf('pelvis'), stride=B*7;
for(const c of data.clips){c.frames=[unpack(c.ref),...c.arms.map(x=>unpack(x.poses))];c.ref=null;for(const a of c.arms)a.poses=null}
const gl=$('gl').getContext('webgl2',{antialias:true,alpha:true});
if(!gl)throw Error('浏览器未启用 WebGL 2，请在支持硬件加速的 Chrome 或 Edge 中打开。');
const prog=gl.createProgram();
function shader(type,src){let sh=gl.createShader(type);gl.shaderSource(sh,'#version 300 es\n'+src);gl.compileShader(sh);if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));gl.attachShader(prog,sh)}
shader(gl.VERTEX_SHADER,`
layout(location=0) in vec3 vertex;
uniform vec3 pos,right,up,eye;
uniform vec4 q;
uniform vec2 scale;
out vec3 v;
void main(){vec3 p=vertex+2.*cross(q.yzw,cross(q.yzw,vertex)+q.x*vertex)+pos;
v=p;gl_Position=vec4(dot(right,p)*scale.x,dot(up,p)*scale.y,-dot(eye,p)*0.12,1.);}
`);
shader(gl.FRAGMENT_SHADER,`
precision highp float;
in vec3 v; out vec4 outCol;
uniform vec3 tint,eye; uniform int mode;
void main(){if(mode==2){outCol=vec4(.23,.31,.4,.52);return;}
vec3 n=normalize(cross(dFdx(v),dFdy(v)));
if(dot(n,eye)<0.)n=-n;
float d=.52+.45*dot(n,normalize(vec3(.4,-.55,1.)));
float rim=pow(1.-max(dot(eye,n),0.),3.);
vec3 color=mode==1?vec3(.17,.21,.29):mix(tint,vec3(.95),.36);
outCol=vec4(color*clamp(d,.26,1.)+tint*.20*rim+vec3(.06),1.);}
`);
gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));gl.useProgram(prog);
const u={};for(const k of ['pos','q','eye','up','right','scale','mode','tint'])u[k]=gl.getUniformLocation(prog,k);
function buf(type,a){gl.bindBuffer(type,gl.createBuffer());gl.bufferData(type,a,gl.STATIC_DRAW)}
function vao(v,f){let g=gl.createVertexArray();gl.bindVertexArray(g);buf(gl.ARRAY_BUFFER,v);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);if(f)buf(gl.ELEMENT_ARRAY_BUFFER,f);return g}
const mesh=data.parts.map(p=>{let v=Float32Array.from(unpack(p.v,Int16Array),x=>x/10000),f=unpack(p.f,Uint32Array);return {vao:vao(v,f),n:f.length,i:p.i,dark:p.dark}});
data.parts=null;
const grid=[];for(let i=-5;i<=5;i+=.5)grid.push(-5,i,0,5,i,0,i,-5,0,i,5,0);
const floor=vao(new Float32Array(grid));gl.enable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.enable(gl.SCISSOR_TEST);
let clip,k=0,angle=0,tilt=.13,zoom=1,going=false,start=0,startFrame=0,orient=0,series,lo,hi;
const cards=titles.map((name,i)=>{let el=document.createElement('div');el.className='card';el.innerHTML='<div><b style="color:'+colors[i]+'">'+name+'</b></div><em hidden>追踪已终止</em><div><span></span></div>';$('labels').append(el);return el});
const fmt=n=>n.toFixed(2), height=(p,j)=>p[j*stride+pelvis*7+2];
function draw(){
const stage=$('stage'),rect=stage.getBoundingClientRect(),ratio=Math.min(window.devicePixelRatio||1,1.75),W=Math.round(rect.width*ratio),H=Math.round(rect.height*ratio);
if($('gl').width!==W||$('gl').height!==H){$('gl').width=W;$('gl').height=H}
const ax=Math.cos(angle),ay=Math.sin(angle),t=Math.cos(tilt),s=Math.sin(tilt);
gl.uniform3f(u.right,ax,ay,0); gl.uniform3f(u.up,-ay*s,ax*s,t);gl.uniform3f(u.eye,ay*t,-ax*t,s);
for(let i=0;i<4;i++){
let card=cards[i],arm=clip.arms[i-1],n=i?arm.steps:clip.n,idx=Math.min(k,n-1),p=clip.frames[i],j=idx*stride,h=j+pelvis*7,px=p[h],py=p[h+1],end=i>0&&idx===n-1&&arm.failed;
card.classList.toggle('stop',!!end);card.querySelector('em').hidden=!end;
card.querySelector('span').textContent=end?'第 '+n+' 步 · '+arm.termination_reasons.join('/'):(i?'位置误差 '+fmt(arm.cm[idx])+' cm':'骨盆高度 '+fmt(p[h+2])+' m');
const r=card.getBoundingClientRect(),x=Math.round((r.left-rect.left)*ratio),y=Math.round((rect.bottom-r.bottom)*ratio),w=Math.round(r.width*ratio),hh=Math.round(r.height*ratio);
gl.scissor(x,y,w,hh);gl.viewport(x,y,w,hh);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
let factor=zoom*Math.min(2*hh/2.48,2*w/2.0);
gl.uniform2f(u.scale,factor/w,factor/hh);gl.uniform3fv(u.tint,colors[i].slice(1).match(/../g).map(x=>parseInt(x,16)/255));
gl.uniform1i(u.mode,2);gl.uniform4f(u.q,1,0,0,0);gl.uniform3f(u.pos,Math.round(px*2)/2-px,Math.round(py*2)/2-py,-.90);
gl.bindVertexArray(floor);gl.drawArrays(gl.LINES,0,grid.length/3);
for(const m of mesh){let b=j+7*m.i;gl.bindVertexArray(m.vao);gl.uniform3f(u.pos,p[b]-px,p[b+1]-py,p[b+2]-.90);gl.uniform4f(u.q,p[b+3],p[b+4],p[b+5],p[b+6]);gl.uniform1i(u.mode,m.dark?1:0);gl.drawElements(gl.TRIANGLES,m.n,gl.UNSIGNED_INT,0)}
}
$('seek').value=k;$('time').innerHTML='<b>'+(k+1)+' / '+clip.n+'</b>　'+fmt(k/50)+' s';plot();
}
function prepare(){
let m=$('metric').selectedIndex;
series=clip.frames.map((p,i)=>m===1?Array.from({length:p.length/stride},(_,j)=>height(p,j)):i?clip.arms[i-1][m===0?'cm':m===2?'rot':'reward']:[]);
lo=Math.min(0,...series.flat());hi=Math.max(.01,...series.flat())*1.05;
$('legend').innerHTML=series.map((a,i)=>a.length?'<b style="color:'+colors[i]+'">━ '+['参考','E0','E1','E2'][i]+'</b>':'').join('');
}
function plot(){
let p=$('plot'),d=window.devicePixelRatio||1,w=p.clientWidth,h=p.clientHeight;if(p.width!==Math.round(w*d)||p.height!==Math.round(h*d)){p.width=Math.round(w*d);p.height=Math.round(h*d)}
let ctx=p.getContext('2d');ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);const X=i=>46+(w-60)*i/(clip.n-1),Y=a=>9+(h-32)*(hi-a)/(hi-lo);
ctx.font='12px monospace';ctx.fillStyle='#aebcd0';ctx.textAlign='right';
for(let i=0;i<=3;i++){let a=lo+(hi-lo)*i/3;ctx.fillText($('metric').selectedIndex===3?a.toFixed(3):fmt(a),40,Y(a)+4);ctx.fillStyle='#334053';ctx.fillRect(46,Y(a),w-60,1);ctx.fillStyle='#aebcd0'}
ctx.textAlign='center';for(let j=0;j<clip.n-20;j+=clip.n>500?250:100)ctx.fillText(j/50+'s',X(j),h-4);
if($('metric').selectedIndex===3&&clip.peak!==null){ctx.fillStyle='#80e3cf22';ctx.fillRect(X(clip.peak),5,X(clip.peak+49)-X(clip.peak),h-25)}
series.forEach((arr,i)=>{ctx.beginPath();ctx.strokeStyle=colors[i];ctx.lineWidth=1.65;arr.forEach((a,j)=>ctx.lineTo(X(j),Y(a)));ctx.stroke()});
if(clip.arms[0].failed){ctx.fillStyle='#ffab8c90';ctx.fillRect(X(clip.arms[0].steps-1),5,1.5,h-25)}
ctx.fillStyle='#f3faff';ctx.fillRect(X(k),4,1.3,h-25);
series.forEach((a,i)=>{if(k>=a.length)return;ctx.fillStyle=colors[i];ctx.beginPath();ctx.arc(X(k),Y(a[k]),3,0,Math.PI*2);ctx.fill()});
}
function pause(){going=false;$('play').textContent='播放'}
function seek(j){pause();k=Math.max(0,Math.min(clip.n-1,j));draw()}
function tick(now){if(!going)return;const frame=startFrame+Math.floor(Math.max(0,now-start)*.05*Number($('speed').value));if(frame!==k){k=Math.min(clip.n-1,frame);draw()}if(k===clip.n-1)pause();else requestAnimationFrame(tick)}
function toggle(){if(going)return pause();if(k===clip.n-1)k=0;going=true;start=performance.now();startFrame=k;$('play').textContent='暂停';requestAnimationFrame(tick)}
function choose(i){
clip=data.clips[i];$('a').classList.toggle('on',!i);$('b').classList.toggle('on',!!i);
const p=clip.frames[0],h=7*pelvis,last=(clip.n-1)*stride+h;
orient=Math.atan2(p[last+1]-p[h+1],p[last]-p[h]);angle=orient-.22;tilt=.13;zoom=1;
$('seek').max=clip.n-1;$('jump').disabled=!clip.arms[0].failed;$('gap').disabled=clip.peak===null;
$('prefix').textContent='前 '+clip.common+' 步位置误差';
$('note').textContent=(clip.arms[0].failed?'橙线标记 E0 终止步。':'')+'点击曲线定位 · 前 '+clip.common+' 步为三组共同追踪区间。误差只统计终止前的有效帧。';
const reasons={anchor_ori:'骨盆姿态超限',anchor_pos:'骨盆高度超限',motion_end:'到达片尾',time_out:'超时'};
$('tbl').innerHTML=clip.arms.map((a,j)=>'<tr><td style="color:'+colors[j+1]+'">'+titles[j+1]+'</td><td>'+a.steps+' / '+clip.n+'</td><td>'+a.termination_reasons.map(k=>reasons[k]||k).join(' · ')+'</td><td>'+a.normalized_return.toFixed(4)+'</td><td>'+fmt(a.prefix)+' cm</td><td>'+fmt(100*a.error_body_pos)+' cm</td></tr>').join('');
prepare();seek(0)}
$('play').onclick=toggle;$('next').onclick=()=>seek(k+1);$('prev').onclick=()=>seek(k-1);
$('gap').onclick=()=>{$('metric').selectedIndex=3;prepare();seek(clip.peak)};
$('jump').onclick=()=>seek(clip.arms[0].steps-51);
$('seek').oninput=e=>seek(Number(e.target.value));$('a').onclick=()=>choose(0);$('b').onclick=()=>choose(1);
$('metric').onchange=()=>{prepare();plot()};$('speed').onchange=()=>{start=performance.now();startFrame=k};
$('side').onclick=()=>{angle=orient;tilt=.06;draw()};$('front').onclick=()=>{angle=orient+Math.PI/2;tilt=.06;draw()};
$('reset').onclick=()=>{angle=orient-.22;tilt=.13;zoom=1;draw()};
$('stage').onpointerdown=e=>{e.currentTarget.setPointerCapture(e.pointerId)};
$('stage').onpointermove=e=>{if(e.currentTarget.hasPointerCapture(e.pointerId)){angle-=e.movementX*.011;tilt=Math.max(-.4,Math.min(1.4,tilt+e.movementY*.009));draw()}};
$('stage').onwheel=e=>{e.preventDefault();zoom=Math.max(.55,Math.min(2.5,zoom*Math.exp(-e.deltaY*.001)));draw()};
function locate(e){seek(Math.round((e.clientX-$('plot').getBoundingClientRect().left-46)/($('plot').clientWidth-60)*(clip.n-1)))}
$('plot').onpointerdown=e=>{e.currentTarget.setPointerCapture(e.pointerId);locate(e)};
$('plot').onpointermove=e=>{if(e.currentTarget.hasPointerCapture(e.pointerId))locate(e)};
document.onkeydown=e=>{if(e.target.tagName==='SELECT')return;if(e.code==='Space'||e.code==='ArrowLeft'||e.code==='ArrowRight'){e.preventDefault();e.code==='Space'?toggle():seek(k+(e.code==='ArrowLeft'?-1:1))}};
window.onresize=()=>draw();choose(0);
</script></html>
'''

if __name__=='__main__':
    main()
