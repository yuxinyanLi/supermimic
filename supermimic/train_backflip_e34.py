"""SuperMimic CMU G1, complementary E3 and E4 training and matched evaluation.
Run from the project with .venv/bin/python -B train_backflip_e34.py start
The default queue waits for a free GPU among 1, 3 and 0. No changes to other jobs.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

sys.dont_write_bytecode = True
ROOT = Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic')
TASK = 'SuperMimic-GenCoord-G1'
REVISIONS = {
    'supermimic': '5fb92297ab4fe3d86629d9f0c635334791bb0d5f',
    'mjlab_research': '379c55e88b1dec73f93943e524a879b2ebbf45c5',
}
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

PACKAGES = {'torch': '2.15.0', 'numpy': '2.4.2', 'mujoco-core': '4.0.1',
            'mujoco-warp': '4.0.1', 'warp-lang': '1.19.0', 'wandb': '0.24.2'}
DEFAULT_ENVS = 8192
DEFAULT_ITERATIONS = 5000
LOG_INTERVAL = 10
SAVE_INTERVAL = 4000


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, value, *, replace=False):
    path = Path(path)
    target = path.with_name(path.name+'.tmp') if replace else path
    with target.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False, default=str)
        handle.write('\n')
    if replace:
        os.replace(target, path)


RUN_NAME = "backflip_evaluation"
PAIR = ROOT/'logs/backflip_compare/20261214_215611_621259'
OUT = ROOT/'logs/backflip_ablation'
COMPONENTS = {'E3':['actor'], 'E4':['world_model']}
CRITIC_HASH='68570325352e0609cdd1812e8765a0e50237c54cb44fe3de053363903330b48f'


class Busy(RuntimeError):
    pass


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def final_actor(folder):
    finished=read(folder/'finished.json')
    saved=read(folder/'latest_checkpoint.json')
    if ((folder/'failure.json').exists() or finished.get('completed_budget') is not True
        or finished.get('status')!='budget_complete' or saved.get('reason')!='budget_complete'):
        raise RuntimeError(f'Incomplete run: {folder}')
    for doc in (finished,saved):
        for k,expected in dict(raw_steps_completed=50000,raw_steps_budget=50000,
                policy_update_calls=39995,world_model_update_calls=39995,log_blocks_written=5000).items():
            if doc.get(k)!=expected:
                raise RuntimeError(f'{folder}: unexpected {k}={doc.get(k)}')
    actor=folder/'checkpoints/raw_000050000/actor.pt'
    if digest(actor)!=saved['actor_sha256']:
        raise RuntimeError(f'Final Actor hash mismatch: {actor}')
    return {'source':str(actor),'sha256':saved['actor_sha256']}


def verify_arm(folder,arm,manifest,expected):
    profile=read(folder/'experiment.json')
    init=read(folder/'initialization.json')
    if (read(folder/'data_manifest.json')!=manifest
        or profile['task']!=TASK or profile['num_envs']!=8192 or profile['seed']!=0
        or profile['raw_steps_budget']!=50000 or profile['baseline_hashes']!=WEIGHT_HASHES
        or profile['experiment']!=arm or profile['loaded_components']!=expected
        or profile['runner_cfg']['sampling_mode']!='return'
        or profile['runner_cfg']['history_length']!=10 or profile['runner_cfg']['actor_obs']!='proprio'
        or init['loaded_components']!=expected or init['critic_unchanged_during_loading'] is not True
        or init['critic_random_initial_state_sha256']!=CRITIC_HASH):
        raise RuntimeError(f'Incompatible protocol or initialization: {folder}')
    return final_actor(folder)


def verify_controls(manifest):
    for name,parts in [('E1',[]),('E2',['actor','world_model'])]:
        verify_arm(PAIR/name,name,manifest,parts)
        initial=PAIR/name/'checkpoints/raw_000000000'
        if digest(initial/'actor.pt')!=read(initial/'checkpoint.json')['actor_sha256']:
            raise RuntimeError(f'Invalid step-zero Actor: {name}')


def tensor_hash(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def world_hash(wm):
    return {k:tensor_hash(v) for k,v in sorted(wm.bundle().items())}


def load_one_component(torch,runner,arm):
    actor,wm,critic=runner.policy_learner.actor,runner._wm,runner.policy_learner.critic
    initial_actor=tensor_hash(actor.state_dict())
    initial_wm=world_hash(wm)
    initial_critic=tensor_hash(critic.state_dict())
    if initial_critic!=CRITIC_HASH:
        raise RuntimeError('Random Critic differs from E1/E2; no training performed')
    def actor_start(control):
        return tensor_hash(torch.load(PAIR/control/'checkpoints/raw_000000000/actor.pt',
                                     map_location='cpu',weights_only=True))
    if initial_actor!=actor_start('E1'):
        raise RuntimeError('Random Actor differs from E1 at step zero')
    if arm=='E3':
        actor.load_state_dict(torch.load(BASELINE/'actor.pt',map_location='cuda:0',weights_only=True),strict=True)
        if world_hash(wm)!=initial_wm or tensor_hash(actor.state_dict())!=actor_start('E2'):
            raise RuntimeError('E3 failed Actor-only initialization check')
    elif arm=='E4':
        bundle=torch.load(BASELINE/'world_model.pt',map_location='cuda:0',weights_only=True)
        wm.load_bundle(bundle)
        if (tensor_hash(actor.state_dict())!=initial_actor or
            world_hash(wm)!={k:tensor_hash(bundle[k]) for k in ('dynamics','sim_context')}):
            raise RuntimeError('E4 failed World-Model-only initialization check')
    else:
        raise ValueError(arm)
    if tensor_hash(critic.state_dict())!=initial_critic:
        raise RuntimeError('Loading changed the Critic')
    return dict(experiment=arm,loaded_components=COMPONENTS[arm],baseline_hashes=WEIGHT_HASHES,
                critic_random_initial_state_sha256=initial_critic,critic_unchanged_during_loading=True,
                optimizers_replay_sampler='fresh',actor_before=initial_actor,actor_after=tensor_hash(actor.state_dict()),
                world_model_before=initial_wm,world_model_after=world_hash(wm),matched_controls=True)


def gpu_state(index):
    raw = subprocess.check_output(['nvidia-smi', f'--id={index}',
        '--query-gpu=index,uuid,name,memory.total,memory.free', '--format=csv,noheader,nounits'], text=True).strip()
    fields = [value.strip() for value in raw.split(',')]
    if len(fields) != 5:
        raise RuntimeError('Cannot interpret GPU inventory')
    number, identity, name, total, free = fields
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                                          '--format=csv,noheader'], text=True)
    others = []
    for line in processes.splitlines():
        parts = [value.strip() for value in line.split(',')]
        if len(parts) == 2 and parts[1] == identity and parts[0] != str(os.getpid()):
            others.append(parts[0])
    state = {'physical_gpu': int(number), 'uuid': identity, 'name': name,
             'total_MiB': float(total), 'free_MiB': float(free), 'other_compute_pids': others}
    if others:
        raise Busy(f'GPU {index} is occupied by compute PID(s) {others}; no process was changed')
    if state['free_MiB'] < .85*state['total_MiB']:
        raise Busy(f'GPU {index} has only {free}/{total} MiB free; training was not started')
    return state


def preflight(args):
    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError(f'Run from {ROOT}')
    if Path(sys.prefix).resolve() != (ROOT/'.venv').resolve() or sys.prefix == sys.base_prefix:
        raise RuntimeError('Use the existing project .venv/bin/python')
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError('Use the existing Python 3.13 environment')
    for name, revision in REVISIONS.items():
        repo = ROOT if name == 'supermimic' else ROOT.parent/name
        actual = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        if actual != revision:
            raise RuntimeError(f'{name}: source revision differs')
        subprocess.run(['git','-C',str(repo),'diff','--quiet','--exit-code','HEAD','--'],check=True)
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    if versions != PACKAGES:
        raise RuntimeError(f'Existing package versions differ: {versions}; nothing was installed or updated')
    import numpy as np
    manifest = {'clips': []}
    joint_order = None
    for filename, expected in MOTIONS:
        path = Path(filename)
        if digest(path) != expected:
            raise RuntimeError(f'Motion hash changed: {path}')
        with np.load(path, allow_pickle=False) as clip:
            names = clip['joint_names'].tolist()
            if len(names) != 29 or len(set(names)) != 29:
                raise RuntimeError(f'Expected 29 distinct G1 joints: {path}')
            if joint_order is not None and names != joint_order:
                raise RuntimeError('Two motions have different joint orders')
            joint_order = names
            if float(clip['fps'].item()) != 50.0:
                raise RuntimeError(f'Motion must be 50 Hz: {path}')
            frames = clip['joint_pos'].shape[0]
            if frames < 2:
                raise RuntimeError(f'Motion has fewer than two frames: {path}')
            for key, width in {'joint_pos':29, 'joint_vel':29,
                    'root_pos_w':3, 'root_quat_w':4,
                    'root_lin_vel_w':3, 'root_ang_vel_w':3}.items():
                value = clip[key]
                if value.shape != (frames, width) or not np.isfinite(value).all():
                    raise RuntimeError(f'Invalid {key} in {path}')
            if not np.allclose(np.linalg.norm(clip['root_quat_w'], axis=1), 1.0, atol=.01):
                raise RuntimeError(f'Invalid quaternion norms: {path}')
        manifest['clips'].append({'name':path.stem, 'npz':str(path),
            'npz_sha256':expected, 'output_frames':frames, 'fps':50.0})
    for filename, expected in WEIGHT_HASHES.items():
        if digest(BASELINE/filename) != expected:
            raise RuntimeError(f'Baseline weights changed: {filename}')
    manifest['joint_names'] = joint_order
    manifest['sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    free_gib = shutil.disk_usage(ROOT).free/2**30
    if free_gib < 10:
        raise RuntimeError(f'Only {free_gib:.1f} GiB free on the project disk; at least 10 GiB is required')
    verify_controls(manifest)
    gpu = gpu_state(args.gpu) if args.gpu is not None else None
    print('[INPUTS] E1/E2 controls, pinned sources, CMU hashes, LAFAN40 weights and software verified.',flush=True)
    print(f'[PLAN] {args.experiment}: {args.raw_steps} RAW loop steps, {args.num_envs} environments, seed {args.seed}.', flush=True)
    print('[PLAN] official ReturnSampler; no optimizer, replay or sampler state inherited.', flush=True)
    return manifest, versions, gpu


def configure_process(output, gpu):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    os.environ['WANDB_MODE'] = 'offline'
    os.environ['WANDB_CONSOLE'] = 'off'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    for variable, folder in {
        'TMPDIR':'tmp','XDG_CACHE_HOME':'xdg','TORCHINDUCTOR_CACHE_DIR':'inductor',
        'TRITON_CACHE_DIR':'triton','CUDA_CACHE_PATH':'cuda',
        'TORCH_EXTENSIONS_DIR':'torch_extensions','WANDB_CACHE_DIR':'wandb_cache',
        'WANDB_DATA_DIR':'wandb_data','WANDB_CONFIG_DIR':'wandb_config',
    }.items():
        path = output/'cache'/folder
        path.mkdir(parents=True,exist_ok=False)
        os.environ[variable]=str(path)
    os.environ['TMP']=os.environ['TEMP']=os.environ['TMPDIR']


def atomic_torch_save(torch, value, path):
    path=Path(path)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('xb') as handle:
        torch.save(value,handle)
    os.replace(temporary,path)


def checkpoint(torch, runner, output, counts, reason, numpy):
    """Read live state only after a complete collection/update cycle."""
    torch.cuda.synchronize()
    modules=[runner.policy_learner.actor,runner._wm.dynamics,runner.policy_learner.critic]
    if any(not torch.isfinite(p).all().item() for module in modules for p in module.parameters()):
        raise RuntimeError('Non-finite model parameters; last complete checkpoint preserved')
    if shutil.disk_usage(output).free < 2*2**30:
        raise RuntimeError('Less than 2 GiB disk free; last complete checkpoint preserved')
    folder=output/'checkpoints'/f'raw_{counts["raw_steps_completed"]:09d}'
    folder.mkdir(parents=True,exist_ok=False)
    actor=runner.policy_learner.actor.state_dict()
    with (folder/'actor.pt').open('xb') as handle:
        torch.save(actor,handle)
    info={**counts,'reason':reason,'actor_sha256':digest(folder/'actor.pt')}
    write_json(folder/'checkpoint.json',info)
    sampler=runner._sampler
    sampler_state={name:value for name,value in vars(sampler).items() if name!='cfg'}
    # Keeping optimizer/sampler/RNG state is useful for recovery. Replay and
    # simulator states are intentionally absent, so exact continuation is NOT
    # promised and there is no resume flag in this fresh-training entry point.
    bundle={
        'actor':actor,'world_model':runner._wm.bundle(),
        'critic':runner.policy_learner.critic.state_dict(),
        'wm_optimizers':[opt.state_dict() for opt in runner.world_model_learner.optimizers],
        'actor_optimizers':[opt.state_dict() for opt in runner.policy_learner.actor_optimizers],
        'critic_optimizers':[opt.state_dict() for opt in runner.policy_learner.critic_optimizers],
        'return_sampler':sampler_state,'counts':dict(counts),
        'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
        'numpy_rng':numpy.random.get_state(),'python_rng':random.getstate(),
        'exact_resume_available':False,'missing_for_exact_resume':['replay_buffer','simulator_state','CUDA_graph_runtime'],
    }
    atomic_torch_save(torch,bundle,output/'latest_training_state.pt')
    atomic_torch_save(torch,actor,output/'actor.pt')
    atomic_torch_save(torch,runner._wm.bundle(),output/'world_model.pt')
    atomic_torch_save(torch,runner.policy_learner.critic.state_dict(),output/'critic.pt')
    write_json(output/'latest_checkpoint.json',info,replace=True)
    print(f'[SAVE] raw={counts["raw_steps_completed"]}; {folder}',flush=True)


def configure_warning_display(env, output):
    """Mute only repeated solver-limit prints, preserving all other warning bits."""
    import mujoco_warp as mjw

    sim = env.unwrapped.sim
    options = sim.wp_model.opt
    overflow_type = getattr(mjw, 'OverflowType', None)
    names = ('ITERATIONS', 'LS_ITERATIONS')
    report = {'requested_suppressed_names': list(names), 'suppressed_names': [],
              'solver_parameters_changed': False, 'other_warning_bits_preserved': True,
              'scope': 'MuJoCo Warp warning display only; overflow flags remain active'}
    if overflow_type is None or not hasattr(options, 'warn_overflow'):
        report['applied'] = False
        report['reason'] = 'This build does not expose the selective warning display API'
    else:
        before = int(options.warn_overflow)
        mask = 0
        for name in names:
            flag = getattr(overflow_type, name, None)
            if flag is not None:
                mask |= int(flag)
                report['suppressed_names'].append(name)
        # Integer complement preserves even warning bits unknown to the enum.
        after = before & ~mask
        if after != before:
            options.warn_overflow = after
            # Warning options are captured by the simulation's CUDA graphs.
            sim.create_graph()
        report.update(applied=bool(mask), warn_overflow_before=before,
                      warn_overflow_after=int(options.warn_overflow), muted_mask=mask)
        if int(options.warn_overflow) != after:
            raise RuntimeError('Selective solver-warning display configuration did not apply')
    write_json(output/'warning_display.json', report)
    if report['applied']:
        print('[DISPLAY] Repeated solver-limit warning prints muted: '+
              ', '.join(report['suppressed_names'])+'; other warnings remain enabled.', flush=True)
    else:
        print('[WARN] Selective solver-warning display control unavailable; warnings remain visible.', flush=True)
    return report


class Tee:
    def __init__(self, original, handle):
        self.original,self.handle=original,handle
    def write(self,value):
        self.original.write(value);self.handle.write(value);self.handle.flush()
        return len(value)
    def flush(self):
        self.original.flush();self.handle.flush()
    def isatty(self):return False
    @property
    def encoding(self):return self.handle.encoding


def train(args, manifest, versions, hardware, output):
    import numpy as np
    import torch
    import wandb
    import mjlab.tasks
    import supermimic.tasks
    from mjlab.tasks.registry import load_env_cfg
    from mjlab.utils.torch import configure_torch_backends
    from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg, Ratio
    from supermimic.envs.world_model_env import sample_start
    from supermimic.scripts.train_utils import create_env
    if not torch.cuda.is_available() or not hasattr(torch.optim,'Muon'):
        raise RuntimeError('Existing CUDA/PyTorch does not provide the official training requirements')
    configure_torch_backends()
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    cfg=SuperMimicRunnerCfg()
    cfg.actor_obs,cfg.history_length,cfg.sampling_mode='proprio',10,'return'
    cfg.max_iterations,cfg.log_interval,cfg.save_interval=args.raw_steps,LOG_INTERVAL,SAVE_INTERVAL
    cfg.run_name=f'backflip_{args.experiment}_{output.parent.name}'
    cfg.wandb_project='supermimic_lyxy'
    cfg.wandb_run_path=None
    env_cfg=load_env_cfg(TASK,play=False)
    env_cfg.seed=args.seed
    env_cfg.commands['motion'].motion_file=[row['npz'] for row in manifest['clips']]
    env_cfg.commands['motion'].sampling_mode='external'
    profile={
        'task':TASK,'experiment':args.experiment,
        'fresh_random_initialization':False,
        'loaded_checkpoint':str(BASELINE),
        'loaded_components':COMPONENTS[args.experiment],
        'critic_initialization':'random_seed_0', 'optimizer_initialization':'fresh',
        'sampler_initialization':'fresh', 'baseline_hashes':WEIGHT_HASHES,
        'seed':args.seed,'num_envs':args.num_envs,'raw_steps_budget':args.raw_steps,
        'requested_budget_unit':args.budget_unit,'requested_log_iterations':args.iterations,
        'log_blocks_budget':math.ceil(args.raw_steps/LOG_INTERVAL),
        'source_log_interval_raw_steps':cfg.log_interval,'checkpoint_interval_raw_steps':SAVE_INTERVAL,
        'runner_cfg':asdict(cfg),'env_cfg':asdict(env_cfg),'revisions':REVISIONS,
        'packages':versions,'gpu_preflight':hardware,'dataset_manifest_sha256':manifest['sha256'],
        'entrypoint_sha256':digest(Path(__file__)),'early_stop_on_return':False,
        'online_wandb':False,'training_algorithm':'unchanged pinned official step, world-model and policy learners, ReturnSampler, optimizer and precision paths',
        'io_changes':'offline scalar logs; local retained actor checkpoints; atomic latest training state; no artifact upload/pruning',
        'budget_note':'Raw loop steps are explicit. Equality to the paper iteration unit is not independently verified.',
    }
    write_json(output/'experiment.json',profile)
    write_json(output/'data_manifest.json',manifest)
    env=None;run=None;stop_requested=False
    counts={'raw_steps_completed':0,'policy_update_calls':0,'world_model_update_calls':0,
            'log_blocks_written':0,'raw_steps_budget':args.raw_steps}
    def stop(signum,frame):
        nonlocal stop_requested
        stop_requested=True
        print(f'[STOP] signal={signum}; finish the current collection/update cycle, then save.',flush=True)
    handlers={sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
    latest_saved=-1
    completed=False
    started=time.monotonic()
    try:
        # Check again immediately before allocation; this is not a GPU reservation.
        if gpu_state(args.gpu)['uuid'] != hardware['uuid']:
            raise RuntimeError('GPU changed during startup')
        run=wandb.init(project=cfg.wandb_project,name=cfg.run_name,
            id=args.experiment.lower()+'-'+uuid.uuid4().hex[:12],mode='offline',dir=str(output),
            config={'env_cfg':asdict(env_cfg),'runner_cfg':asdict(cfg),'backflip_comparison':profile},
            settings=wandb.Settings(symlink=False,x_disable_stats=True,console='off',save_code=False))
        env=create_env(env_cfg,args.num_envs,'cuda:0')
        configure_warning_display(env,output)
        runner=SuperMimicRunner(env,cfg,TASK,registry_name=None,device='cuda:0')
        if abs(env.unwrapped.step_dt - .02) > 1e-9:
            raise RuntimeError('Control rate differs from the 50 Hz motions')
        if list(runner.motion.motion_names) != [row['name'] for row in manifest['clips']]:
            raise RuntimeError('Loaded motion inventory/order differs from the two-clip manifest')
        init = load_one_component(torch,runner,args.experiment)
        write_json(output/'initialization.json', init)
        print(f'[INIT] {args.experiment}: loaded {profile["loaded_components"]}; Critic remains freshly initialized.', flush=True)
        if runner._sampler is None:
            raise RuntimeError('Return-based adaptive sampling was not constructed')
        print('[ADAPTIVE] official ReturnSampler active; external motion reset distribution.',flush=True)
        print('[OPTIMIZERS] '+', '.join(type(o).__name__ for o in
            runner.world_model_learner.optimizers+runner.policy_learner.actor_optimizers+runner.policy_learner.critic_optimizers),flush=True)
        env.reset();runner._seed_sim_history()
        rate=args.num_envs/cfg.wm.num_batches/cfg.wm.batch_size/cfg.wm.horizon*cfg.replay_ratio
        schedule=Ratio(rate)
        print(f'[BUDGET] {args.raw_steps} raw steps; update scheduling rate={rate:.6f}; no reward-based early exit.',flush=True)
        checkpoint(torch,runner,output,counts,args.experiment+'_initialization',np)
        latest_saved=0
        collected=0;wm_seconds=policy_seconds=0.;last_log=time.monotonic();losses={}
        progress=output/'progress.jsonl'
        with progress.open('x',encoding='utf-8') as progress_file:
            for index in range(args.raw_steps):
                if stop_requested:break
                collected+=runner.step()
                counts['raw_steps_completed']=index+1
                for _ in range(schedule(index)):
                    if runner.replay_buffer.num_transitions<cfg.wm.horizon:continue
                    wm_data=(runner.replay_buffer.sample(cfg.wm.horizon,cfg.wm.batch_size)
                             for _ in range(cfg.wm.num_batches))
                    starts=(sample_start(runner.replay_buffer,cfg.history_length,cfg.policy.batch_size)
                            for _ in range(cfg.policy.num_batches))
                    tick=time.monotonic()
                    losses.update(runner.world_model_learner.update(wm_data))
                    counts['world_model_update_calls']+=1
                    wm_seconds+=time.monotonic()-tick
                    tick=time.monotonic()
                    losses.update(runner.policy_learner.update(starts))
                    counts['policy_update_calls']+=1
                    policy_seconds+=time.monotonic()-tick
                if index%cfg.log_interval==0:
                    if any((not torch.isfinite(v).all().item()) if torch.is_tensor(v)
                           else (isinstance(v,(float,int)) and not math.isfinite(v))
                           for v in losses.values()):
                        raise RuntimeError('Non-finite training loss; keeping last complete checkpoint')
                    now=time.monotonic()
                    runner.logger.log(it=counts['log_blocks_written'],
                        total_it=math.ceil(args.raw_steps/cfg.log_interval),
                        collect_time=max(0.,now-last_log-wm_seconds-policy_seconds),
                        wm_learn_time=wm_seconds,policy_learn_time=policy_seconds,
                        loss_dict=losses,num_collected_steps=collected)
                    counts['log_blocks_written']+=1
                    record={**counts,'elapsed_wall_seconds':time.monotonic()-started}
                    progress_file.write(json.dumps(record)+'\n');progress_file.flush()
                    write_json(output/'progress.json',record,replace=True)
                    print(f'[PROGRESS] raw={index+1}/{args.raw_steps}; policy_update_calls={counts["policy_update_calls"]}; log_blocks={counts["log_blocks_written"]}',flush=True)
                    collected=0;wm_seconds=policy_seconds=0.;last_log=time.monotonic()
                if counts['raw_steps_completed']%SAVE_INTERVAL==0:
                    checkpoint(torch,runner,output,counts,'periodic',np)
                    latest_saved=counts['raw_steps_completed']
            completed=counts['raw_steps_completed']==args.raw_steps
        reason='budget_complete' if completed else 'requested_stop'
        write_json(output/'progress.json',{**counts,'status':reason,
            'elapsed_wall_seconds':time.monotonic()-started},replace=True)
        if latest_saved!=counts['raw_steps_completed']:
            checkpoint(torch,runner,output,counts,reason,np)
        write_json(output/'finished.json',{**counts,'status':reason,'completed_budget':completed,
            'stop_requested':stop_requested,'wall_seconds':time.monotonic()-started,
            'convergence_verified':False,'note':'Budget completion is not a substitute for independent full-motion evaluation.'})
        print(f'[DONE] {reason}; raw={counts["raw_steps_completed"]}/{args.raw_steps}; {output}',flush=True)
        return 0 if completed else 130
    except BaseException as exc:
        write_json(output/'failure.json',{**counts,'error':repr(exc),'traceback':traceback.format_exc(),
            'last_complete_checkpoint_raw_step':latest_saved,'completed_budget':False})
        print(f'[FAILED] Last complete checkpoint raw={latest_saved}; inspect {output/"failure.json"}',flush=True)
        raise
    finally:
        for sig,handler in handlers.items():signal.signal(sig,handler)
        try:
            if env is not None:env.close()
        finally:
            if run is not None:wandb.finish()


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


sha256 = digest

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


def stamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S_%f')


def get_completed(arm,manifest):
    for folder in sorted(OUT.glob('*/'+arm),reverse=True):
        marker=folder/'finished.json'
        if marker.exists() and read(marker).get('completed_budget'):
            verify_arm(folder,arm,manifest,COMPONENTS[arm])
            return folder
    return None


def report_results(dest,summary):
    write_json(dest/'summary.json',summary)
    effects=[]
    for name in [row['name'] for row in summary['E1']]:
        scores={}
        for arm,rows in summary.items():
            r=next(x for x in rows if x['name']==name)
            scores[arm]=r['normalized_return']
            print(f"[RESULT] {arm} {name} {r['steps']}/{r['full_clip_steps']} "
                  f"return={scores[arm]:.5f} body={100*r['error_body_pos']:.2f}cm "
                  f"reason={r['termination_reasons']}",flush=True)
        y1,y2,y3,y4=(scores[k] for k in ('E1','E2','E3','E4'))
        effect=dict(clip=name,normalized_returns=scores,
            actor_with_random_wm=y3-y1,actor_with_pretrained_wm=y2-y4,
            wm_with_random_actor=y4-y1,wm_with_pretrained_actor=y2-y3,
            interaction=y2-y3-y4+y1)
        effects.append(effect)
        print(f"[DELTA] {name} E3-E1={y3-y1:+.5f} E4-E1={y4-y1:+.5f} "
              f"E2-E4={y2-y4:+.5f} E2-E3={y2-y3:+.5f} interaction={effect['interaction']:+.5f}")
    write_json(dest/'effects.json',{'effects':effects,'metric':'normalized_return',
                'limit':'One training seed and one rollout per clip per arm. Descriptive only.'})


def learning_windows(dest,folders):
    """Match log IDs, including when the first few reward fields are missing."""
    import csv
    import re
    from statistics import fmean
    logs={}
    keys=('Mean reward','Mean episode length','Metrics/motion/error_body_pos',
          'Metrics/motion/error_body_rot','Metrics/motion/error_joint_pos','Loss/state')
    for arm,folder in folders.items():
        blocks=logs[arm]={}
        block=None
        with (folder/'console.log').open(encoding='utf-8',errors='replace') as handle:
            for line in handle:
                if 'Learning iteration' in line:
                    match=re.search(r'Learning iteration\s+(\d+)/5000',line)
                    if match:
                        i=int(match[1])
                        if i in blocks:
                            raise ValueError('Duplicate log index in '+arm)
                        block=blocks[i]={}
                elif block is not None and ':' in line:
                    key,_,value=line.strip().partition(':')
                    if key in keys:
                        x=float(value)
                        if math.isfinite(x):
                            block[key]=x
        if set(blocks)!=set(range(5000)):
            raise ValueError('Missing log blocks in '+arm)
    with (dest/'training_windows.csv').open('x',newline='',encoding='utf-8-sig') as handle:
        writer=csv.writer(handle)
        writer.writerow(['first_log_1based','last_log_1based','metric','matched_count','E1','E2','E3','E4',
                         'E3-E1','E4-E1','E2-E4','E2-E3','E2-E3-E4+E1'])
        for lo,hi in [(0,100),(0,500),(400,500),(900,1000),(2400,2500),(4900,5000)]:
            for key in keys:
                ids=[i for i in range(lo,hi) if all(key in data[i] for data in logs.values())]
                if not ids:
                    print('[WARN] No common records:',key,lo,hi)
                    writer.writerow([lo+1,hi,key,0]+['']*9)
                    continue
                a,b,c,d=[fmean(logs[arm][i][key] for i in ids) for arm in ('E1','E2','E3','E4')]
                writer.writerow([lo+1,hi,key,len(ids),a,b,c,d,c-a,d-a,b-d,b-c,b-c-d+a])
                if key=='Mean reward':
                    print(f'[TRAIN] logs {lo+1}-{hi} matched={len(ids)} reward '
                          f'E1={a:.3f} E2={b:.3f} E3={c:.3f} E4={d:.3f}',flush=True)
    print('[CSV]',dest/'training_windows.csv',flush=True)


def evaluate_arms(dest,manifest,folders):
    import gc
    import torch
    summary={}
    for arm,folder in folders.items():
        out=dest/arm
        out.mkdir()
        print('[EVAL]',arm,folder,flush=True)
        checkpoint=final_actor(folder)
        report=evaluate(out,manifest,manifest['sha256'],checkpoint,seed=0)
        summary[arm]=report['clips']
        gc.collect()
        torch.cuda.empty_cache()
    report_results(dest,summary)


def worker(args):
    folder=args.folder.resolve()
    if folder.parent!=OUT.resolve() or not (folder/'plan.json').is_file():
        raise RuntimeError('Expected queue output folder')
    manifest,versions,gpu=preflight(args)
    output=folder/args.experiment
    output.mkdir(exist_ok=False)
    configure_process(output,gpu['uuid'])
    write_json(output/'process.json',dict(pid=os.getpid(),experiment=args.experiment,
        gpu=gpu,started_local=datetime.now().isoformat(),seed=0,num_envs=8192,raw_steps_budget=50000))
    old_out,old_err=sys.stdout,sys.stderr
    with (output/'console.log').open('x',encoding='utf-8') as handle:
        sys.stdout,sys.stderr=Tee(old_out,handle),Tee(old_err,handle)
        try:
            if args.experiment=='evaluation':
                os.environ['WANDB_MODE']='disabled'
                folders={'E1':PAIR/'E1','E2':PAIR/'E2'}
                for arm in COMPONENTS:
                    folders[arm]=get_completed(arm,manifest)
                init=[read(folders[a]/'initialization.json') for a in COMPONENTS]
                if init[0]['world_model_before']!=init[1]['world_model_before']:
                    raise RuntimeError('E3 and E4 random World Model initializations differ')
                write_json(output/'sources.json',folders)
                try:
                    learning_windows(output,folders)
                except (OSError,ValueError) as exc:
                    print('[WARN] Cannot extract training windows:',exc,flush=True)
                evaluate_arms(output,manifest,folders)
                return 0
            return train(args,manifest,versions,gpu,output)
        except BaseException as exc:
            if not (output/'failure.json').exists():
                write_json(output/'failure.json',{'error':repr(exc),'traceback':traceback.format_exc()})
            traceback.print_exc()
            raise
        finally:
            sys.stdout,sys.stderr=old_out,old_err


def gpu_candidates(ids):
    available=[]
    for i in ids:
        try:
            state=gpu_state(i)
        except Busy as exc:
            print('[BUSY]',exc,flush=True)
        else:
            print(f"[FREE] GPU {i} free={state['free_MiB']:.0f} MiB",flush=True)
            available.append(i)
    return available


def queue(args):
    folder=args.folder
    plan=read(folder/'plan.json')
    child=None
    stopped=False
    def forward(signum,frame):
        nonlocal stopped
        stopped=True
        if child is not None and child.poll() is None:
            child.terminate()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,forward)
    print(f'[QUEUE] pid={os.getpid()} output={folder}',flush=True)
    preferred=list(args.gpus)
    manifest=read(PAIR/'E1/data_manifest.json')
    for arm in [*COMPONENTS,'evaluation']:
        if stopped:
            return 130
        if arm in COMPONENTS:
            completed=get_completed(arm,manifest)
            if completed:
                print('[SKIP] Already complete:',completed,flush=True)
                continue
        while not stopped:
            available=gpu_candidates(preferred)
            if available:
                break
            print(f'[WAIT] {arm} {datetime.now().isoformat(timespec="seconds")} retry in 60 s',flush=True)
            for _ in range(60):
                if stopped:
                    return 130
                time.sleep(1)
        if stopped:
            return 130
        gpu=available[0]
        preferred=[gpu]+[i for i in preferred if i!=gpu]
        if digest(__file__)!=plan['script_sha256']:
            raise RuntimeError('Queue script changed while waiting')
        command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'_worker',
                 '--folder',str(folder),'--experiment',arm,'--gpu',str(gpu)]
        print(f'[START] {arm} GPU {gpu}',flush=True)
        child=subprocess.Popen(command,cwd=ROOT,pass_fds=(args.lock_fd,))
        if stopped:
            child.terminate()
        code=child.wait()
        if code or stopped:
            print(f'[STOP] {arm} exit={code}. No remaining tasks started.',flush=True)
            return 130 if stopped or code<0 else code
        if arm in COMPONENTS:
            verify_arm(folder/arm,arm,manifest,COMPONENTS[arm])
        print('[COMPLETE]',arm,flush=True)
    print('[DONE]',folder/'evaluation/effects.json',flush=True)
    return 0


def status():
    logs=sorted(OUT.glob('*/queue.log'))
    if not logs:
        print('No E3/E4 queue log found')
        return
    log=logs[-1]
    print('[LOG]',log)
    from collections import deque
    with log.open(errors='replace') as f:
        recent=deque((x.strip() for x in f if x.startswith(('[QUEUE]','[WAIT]','[START]','[INIT]',
            '[SAVE]','[COMPLETE]','[STOP]','[FAILED]','[DONE]','[SKIP]','[RESULT]','[DELTA]'))),maxlen=14)
    for line in recent:
        print(line)
    for arm in COMPONENTS:
        paths=sorted(OUT.glob('*/'+arm+'/progress.json'))
        if paths:
            r=read(paths[-1])
            print(f"[{arm}] {r['raw_steps_completed']}/50000 policy updates={r['policy_update_calls']}")
    with log.open('rb') as f:
        f.seek(max(0,log.stat().st_size-2400))
        print('\n'.join(f.read().decode(errors='replace').splitlines()[-6:]))


def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('command',choices=['check','start','status','_queue','_worker'])
    p.add_argument('--gpus',nargs='+',type=int,default=[1,3,0])
    p.add_argument('--gpu',type=int,help=argparse.SUPPRESS)
    p.add_argument('--folder',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--lock-fd',type=int,help=argparse.SUPPRESS)
    p.add_argument('--experiment',choices=(*COMPONENTS,'evaluation'),help=argparse.SUPPRESS)
    args=p.parse_args()
    args.seed,args.num_envs,args.raw_steps,args.budget_unit,args.iterations=0,8192,50000,'raw_sampling_steps',None
    if args.command=='status':
        return status()
    if args.command in ('_queue','_worker'):
        if not args.folder or args.folder.resolve().parent!=OUT.resolve():
            p.error('Invalid internal folder')
        if args.command=='_worker':
            return worker(args)
        return queue(args)
    if args.gpu is not None or args.experiment or args.folder or min(args.gpus)<0:
        p.error('For check/start use --gpus followed by one or more GPU numbers')
    args.experiment='E3 then E4'
    manifest,_,_=preflight(args)
    ready=gpu_candidates(args.gpus)
    if args.command=='check':
        print('[CHECK] Ready GPUs:',ready,'| no files written, no job started.')
        return 0
    OUT.mkdir(exist_ok=True,parents=True)
    lock=os.open(OUT,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('[ACTIVE] Queue already running. No duplicate started.')
        return status()
    if all(get_completed(a,manifest) for a in COMPONENTS) and list(OUT.glob('*/evaluation/effects.json')):
        print('[COMPLETE] Both arms and matched evaluation already finished.')
        return status()
    folder=OUT/stamp()
    folder.mkdir(exist_ok=False)
    write_json(folder/'plan.json',dict(components=COMPONENTS,controls=str(PAIR),source=str(BASELINE),
        seed=0,num_envs=8192,raw_steps=50000,sampling='ReturnSampler',candidate_gpus=args.gpus,
        script_sha256=digest(__file__),evaluation='E1 E2 E3 E4, both clips, one rollout each'))
    command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'_queue','--folder',str(folder),
             '--lock-fd',str(lock),'--gpus',*map(str,args.gpus)]
    with (folder/'queue.log').open('xb') as log:
        proc=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,
            stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock,))
    os.close(lock)
    print('[SUBMITTED] background PID',proc.pid)
    print('[LOG]',folder/'queue.log')
    print('[STATUS] .venv/bin/python -B train_backflip_e34.py status')
    time.sleep(2)
    status()
    if proc.poll() not in (None,0):
        return proc.returncode


if __name__=='__main__':
    raise SystemExit(main())
