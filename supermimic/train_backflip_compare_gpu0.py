"""Two-motion SuperMimic E1/E2 comparison using the pinned official learners.
E1: random initialization. E2: old Actor+World Model; fresh Critic/optimizers/sampler.
Each arm: 8192 environments, seed 0, 50000 raw loop steps by default.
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
    if set(others) - {'1124112'} or index != 0:
        raise RuntimeError(f'GPU {index} is occupied by compute PID(s) {others}; no process was changed')
    if state['free_MiB'] < 32768:
        raise RuntimeError(f'GPU {index} has only {free}/{total} MiB free; training was not started')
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
    gpu = gpu_state(args.gpu)
    print(f'[INPUTS] two motion hashes and baseline Actor/World Model verified; GPU {args.gpu} available.', flush=True)
    print(f'[PLAN] {args.experiment}: {args.raw_steps} RAW loop steps, {args.num_envs} environments, seed {args.seed}.', flush=True)
    print('[PLAN] official ReturnSampler; no optimizer, replay or sampler state inherited.', flush=True)
    return manifest, versions, gpu


def configure_process(output, gpu):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_state(gpu)['uuid']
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
        'fresh_random_initialization':args.experiment=='E1',
        'loaded_checkpoint':str(BASELINE) if args.experiment=='E2' else None,
        'loaded_components':['actor','world_model'] if args.experiment=='E2' else [],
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
        gpu_state(args.gpu)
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
        critic_before = {key:value.detach().clone() for key,value in runner.policy_learner.critic.state_dict().items()}
        if args.experiment == 'E2':
            runner._wm.load_bundle(torch.load(BASELINE/'world_model.pt', map_location='cuda:0', weights_only=True))
            runner.policy_learner.actor.load_state_dict(
                torch.load(BASELINE/'actor.pt', map_location='cuda:0', weights_only=True), strict=True)
        for key, value in runner.policy_learner.critic.state_dict().items():
            if not torch.equal(value, critic_before[key]):
                raise RuntimeError('Critic changed during warm-start loading')
        critic_hash = hashlib.sha256()
        for key,value in sorted(critic_before.items()):
            critic_hash.update(key.encode())
            critic_hash.update(value.contiguous().cpu().numpy().tobytes())
        write_json(output/'initialization.json', {
            'experiment':args.experiment, 'loaded_components':profile['loaded_components'],
            'critic_random_initial_state_sha256':critic_hash.hexdigest(),
            'critic_unchanged_during_loading':True,
            'optimizers_replay_sampler':'fresh', 'baseline_hashes':WEIGHT_HASHES,
        })
        del critic_before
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('train','check'))
    parser.add_argument('--experiment', choices=('both','E1','E2'), default='both')
    parser.add_argument('--gpu', type=int, default=2)
    parser.add_argument('--num-envs', type=int, default=8192)
    parser.add_argument('--raw-steps', type=int, default=50000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.gpu < 0 or args.num_envs < 1 or args.raw_steps < 1 or args.seed < 0:
        parser.error('Invalid GPU, environment count, raw steps or seed')
    args.budget_unit, args.iterations = 'raw_sampling_steps', None
    return args


def run_one(args):
    manifest, versions, hardware = preflight(args)
    if args.command == 'check':
        print('[INPUTS] PASS; no simulator, output directory or training created.', flush=True)
        return 0
    output = args.output or ROOT/'logs/backflip_compare'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/args.experiment
    output = output.resolve()
    if not output.is_relative_to((ROOT/'logs/backflip_compare').resolve()):
        raise RuntimeError('Outputs must be inside project logs/backflip_compare')
    output.mkdir(parents=True, exist_ok=False)
    configure_process(output, args.gpu)
    write_json(output/'process.json', {'pid':os.getpid(), 'experiment':args.experiment,
        'physical_gpu':args.gpu, 'seed':args.seed, 'num_envs':args.num_envs,
        'raw_steps_budget':args.raw_steps, 'started_local':datetime.now().isoformat()})
    old_out, old_err = sys.stdout, sys.stderr
    with (output/'console.log').open('x', encoding='utf-8') as console:
        sys.stdout, sys.stderr = Tee(old_out, console), Tee(old_err, console)
        try:
            print(f'[RUN] {output}', flush=True)
            print(f'[PID] {os.getpid()}', flush=True)
            return train(args, manifest, versions, hardware, output)
        except BaseException as exc:
            if not (output/'failure.json').exists():
                write_json(output/'failure.json', {'stage':'startup', 'error':repr(exc),
                    'traceback':traceback.format_exc(), 'completed_budget':False})
            traceback.print_exc()
            raise
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def main():
    args = parse_args()
    if args.experiment != 'both':
        return run_one(args)
    if args.output is not None:
        raise RuntimeError('--output is only used for internal single-arm workers')
    if args.command == 'check':
        args.experiment = 'E1/E2'
        preflight(args)
        print('[INPUTS] PASS; nothing created.', flush=True)
        return 0
    # Each worker has its own CUDA context, RNG and caches. The next arm starts
    # only after the first process exits and releases GPU memory.
    folder = ROOT/'logs/backflip_compare'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder/'comparison_plan.json', {
        'E1':'random Actor/World Model/Critic',
        'E2':'baseline Actor+World Model, random Critic',
        'num_envs':args.num_envs, 'seed':args.seed, 'raw_steps_each':args.raw_steps,
        'sampling':'official ReturnSampler, fresh per arm',
        'physical_gpu':args.gpu, 'baseline':str(BASELINE),
        'quality_evaluation_complete':False,
    })
    child = None
    stopped = False
    def forward(signum, frame):
        nonlocal stopped
        if not stopped:
            stopped = True
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGTERM)
            print('[STOP] Waiting for active experiment to save; next arm will not start.', flush=True)
    handlers = {sig:signal.signal(sig, forward) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        for experiment in ('E1','E2'):
            if stopped:
                return 130
            command = [sys.executable, '-B', str(Path(__file__).resolve()), 'train',
                '--experiment',experiment, '--gpu',str(args.gpu),
                '--num-envs',str(args.num_envs), '--raw-steps',str(args.raw_steps),
                '--seed',str(args.seed), '--output',str(folder/experiment)]
            print(f'[QUEUE] Starting {experiment}: {folder/experiment}', flush=True)
            child = subprocess.Popen(command, cwd=ROOT)
            code = child.wait()
            if code != 0 or stopped:
                print(f'[QUEUE] {experiment} stopped (exit={code}); remaining experiment not started.', flush=True)
                return code if code > 0 else 130
        states = {arm:json.loads((folder/arm/'initialization.json').read_text()) for arm in ('E1','E2')}
        same_critic = states['E1']['critic_random_initial_state_sha256'] == states['E2']['critic_random_initial_state_sha256']
        summary = {'runs':{arm:json.loads((folder/arm/'finished.json').read_text()) for arm in ('E1','E2')},
            'same_initial_critic':same_critic, 'quality_evaluation_complete':False,
            'note':'Full-motion evaluation is required before claiming either arm is better.'}
        write_json(folder/'comparison_training_summary.json', summary)
        if not same_critic:
            raise RuntimeError('Initial Critic hashes differ: inspect initialization before interpreting comparison')
        print(f'[DONE] E1 and E2 training budgets completed: {folder}', flush=True)
        return 0
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
