"""G1 E0/E1/E2 full-clip evaluation for the two CMU references.
Run from the existing supermimic root. Default is read-only verification.
No training, network uploads, weight edits or process management.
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
    parser.add_argument('--gpu',type=int,default=0)
    args = parser.parse_args()
    manifest, checkpoints = verify()
    if args.command == 'check':
        return
    gpu = gpu_uuid(args.gpu)
    dest = ROOT/'logs/backflip_evaluations'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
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


if __name__=='__main__':
    main()
