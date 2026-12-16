"""Evaluate the known LAFAN1-40 local run, without W&B network access.

Reuses the pinned official actor, reference goals, simulation and termination.
This is a documented local evaluator, not the authors' released Fig. 4 scorer.
No training optimizer or upstream source is modified.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic')
TASK = 'SuperMimic-GenCoord-G1'
RUN_NAME = 'lafan40_g1_proprio10_return_public_code'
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


def configure_cache():
    cache = ROOT / 'runtime_cache'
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
    os.environ['CUDA_VISIBLE_DEVICES'] = '2'
    os.environ['WANDB_MODE'] = 'offline'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def preflight(run):
    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError(f'Run from {ROOT}')
    if Path(sys.prefix).resolve() != (ROOT / '.venv').resolve() or sys.prefix == sys.base_prefix:
        raise RuntimeError('Use the existing project .venv/bin/python')
    run = Path(run).resolve()
    allowed_run_parents = {
        (ROOT / 'logs' / TASK).resolve(),
        (ROOT / 'logs' / 'lafan40_retrains').resolve(),
    }
    if run.parent not in allowed_run_parents or not (run / 'actor.pt').is_file():
        raise RuntimeError('Expected a local G1 training directory containing actor.pt')
    for name, revision in REVISIONS.items():
        repository = ROOT if name == 'supermimic' else ROOT.parent / name
        head = subprocess.check_output(['git', '-C', str(repository), 'rev-parse', 'HEAD'], text=True).strip()
        if head != revision:
            raise RuntimeError(f'{name}: expected {revision}, found {head}')
        subprocess.run(['git', '-C', str(repository), 'diff', '--exit-code', '--quiet', 'HEAD', '--'], check=True)
    data_root = ROOT / 'data/lafan1_g1_full40'
    manifest_path = data_root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    clips = manifest['clips']
    if len(clips) != 40 or len({row['name'] for row in clips}) != 40:
        raise RuntimeError('Expected 40 distinct manifest clips')
    expected = set()
    for row in clips:
        file = (data_root / row['npz']).resolve()
        if not file.is_relative_to(data_root.resolve()) or sha256(file) != row['npz_sha256']:
            raise RuntimeError(f'Motion data differ from the completed manifest: {file}')
        expected.add(file.name)
    if expected != {file.name for file in (data_root / 'npz').glob('*.npz')}:
        raise RuntimeError('Extra/missing NPZ clips compared with the manifest')
    return run, manifest, sha256(manifest_path)


def checked_training_pid(pid):
    proc = Path('/proc') / str(pid)
    # Open a stable process handle before reading its current command.
    descriptor = os.pidfd_open(pid)
    try:
        args = [part.decode() for part in (proc / 'cmdline').read_bytes().split(b'\0') if part]
        cwd = (proc / 'cwd').resolve()
        environment = (proc / 'environ').read_bytes().split(b'\0')
        if (cwd != ROOT.resolve() or TASK not in args or RUN_NAME not in args
                or not any(arg.endswith('src/supermimic/scripts/train.py') for arg in args)
                or b'CUDA_VISIBLE_DEVICES=2' not in environment):
            raise RuntimeError(f'PID {pid} is not the expected project/GPU-2 training process')
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def ensure_training_stopped():
    """Read only /proc; refuse stopped-run mode if this training is still alive."""
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args = (proc / 'cmdline').read_bytes().split(b'\0')
            if (TASK.encode() in args and RUN_NAME.encode() in args
                    and any(arg.endswith(b'src/supermimic/scripts/train.py') for arg in args)
                    and (proc / 'cwd').resolve() == ROOT.resolve()):
                fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
                if fields[0] != 'Z':
                    raise RuntimeError(f'This training still exists (PID {proc.name}); use its verified pause mode instead')
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


@contextmanager
def paused_training(pid):
    """Pause only the verified training job; a pipe watchdog also handles crashes.

    The watchdog retains a pidfd, so PID reuse cannot signal another job.
    An already stopped job is left stopped rather than resumed unexpectedly.
    """
    descriptor = checked_training_pid(pid)
    reader = writer = None
    guardian = None
    try:
        status = (Path('/proc') / str(pid) / 'status').read_text()
        state = next(line.split()[1] for line in status.splitlines() if line.startswith('State:'))
        if state in ('T', 't'):
            print(f'[PAUSE] Training PID {pid} was already stopped; its state will be preserved.', flush=True)
            yield
            return
        reader, writer = os.pipe()
        code = (
            'import os,signal,sys\n'
            'reader,descriptor=map(int,sys.argv[1:])\n'
            'while os.read(reader,4096): pass\n'
            'try: signal.pidfd_send_signal(descriptor,signal.SIGCONT)\n'
            'except ProcessLookupError: pass\n'
        )
        guardian = subprocess.Popen(
            [sys.executable, '-c', code, str(reader), str(descriptor)],
            pass_fds=(reader, descriptor), start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        os.close(reader)
        reader = None
        signal.pidfd_send_signal(descriptor, signal.SIGSTOP)
        for _ in range(60):
            status = (Path('/proc') / str(pid) / 'status').read_text()
            if any(line.startswith('State:') and line.split()[1] in ('T', 't') for line in status.splitlines()):
                break
            time.sleep(0.05)
        else:
            raise RuntimeError('Could not confirm training was paused')
        print(f'[PAUSE] Training PID {pid} paused temporarily. It will resume on evaluator exit.', flush=True)
        yield
    finally:
        if guardian is not None:
            try:
                signal.pidfd_send_signal(descriptor, signal.SIGCONT)
                print(f'[RESUME] Training PID {pid} resumed.', flush=True)
            except ProcessLookupError:
                print(f'[RESUME] Training PID {pid} has exited.', flush=True)
        for handle in (reader, writer):
            if handle is not None:
                os.close(handle)
        if guardian is not None:
            guardian.wait(timeout=10)
        os.close(descriptor)


def freeze_checkpoint(run, output):
    source = run / 'actor.pt'
    before = source.stat()
    if time.time() - before.st_mtime < 5:
        raise RuntimeError('Checkpoint was just written; rerun after 5 seconds to avoid an incomplete save')
    destination = output / 'actor.pt'
    with source.open('rb') as source_handle, destination.open('xb') as target:
        shutil.copyfileobj(source_handle, target)
    after = source.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError('Checkpoint changed while copying; no evaluation was started')
    return {'source': str(source), 'source_mtime': before.st_mtime,
            'source_mtime_local': datetime.fromtimestamp(before.st_mtime).isoformat(),
            'sha256': sha256(destination), 'bytes': before.st_size}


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
        raise RuntimeError('Physical GPU 2 is not available')
    torch.manual_seed(seed)
    np.random.seed(seed)
    configure_torch_backends()
    # Reconstruct this known launch command, retaining all other pinned defaults.
    cfg = SuperMimicRunnerCfg()
    cfg.actor_obs, cfg.history_length, cfg.sampling_mode = 'proprio', 10, 'return'
    cfg.run_name, cfg.wandb_project = RUN_NAME, 'supermimic'
    cfg.max_iterations, cfg.log_interval, cfg.save_interval = 320000, 10, 4000
    weights = torch.load(output / 'actor.pt', map_location='cpu', weights_only=True)
    if not weights or any(not torch.isfinite(value).all().item() for value in weights.values()):
        raise RuntimeError('Checkpoint is empty or contains non-finite tensors')

    env_cfg = load_env_cfg(TASK, play=True)
    env_cfg.seed = seed
    original_contact_capacity = env_cfg.sim.nconmax
    env_cfg.sim.nconmax = contact_capacity
    buffer_config = {'source_nconmax': original_contact_capacity,
                     'evaluation_nconmax': contact_capacity,
                     'njmax': env_cfg.sim.njmax, 'num_envs': 40,
                     'note': 'Only contact-buffer allocation changed; original solver limits and physical parameters retained'}
    write_json(output / 'physics_buffers.json', buffer_config)
    print(f'[PHYSICS] nconmax {original_contact_capacity} -> {contact_capacity}; njmax={env_cfg.sim.njmax}; checking overflow at physics substeps.', flush=True)
    motion_cfg = env_cfg.commands['motion']
    motion_cfg.motion_file = str(ROOT / 'data/lafan1_g1_full40/npz/*.npz')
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
    env = create_env(env_cfg, 40, 'cuda:0')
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
        if set(names) != {row['name'] for row in manifest['clips']} or len(names) != 40:
            raise RuntimeError('Simulator motion inventory differs from the 40-clip manifest')
        ends = command.motion.motion_ends
        starts = torch.cat([ends.new_zeros(1), ends[:-1]])
        lengths = ends - starts
        expected_lengths = {row['name']: row['output_frames'] for row in manifest['clips']}
        if any(int(lengths[index]) != expected_lengths[name] for index, name in enumerate(names)):
            raise RuntimeError('Loaded clip lengths differ from the conversion manifest')
        env.reset()
        for index, frame in enumerate(starts.tolist()):
            command.reset_to_frame(torch.tensor([index], device='cuda:0'), frame)
        env.unwrapped.scene.write_data_to_sim()
        env.unwrapped.sim.forward()
        command.update_relative_body_poses()
        env.unwrapped.sim.sense()
        obs = env.get_observations()
        history = obs['actor'].unsqueeze(1).repeat(1, cfg.history_length, 1)
        active = torch.ones(40, dtype=torch.bool, device='cuda:0')
        failed = torch.zeros_like(active)
        returns = torch.zeros(40, device='cuda:0')
        steps = torch.zeros(40, dtype=torch.long, device='cuda:0')
        termination_reasons = {name: torch.zeros_like(active) for name in env_cfg.terminations}
        error_sums = {name: torch.zeros(40, device='cuda:0') for name in ('error_anchor_pos', 'error_anchor_rot', 'error_body_pos')}
        reward_ceiling = env.unwrapped.step_dt * sum(term.weight for term in env.cfg.rewards.values() if term.weight > 0)
        motion_task = next(spec for spec in actor.task_specs if spec.name == 'motion')
        print('[EVAL] Loaded actor. Evaluating 40 clips from their first frames.', flush=True)
        for tick in range(int(lengths.max().item()) + 2):
            if not active.any().item():
                break
            with torch.inference_mode():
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
                if (success & (steps != lengths)).any().item():
                    raise RuntimeError('Unexpected full-clip step count; do not publish a mismatched score')
                active &= ~finished
                history = torch.cat([history[:, 1:], obs['actor'].unsqueeze(1)], dim=1)
            if tick % 500 == 0 or not active.any().item():
                print(f'[EVAL] control step {tick + 1}; finished {int((~active).sum())}/40; failed {int(failed.sum())}', flush=True)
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
            'seed': seed, 'clip_count': 40, 'completed_without_failure': int((~failed).sum()),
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
        write_json(output / 'report.json', report)
        print(f"[RESULT] full clips without failure: {report['completed_without_failure']}/40", flush=True)
        print(f"[RESULT] mean normalized return (local protocol): {report['mean_normalized_return']:.6f}", flush=True)
        for row in sorted(rows, key=lambda entry: entry['normalized_return']):
            status = 'FAILED' if row['failed'] else 'COMPLETE'
            print(f"[CLIP] {status} {row['name']}: return={row['normalized_return']:.4f}; "
                  f"completed={row['completion_fraction']:.1%}; "
                  f"anchor_pos_error={row['error_anchor_pos']:.4f} m; "
                  f"termination={','.join(row['termination_reasons'])}", flush=True)
        print(f'[REPORT] {output / "report.json"}', flush=True)
    finally:
        try:
            if overflow_guard is not None:
                write_json(output / 'physics_checks.json', overflow_guard.summary())
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pause-training-pid', type=int,
                      help='Temporarily pause only this verified live training process')
    mode.add_argument('--training-stopped', action='store_true',
                      help='Evaluate saved weights after training exited; never send process signals')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--contact-capacity', type=int, default=256,
                        help='Per-world contact allocation allowance; record in report (default: 256)')
    args = parser.parse_args()
    if args.contact_capacity < 1:
        parser.error('--contact-capacity must be positive')
    run, manifest, manifest_hash = preflight(args.run)
    if args.training_stopped:
        ensure_training_stopped()
    configure_cache()
    output = ROOT / 'logs/lafan40_evaluations' / f'{run.name}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    training_context = paused_training(args.pause_training_pid) if args.pause_training_pid is not None else nullcontext()
    with training_context:
        output.mkdir(parents=True, exist_ok=False)
        checkpoint = freeze_checkpoint(run, output)
        print(f'[CHECKPOINT] Frozen copy of {checkpoint["source"]}, saved at {checkpoint["source_mtime_local"]}', flush=True)
        print(f'[OUTPUT] {output}', flush=True)
        try:
            evaluate(output, manifest, manifest_hash, checkpoint, args.seed, args.contact_capacity)
        except BaseException as error:
            write_json(output / 'evaluation_error.json', {'error': repr(error), 'checkpoint': checkpoint})
            raise


if __name__ == '__main__':
    main()
