#!/usr/bin/env python3
"""Play completed K1 checkpoints in the original mjlab environment, offline.

Example (server terminal):
  python3 tools/Play_K1_Local.py --group partial --clip 85_14_v11 --gpu 1

The stdlib-only launcher re-enters the existing training Python environment.
No training, dependency installation, W&B download, or checkpoint edits occur.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import textwrap
import zipfile

PROJECT = Path('/mnt/data/code_lyxy2/projects/supermimic_k1')
PYTHON = Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic/.venv/bin/python')
WORKSPACE = Path('/mnt/data/code_lyxy2/supermimic_ws')
GMR = Path('/mnt/data/GMR_Motion_Pipeline_full_lyxy')
RUNS = {
    'partial': 'backflip_train_20261222_191529_647391',
    'scratch': 'backflip_train_20261222_194620_470143',
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_checkpoint(torch, checkpoint):
    """Read and validate a matched Actor/WM pair before creating a simulator."""
    metadata = read_json(checkpoint / 'checkpoint.json')
    require(metadata['raw_steps_completed'] == int(checkpoint.name.removeprefix('raw_')),
            f'Checkpoint step metadata mismatch: {checkpoint}')
    states = {}
    for filename in ('actor.pt', 'world_model.pt'):
        path = checkpoint / filename
        require(path.is_file() and path.stat().st_size > 0, f'Missing/empty checkpoint: {path}')
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            require(bad is None, f'Archive CRC check failed: {path}; member={bad}')
        print('[ARCHIVE_OK]', path, 'bytes=', path.stat().st_size, flush=True)
        state = torch.load(path, map_location='cpu', weights_only=True)
        require(isinstance(state, dict) and bool(state), f'Unexpected checkpoint structure: {path}')
        if filename == 'world_model.pt':
            require(set(state) == {'dynamics', 'sim_context'}, f'Unexpected world-model bundle: {path}')

        def finite(value):
            if torch.is_tensor(value):
                return bool(torch.isfinite(value).all().item())
            if isinstance(value, dict):
                return all(finite(v) for v in value.values())
            if isinstance(value, (tuple, list)):
                return all(finite(v) for v in value)
            return True

        require(finite(state), f'Nonfinite tensor in checkpoint: {path}')
        states[filename] = state
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        print('[WEIGHTS_OK]', filename, 'sha256=', digest.hexdigest(), flush=True)
    return states


def audit_checkpoints(torch):
    inventories = []
    for folder in RUNS.values():
        root = PROJECT / 'runs' / folder / 'checkpoints'
        inventories.append({int(p.name[4:]): p for p in root.glob('raw_*')
                            if p.is_dir() and p.name[4:].isdigit() and int(p.name[4:]) > 0})
    common = sorted(set(inventories[0]) & set(inventories[1]), reverse=True)
    require(common, 'No shared positive checkpoint steps found')
    for step in common:
        valid = True
        for group, inventory in zip(RUNS, inventories):
            checkpoint = inventory[step]
            print('[CHECK]', group, 'RAW=', step, flush=True)
            try:
                states = load_checkpoint(torch, checkpoint)
                del states
            except Exception as exc:
                valid = False
                print('[CHECKPOINT_BAD]', group, step, type(exc).__name__, str(exc), flush=True)
            else:
                print('[CHECKPOINT_OK]', group, step, flush=True)
        if valid:
            print('[LATEST_COMMON_READABLE]', step, flush=True)
            print('Both Actor and world-model files passed archive, CPU loading, and finite checks.', flush=True)
            print('Use the same --checkpoint-raw value for both groups. Model-interface loading is checked during Play.', flush=True)
            return
    raise RuntimeError('No common readable Actor/world-model checkpoint pair found; all originals were preserved')


def diagnostic_step_source(source):
    """Adapt the installed viewer in memory; never edit the audited repository."""
    source = textwrap.dedent(source)
    changes = [
        ('        self._gt_history = None',
         '        if getattr(self, "_diagnostic_gt_reset", True):\n          self._gt_history = None\n          self._diagnostic_gt_reset = False'),
        ('        self.last_actions = torch.zeros(\n          (1, self.dynamics.num_actions), device=curr_gt_states.device\n        )',
         '        self.last_actions = self.env.unwrapped.action_manager.action.detach().clone()'),
        ('      _, _, dones, _ = self.env.step(actions)',
         '      _, _, dones, _ = self.env.step(actions)\n      self._diagnostic_last_done = bool(dones.any())'),
        ('      wm_actions = self.policy(wm_actor_obs)',
         '      wm_actions = actions.detach().clone() if self._diagnostic_wm_mode == "same-actions" else self.policy(wm_actor_obs)'),
        ('      self.step_in_rollout += 1',
         '      self._diagnostic_wm_age = self.step_in_rollout + 1\n      self.step_in_rollout += 1\n      if bool(dones.any()):\n        self._diagnostic_gt_reset = True'),
    ]
    for old, new in changes:
        require(source.count(old) == 1, 'Installed viewer differs from the reviewed diagnostic interface: ' + old)
        source = source.replace(old, new, 1)
    compile(source, '<K1 diagnostic viewer step>', 'exec')
    return source


def make_diagnostic_viewer(base_cls, wm_mode, output, wm_model, torch, np):
    original = base_cls.step_and_predict
    namespace = dict(original.__globals__)
    source = diagnostic_step_source(inspect.getsource(original))
    exec(compile(source, '<K1 diagnostic viewer step>', 'exec'), namespace)
    step = namespace['step_and_predict']
    reference_model = copy.deepcopy(wm_model)
    reference_model.geom_rgba[:, :3] = [0.2, 0.8, 0.3]
    reference_model.geom_rgba[:, 3] = 0.45
    stream = (output / 'tracking_and_prediction.csv').open('x', newline='', encoding='utf-8')
    fields = ('step', 'reference_frame', 'reference_time_s', 'done', 'wm_mode', 'wm_age_steps',
              'tracking_root_position_m', 'tracking_root_orientation_deg', 'tracking_joint_rmse_rad',
              'prediction_root_position_m', 'prediction_root_orientation_deg', 'prediction_joint_rmse_rad')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()

    def array(value):
        return value.detach().cpu().numpy().copy()

    def errors(pos, quat, joints, target_pos, target_quat, target_joints):
        quat = quat / max(float(np.linalg.norm(quat)), 1e-12)
        target_quat = target_quat / max(float(np.linalg.norm(target_quat)), 1e-12)
        return (float(np.linalg.norm(pos - target_pos)),
                float(np.rad2deg(2 * np.arccos(np.clip(abs(float(np.dot(quat, target_quat))), 0, 1)))),
                float(np.sqrt(np.mean((joints - target_joints) ** 2))))

    class DiagnosticViewer(base_cls):
        _diagnostic_wm_mode = wm_mode
        _diagnostic_gt_reset = True

        def _apply_selected_clip(self):
            command = self.env.unwrapped.command_manager.get_term('motion')
            require(len(command.motion.motion_ends) == 1, 'Diagnostic viewer expects one selected clip')
            command.reset_to_frame(torch.tensor([0], device=self.env.device), 0)
            env = self.env.unwrapped
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.sim.sense()
            env.observation_manager.compute(update_history=True)

        def reset_env_supermimic(self):
            super().reset_env_supermimic()
            self._diagnostic_gt_reset = True

        def setup(self):
            super().setup()
            self._apply_selected_clip()
            self.reset_wm_visualizer()

        def step_and_predict(self, *, force=False):
            if self._is_paused and not force:
                return False
            command = self.env.unwrapped.command_manager.get_term('motion')
            frame = int(command.time_steps[0].item())
            state = array(self.env.get_observations()['full_state'][0])
            track = errors(state[:3], state[3:7], state[7:29],
                           array(command.anchor_pos_w[0]), array(command.anchor_quat_w[0]),
                           array(command.joint_pos[0]))
            ok = step(self, force=force)
            if not ok:
                return False
            done = bool(self._diagnostic_last_done)
            prediction = ('', '', '')
            if not done and self.wm_vis_qpos is not None:
                actual = array(self.env.get_observations()['full_state'][0])
                qpos = self.wm_vis_qpos
                adr = self.free_joint_q_adr
                prediction = errors(qpos[adr[:3]], qpos[adr[3:7]], qpos[self.joint_q_adr],
                                    actual[:3], actual[3:7], actual[7:29])
            row = dict(zip(fields, (self._step_count, frame, frame * self.env.unwrapped.step_dt,
                                    done, wm_mode, self._diagnostic_wm_age, *track, *prediction)))
            writer.writerow(row)
            if done or self._step_count % 50 == 0:
                stream.flush()
                print('[NATIVE_DIAGNOSTIC]', json.dumps(row), flush=True)
            if done:
                # Auto-resets also restart at the exact reference state, with no random frame jump.
                self._apply_selected_clip()
                self.reset_wm_visualizer()
            return True

        def setup_wm_visualizer(self, *args, **kwargs):
            super().setup_wm_visualizer(*args, **kwargs)
            env = self.env.unwrapped
            original_callback = env.update_visualizers

            def with_reference(viz):
                original_callback(viz)
                command = env.command_manager.get_term('motion')
                qpos = np.zeros(env.sim.mj_model.nq)
                qpos[self.free_joint_q_adr[:3]] = array(command.anchor_pos_w[0])
                qpos[self.free_joint_q_adr[3:7]] = array(command.anchor_quat_w[0])
                qpos[self.joint_q_adr] = array(command.joint_pos[0])
                viz.add_ghost_entity(qpos, model=reference_model, label='reference')

            env.update_visualizers = with_reference

    return DiagnosticViewer, stream, hashlib.sha256(source.encode()).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=tuple(RUNS))
    parser.add_argument('--clip', choices=('90_19_v16', '85_14_v11'))
    parser.add_argument('--checkpoint-raw', type=int, default=50000)
    parser.add_argument('--audit-checkpoints', action='store_true',
                        help='Read-only CPU audit, newest to oldest; find the latest readable matched pair for both groups.')
    parser.add_argument('--gpu', type=int, choices=(0, 1, 2), default=1)
    parser.add_argument('--viewer', choices=('viser', 'native'), default='viser')
    parser.add_argument('--wm-horizon-steps', '--steps', dest='wm_horizon_steps', type=int, default=1,
                        help='WM prediction steps between real-state anchors; does not limit Play duration.')
    parser.add_argument('--wm-mode', choices=('same-actions', 'closed-loop'), default='same-actions',
                        help='same-actions replays actual controls into the WM; closed-loop uses an independent WM policy.')
    parser.add_argument('--observation-noise', action='store_true',
                        help='Enable actor observation corruption. Default: disabled for diagnosis.')
    return parser.parse_args()


def main():
    args = parse_args()
    require(args.wm_horizon_steps > 0, '--wm-horizon-steps must be positive')
    require(args.checkpoint_raw > 0, '--checkpoint-raw must be positive')
    require(args.audit_checkpoints or (args.group is not None and args.clip is not None),
            'Specify both --group and --clip, or use --audit-checkpoints')
    require(PROJECT.is_dir() and PYTHON.is_file(), 'Run this script on the server with the existing environment')
    # Keep both the launcher and all project imports in the existing training venv.
    # Comparing sys.prefix avoids the venv interpreter symlink resolving to the system Python.
    if Path(sys.prefix).resolve() != PYTHON.parent.parent.resolve():
        print('[PYTHON] Switching to the existing SuperMimic training environment.', flush=True)
        os.execv(str(PYTHON), [str(PYTHON), '-u', str(Path(__file__).resolve()), *sys.argv[1:]])

    if args.audit_checkpoints:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        import torch
        torch.set_num_threads(4)
        audit_checkpoints(torch)
        return

    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(args.gpu)
    os.environ['WANDB_MODE'] = 'offline'
    for variable, folder in {
        'XDG_CACHE_HOME': 'xdg', 'WARP_CACHE_PATH': 'warp',
        'TORCHINDUCTOR_CACHE_DIR': 'torchinductor', 'WANDB_CACHE_DIR': 'wandb',
        'WANDB_CONFIG_DIR': 'wandb_config', 'WANDB_DATA_DIR': 'wandb_data', 'TMPDIR': 'tmp',
    }.items():
        path = PROJECT / 'cache' / folder
        require(path.is_dir(), f'Existing cache missing: {path}')
        os.environ[variable] = str(path)

    helper_path = PROJECT / 'tools/Evaluate_K1_V11_Comparison.py'
    require(helper_path.is_file(), 'Keep the previously uploaded comparison launcher in tools/')
    helper = runpy.run_path(str(helper_path))
    records = helper['verify_runs'](PROJECT)
    experiment = records[args.group]
    contract = experiment['contract']
    baseline = Path(contract['baseline'])
    entry_name = ('k1_backflip_transfer_v11.py' if args.group == 'partial'
                  else 'k1_backflip_scratch_v11.py')
    entry = runpy.run_path(str(PROJECT / 'tools' / entry_name))
    require(entry['contract'](PROJECT, WORKSPACE, GMR, baseline,
                              contract['init_mode'], contract['seed']) == contract,
            'Installed training source/model/config differs from this checkpoint contract')
    hardware = entry['choose_gpu'](args.gpu, False)
    print('[GPU]', hardware, flush=True)
    checkpoint = (PROJECT / 'runs' / RUNS[args.group] / 'checkpoints'
                  / f'raw_{args.checkpoint_raw:09d}')
    import torch
    torch.set_num_threads(4)
    try:
        checkpoint_states = load_checkpoint(torch, checkpoint)
    except Exception as exc:
        raise RuntimeError(f'Checkpoint failed validation before simulator creation: {checkpoint}. '
                           'Run this launcher with --audit-checkpoints; no model files were changed.') from exc
    base, saved, references, train_cfg = entry['preflight'](PROJECT, WORKSPACE, GMR, baseline)
    reference = next(r for r in references if r['label'] == args.clip)

    # Use the audited K1 factory directly; no G1 task registry defaults or online run config.
    env_cfg = base['env_cfg'](PROJECT, play=True, motion_file=Path(reference['path']))
    env_cfg.scene.num_envs = 1
    env_cfg.seed = experiment['seed']
    env_cfg.observations['actor'].enable_corruption = args.observation_noise
    env_cfg.commands['motion'].sampling_mode = 'start'
    env_cfg.commands['motion'].motion_file = str(reference['path'])
    require(hasattr(env_cfg, 'episode_length_s'), 'Inspect this version of the native environment episode limit')
    duration = (reference['frames'] - 1) / reference['fps']
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), duration + 2.0)
    dt = env_cfg.sim.mujoco.timestep * env_cfg.decimation
    require(abs(dt - 0.02) < 1e-10, 'Expected the training 50 Hz control rate')
    rcfg = entry['runner_config'](experiment['seed'], experiment['raw_steps_budget'], False)
    actual, expected = json.loads(json.dumps(asdict(rcfg))), dict(experiment['runner_cfg'])
    actual.pop('run_name', None)
    expected.pop('run_name', None)
    require(actual == expected, 'Native Play network configuration differs from training')

    import random
    import numpy as np
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends
    from supermimic.runners.supermimic_runner import build_actor, build_world_model
    from supermimic.scripts.viewers import (
        SuperMimicNativeViewer, SuperMimicViserViewer, create_wm_vis_model,
    )

    configure_torch_backends()
    torch.set_num_threads(4)
    random.seed(experiment['seed'])
    np.random.seed(experiment['seed'])
    torch.manual_seed(experiment['seed'])
    torch.cuda.manual_seed_all(experiment['seed'])
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    output = PROJECT / 'diagnostics' / f'native_play_{args.group}_{args.clip}_{stamp}'
    output.mkdir(exist_ok=False)
    metadata = {
        'group': args.group, 'checkpoint': str(checkpoint), 'checkpoint_raw': args.checkpoint_raw,
        'reference': reference,
        'viewer': args.viewer, 'hardware': hardware, 'control_dt': dt,
        'wm_mode': args.wm_mode, 'wm_horizon_steps': args.wm_horizon_steps,
        'legend': {'grey': 'actual simulation', 'purple': 'world-model prediction', 'green': 'reference motion'},
        'gt_history': 'retained across WM anchors, reset only on actual environment resets',
        'episode_length_s': env_cfg.episode_length_s,
        'sampling_mode': 'start', 'observation_noise': args.observation_noise,
        'environment_mode': 'audited K1 env_cfg(play=True); upstream play-mode events retained',
        'weights': {f: entry['sha'](checkpoint / f) for f in ('actor.pt', 'world_model.pt')},
        'training_contract': contract,
        'limits': 'Interactive native Play; environment/viewer can reset after failure or motion end. This is not a no-reset completion-rate evaluation.',
    }
    (output / 'play_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('[PLAY_CONFIG]', output / 'play_config.json', flush=True)
    print('[REFERENCE]', args.clip, reference['frames'], 'frames;', duration, 'seconds', flush=True)
    print('[OBSERVATION_NOISE]', args.observation_noise, flush=True)
    print('[NOTE] Native mjlab physics; viewer resets are not proof of successful completion.', flush=True)
    env = None
    diagnostic_stream = None
    try:
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device='cuda:0'))
        wm = build_world_model(rcfg, env, 'cuda:0')
        wm.load_bundle(checkpoint_states['world_model.pt'])
        wm.dynamics.eval()
        actor = build_actor(rcfg, wm, 'cuda:0')
        actor.load_state_dict(checkpoint_states['actor.pt'], strict=True)
        del checkpoint_states
        actor.eval()
        actor.set_slot_mix({'motion': 1.0})
        require(all(torch.isfinite(p).all().item() for p in actor.parameters()), 'Nonfinite Actor checkpoint')
        vis_model = create_wm_vis_model(env.unwrapped.sim.mj_model)
        options = dict(
            env=env, actor=actor, dynamics=wm.dynamics, representation=wm.representation,
            wm_vis_model=vis_model, num_steps_rollout=args.wm_horizon_steps, sim_context=wm.sim_context,
            task_specs=actor.task_specs, initial_task='motion',
        )
        base_viewer = SuperMimicViserViewer if args.viewer == 'viser' else SuperMimicNativeViewer
        diagnostic_viewer, diagnostic_stream, step_hash = make_diagnostic_viewer(
            base_viewer, args.wm_mode, output, vis_model, torch, np)
        metadata['diagnostic_step_sha256'] = step_hash
        (output / 'play_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print('[LEGEND] Grey=actual; Purple=WM prediction; Green=reference.', flush=True)
        print('[WM_DIAGNOSTIC]', args.wm_mode, 'horizon_steps=', args.wm_horizon_steps, flush=True)
        print('[CSV]', output / 'tracking_and_prediction.csv', flush=True)
        print('[PLAY_READY]', args.group, args.clip, 'viewer=' + args.viewer, flush=True)
        if args.viewer == 'viser':
            options['motion_names'] = [args.clip]
        diagnostic_viewer(**options).run()
    except KeyboardInterrupt:
        print('[STOPPED] Native Play interrupted; trained checkpoints were preserved.', flush=True)
    finally:
        if diagnostic_stream is not None:
            diagnostic_stream.close()
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
