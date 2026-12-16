"""Play the saved LAFAN1-40 policy in one real physics environment on GPU 2.

Requires evaluate_lafan40_local.py alongside this file for the existing
revision/data checks, data-disk cache paths and frozen checkpoint copy.
Uses the installed mjlab Viser viewer; no W&B API, training, or package install.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import socket
import traceback

from evaluate_lafan40_local import (
    ROOT, TASK, RUN_NAME, configure_cache, ensure_training_stopped,
    freeze_checkpoint, preflight, write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--port', type=int, default=18082)
    parser.add_argument('--clip', default='walk1_subject1')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('Use a port between 1024 and 65535')
    run, manifest, manifest_hash = preflight(args.run)
    ensure_training_stopped()
    if args.clip not in {clip['name'] for clip in manifest['clips']}:
        parser.error('Initial clip is not in the 40-clip manifest')
    # Detect a busy port before allocating a CUDA environment. Never kill it.
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', args.port))
    configure_cache()  # Play uses physical GPU 0.
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = '2'
    output = ROOT / 'logs/lafan40_visualizations' / f'{run.name}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = freeze_checkpoint(run, output)

    # Freeze World Model from the SAME local training run as Actor.
    import shutil
    world_model_source = run / 'world_model.pt'
    if not world_model_source.is_file() or world_model_source.stat().st_size == 0:
        raise RuntimeError(f'Missing World Model checkpoint: {world_model_source}')
    world_model_snapshot = output / 'world_model.pt'
    before = world_model_source.stat()
    shutil.copyfile(world_model_source, world_model_snapshot)
    after = world_model_source.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_ino, after.st_size, after.st_mtime_ns
    ):
        raise RuntimeError('World Model changed during checkpoint copy')
    if world_model_snapshot.stat().st_size != before.st_size:
        raise RuntimeError('World Model checkpoint copy is incomplete')

    write_json(output / 'session.json', {
        'checkpoint': checkpoint, 'dataset_manifest_sha256': manifest_hash,
        'physical_gpu': 2, 'num_envs': 1, 'port': args.port,
        'initial_clip': args.clip, 'mode': 'visual policy playback, not a full-40 scoring report',
        'protocol': 'No noise/DR, friction 1, exact reference first frame. Pause on native failure or clip end.',
    })
    print(f'[CHECKPOINT] {checkpoint["source"]}; saved {checkpoint["source_mtime_local"]}', flush=True)
    print(f'[SESSION] {output}', flush=True)
    env = server = None
    try:
        import numpy as np
        import torch
        import viser
        import mujoco_warp as mjw
        import mjlab.tasks  # noqa: F401
        import supermimic.tasks  # noqa: F401
        from mjlab.tasks.registry import load_env_cfg
        from mjlab.utils.torch import configure_torch_backends
        from mjlab.viewer import ViserPlayViewer
        from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
        from supermimic.scripts.train_utils import create_env
        from supermimic.tasks.task_spec import build_actor_obs_td

        if not torch.cuda.is_available():
            raise RuntimeError('Physical GPU 2 is unavailable')
        configure_torch_backends()
        torch.manual_seed(0)
        np.random.seed(0)
        cfg = SuperMimicRunnerCfg()
        cfg.actor_obs, cfg.history_length, cfg.sampling_mode = 'proprio', 10, 'return'
        cfg.run_name = RUN_NAME
        env_cfg = load_env_cfg(TASK, play=True)
        env_cfg.seed = 0
        env_cfg.auto_reset = False
        motion_cfg = env_cfg.commands['motion']
        motion_cfg.motion_file = str(ROOT / 'data/lafan1_g1_full40/npz/*.npz')
        motion_cfg.sampling_mode = 'start'
        motion_cfg.pose_range, motion_cfg.velocity_range = {}, {}
        motion_cfg.joint_position_range = (0.0, 0.0)
        motion_cfg.resampling_time_range = (1e9, 1e9)
        env_cfg.observations['actor'].enable_corruption = False
        # Preserve the three training-time SimContext events.
        env_cfg.events['foot_friction'].params['ranges'] = (1.0, 1.0)
        env_cfg.events['base_com'].params['ranges'] = {
            0: (0.0, 0.0),
            1: (0.0, 0.0),
            2: (0.0, 0.0),
        }
        env_cfg.events['encoder_bias'].params['bias_range'] = (0.0, 0.0)

        print(
            '[SIM CONTEXT] foot_friction(1) + '
            'base_com(3) + encoder_bias(29) = 33',
            flush=True,
        )
        env = create_env(env_cfg, 1, 'cuda:0')
        options = env.unwrapped.sim.wp_model.opt
        if hasattr(mjw, 'OverflowType') and hasattr(options, 'warn_overflow'):
            for name in ('ITERATIONS', 'LS_ITERATIONS'):
                flag = getattr(mjw.OverflowType, name, None)
                if flag is not None:
                    options.warn_overflow &= ~flag
            env.unwrapped.sim.create_graph()
        wm = build_world_model(cfg, env, 'cuda:0')

        # Explicitly load the locally trained World Model.
        wm_bundle = torch.load(
            output / 'world_model.pt',
            map_location='cuda:0',
            weights_only=True,
        )
        if not isinstance(wm_bundle, dict) or not {
            'dynamics', 'sim_context'
        }.issubset(wm_bundle):
            raise RuntimeError('Invalid local World Model bundle')
        wm.load_bundle(wm_bundle)
        del wm_bundle
        print('[WORLD MODEL] Local training checkpoint loaded.', flush=True)

        actor = build_actor(cfg, wm, 'cuda:0')
        weights = torch.load(output / 'actor.pt', map_location='cpu', weights_only=True)
        if not weights or any(not torch.isfinite(value).all().item() for value in weights.values()):
            raise RuntimeError('Actor weights are empty or non-finite')
        actor.load_state_dict(weights, strict=True)
        actor.eval()
        actor.set_slot_mix({'motion': 1.0})
        command = env.unwrapped.command_manager.get_term('motion')
        names = list(command.motion.motion_names)
        if len(names) != 40 or set(names) != {clip['name'] for clip in manifest['clips']}:
            raise RuntimeError('Loaded motion list differs from the 40-clip manifest')
        task = next(spec for spec in actor.task_specs if spec.name == 'motion')

        class Policy:
            def __init__(self):
                self.history = None

            def reset(self, dones=None):
                if dones is None or dones.any().item():
                    self.history = None

            def __call__(self, obs):
                with torch.inference_mode():
                    sensor = obs['actor']
                    if self.history is None:
                        self.history = sensor.unsqueeze(1).repeat(1, cfg.history_length, 1)
                    else:
                        self.history = torch.cat([self.history[:, 1:], sensor.unsqueeze(1)], dim=1)
                    aux = wm.representation.extract_aux_state(obs['full_state'])
                    goal = task.extract_training_goal(command.motion, command.time_steps.clone(), aux)
                    actions = actor(build_actor_obs_td({'motion': goal}, self.history))
                    if not torch.isfinite(actions).all().item():
                        raise RuntimeError('Policy produced non-finite actions')
                    return actions

        class LocalViewer(ViserPlayViewer):
            def __init__(self, *positional, **kwargs):
                super().__init__(*positional, **kwargs)
                self.selected = names.index(args.clip)
                self.clip_finished = False
                self.pause()

            def setup(self):
                super().setup()
                self._scene.camera_tracking_enabled = True
                dropdown = self._server.gui.add_dropdown('Motion Clip', options=names, initial_value=args.clip, order=0)

                @dropdown.on_update
                def select(event):
                    self.selected = names.index(event.target.value)
                    self.request_reset()

                self._server.gui.add_markdown('Solid robot: saved policy in physics. Translucent ghost: reference motion. Select a clip, then press Play. Reset Environment replays its first frame.')
                self.reset_environment()

            def reset_environment(self):
                super().reset_environment()
                with self._sim_lock:
                    start = 0 if self.selected == 0 else int(command.motion.motion_ends[self.selected - 1])
                    command.reset_to_frame(torch.tensor([0], device='cuda:0'), start)
                    env.unwrapped.scene.write_data_to_sim()
                    env.unwrapped.sim.forward()
                    command.update_relative_body_poses()
                    env.unwrapped.sim.sense()
                    env.unwrapped.observation_manager.compute(update_history=True)
                    self.policy.reset()
                    self.clip_finished = False
                self.pause()
                print(f'[CLIP] Ready: {names[self.selected]}; click Play in the browser.', flush=True)

            def _execute_step(self):
                if self.clip_finished:
                    self.pause()
                    return False
                advanced = super()._execute_step()
                if advanced and env.unwrapped.reset_buf[0].item():
                    self.clip_finished = True
                    manager = env.unwrapped.termination_manager
                    failed = manager.terminated[0].item()
                    reasons = [name for name in manager.active_terms if manager.get_term(name)[0].item()]
                    print(f'[CLIP-END] {names[self.selected]}: {"FAILED" if failed else "COMPLETED"}; steps={self._step_count}; reasons={reasons}. Reset or choose another clip.', flush=True)
                    self.pause()
                return advanced

        server = viser.ViserServer(host='127.0.0.1', port=args.port, label='SuperMimic local policy - GPU 2')
        if server.get_port() != args.port:
            raise RuntimeError(f'Requested port {args.port} became busy; actual port is {server.get_port()}')
        print(f'[VIEWER] Forward remote port {args.port} in VS Code, then open http://127.0.0.1:{args.port}', flush=True)
        LocalViewer(env, Policy(), viser_server=server, frame_rate=30.0).run()
    except BaseException as error:
        write_json(output / 'playback_error.json', {'error': repr(error), 'traceback': traceback.format_exc()})
        raise
    finally:
        if server is not None:
            server.stop()
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
