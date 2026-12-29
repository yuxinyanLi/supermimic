#!/usr/bin/env python3
"""Pinned G1 -> K1 partial-hidden-weight warm start, with fresh K1 interfaces.

check: CPU entity compilation, source/data identity, actual target-network loading
and finite forwards. smoke: short real collection AND learner updates. train:
official learners/Ratio/ReturnSampler, with local checkpoints and offline W&B.

This is not unchanged same-body E2: the body-dependent boundary blocks,
normalizers and unused velocity branch are rebuilt. No semantic joint-weight
mapping or proof of transfer benefit is claimed. All parameters remain trainable.
Checkpoints contain weights, not a resumable optimizer/replay/sampler state.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import runpy
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
PROJECT = Path('/mnt/data/code_lyxy2/projects/supermimic_k1')
WORKSPACE = Path('/mnt/data/code_lyxy2/supermimic_ws')
GMR = Path('/mnt/data/GMR_Motion_Pipeline_full_lyxy')
BASELINE = WORKSPACE / 'supermimic/logs/lafan40_retrains/20261211_092634_562598'
ADAPTER_SHA = '7d497eb96899ecf744649a3da6a86cb5fdff221edcd5ba0ea832db5eb8720fb5'
WEIGHTS = {
    'actor.pt': '66916e36eb90603a1f1683c049ac0b406411d300f00a16834c6ec7fd6ebf900a',
    'world_model.pt': 'd2823919a6fb144fca341e5ce69414bb5fddecb12e8d3ef7d92f9fd20be486cf',
}
REFERENCES = (('90_19_v16', 'projects/01_run_up_backflip/outputs/booster_k1/cmu_90_19/run_20261218_k1_preserve_merge_v16/reference/cmu90_19_K1_50fps.npz', '5e265b710315c7a2e3b5bb6c307e2dcf062569795b83e09cae2ebc3d35e20d3b', 433), ('85_14_v11', 'projects/06_multiple_backflips/outputs/booster_k1/cmu_85_14/run_20261221_k1_85_foot_anchor_v11/reference/cmu85_14_K1_50fps.npz', '558cd2f0870d9014fb0d2999d2518bac3ff99ccccbfabbc50264c89381d1d02a', 1237))
POLICY = 'partial_hidden_v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, obj):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str) + '\n')
    os.replace(temp, path)


def state_hash(state):
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        h.update(key.encode())
        h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def tree_state_hash(value):
    """Deterministic hash for a flat state_dict or the nested world-model bundle."""
    if isinstance(value, dict):
        h = hashlib.sha256()
        for key in sorted(value):
            h.update(str(key).encode())
            h.update(bytes.fromhex(tree_state_hash(value[key])))
        return h.hexdigest()
    if hasattr(value, 'detach'):
        h = hashlib.sha256()
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().contiguous().cpu().numpy().tobytes())
        return h.hexdigest()
    h = hashlib.sha256()
    h.update(repr(value).encode())
    return h.hexdigest()


def selected_keys(component, target_shapes, source_shapes):
    """Explicit allowlist, never a catch-all shape match or strict=False load."""
    patterns = {
        'actor': r'(?:encoders\.motion\.(?:3|4|6|7|9|10|12)|decoder\.(?:3|4|6|7|9|10))\.(?:weight|bias)',
        'dynamics': r'mlp\.(?:3|4|6|7)\.(?:weight|bias)',
    }
    require(component in patterns, f'Unknown component: {component}')
    keys = sorted(k for k in target_shapes if re.fullmatch(patterns[component], k))
    require(bool(keys), f'No allowlisted {component} parameters found')
    for key in keys:
        require(key in source_shapes, f'Missing source tensor: {component}.{key}')
        require(tuple(source_shapes[key]) == tuple(target_shapes[key]),
                f'Incompatible allowlisted tensor: {component}.{key}')
    return keys


def transfer(component, module, source, mode):
    import torch
    before = {k: v.detach().clone() for k, v in module.state_dict().items()}
    shapes = {k: tuple(v.shape) for k, v in before.items()}
    source_shapes = {k: tuple(v.shape) for k, v in source.items()}
    keys = selected_keys(component, shapes, source_shapes) if mode == 'partial' else []
    merged = dict(before)
    for key in keys:
        require(torch.isfinite(source[key]).all().item(), f'Nonfinite source: {key}')
        merged[key] = source[key].to(device=before[key].device, dtype=before[key].dtype)
    module.load_state_dict(merged, strict=True)
    after = module.state_dict()
    for key in after:
        expected = merged[key] if key in keys else before[key]
        require(torch.equal(after[key], expected), f'Transfer verification failed: {key}')
    named = dict(module.named_parameters())
    copied = sum(named[k].numel() for k in keys)
    total = sum(p.numel() for p in named.values())
    return {
        'component': component, 'policy': POLICY if mode == 'partial' else 'scratch',
        'copied_keys': keys,
        'retained_target_keys': sorted(set(after) - set(keys)),
        'copied_parameter_count': copied, 'total_parameter_count': total,
        'copied_parameter_fraction': copied / total,
        'retained_tensors_verified_unchanged': True,
        'initial_state_sha256': state_hash(before),
        'loaded_state_sha256': state_hash(after),
    }


def preflight(project, workspace, gmr, baseline):
    import numpy as np
    adapter = project / 'tools/k1_port.py'
    require(adapter.is_file() and sha(adapter) == ADAPTER_SHA,
            'Installed k1_port.py differs from the reviewed SHA; do not overwrite it. Review the current version first.')
    base = runpy.run_path(str(adapter))
    base['activate_sources'](workspace)
    saved = base['settings'](project)  # verifies the model/config/mesh snapshot
    joints = saved['joint_names']
    rows = []
    for label, relative, expected, frames in REFERENCES:
        path = gmr / relative
        require(path.is_file() and sha(path) == expected, f'Reference missing/wrong version: {path}')
        with np.load(path, allow_pickle=False) as z:
            require(z['joint_names'].tolist() == joints, f'Joint order mismatch: {path}')
            require(float(z['fps'].reshape(-1)[0]) == 50.0, f'FPS mismatch: {path}')
            widths = {'joint_pos': 22, 'joint_vel': 22, 'root_pos_w': 3, 'root_quat_w': 4,
                      'root_lin_vel_w': 3, 'root_ang_vel_w': 3}
            for key, width in widths.items():
                require(z[key].shape == (frames, width) and np.isfinite(z[key]).all(),
                        f'Invalid reference field: {path}:{key}')
            require(np.max(np.abs(np.linalg.norm(z['root_quat_w'], axis=-1) - 1)) < 1e-3,
                    f'Non-unit wxyz quaternion: {path}')
        rows.append({'label': label, 'path': str(path), 'sha256': expected, 'frames': frames, 'fps': 50})
    for filename, expected in WEIGHTS.items():
        require((baseline / filename).is_file() and sha(baseline / filename) == expected,
                f'Wrong/missing LAFAN40 baseline: {filename}')
    cfg = base['env_cfg'](project, motion_file=Path(rows[0]['path']))
    cfg.commands['motion'].motion_file = [row['path'] for row in rows]
    cfg.commands['motion'].sampling_mode = 'external'
    require(abs(cfg.sim.mujoco.timestep * cfg.decimation - .02) < 1e-10, 'Expected 50 Hz control')
    return base, saved, rows, cfg


def runner_config(seed, raw_steps, smoke):
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
    cfg = SuperMimicRunnerCfg()
    cfg.actor_obs, cfg.history_length, cfg.sampling_mode = 'proprio', 10, 'return'
    cfg.wandb_project = 'supermimic_lyxy'
    cfg.run_name = f'k1_backflip_partial_seed{seed}'
    cfg.max_iterations, cfg.log_interval, cfg.save_interval = raw_steps, 10, 4000
    if smoke:
        cfg.buffer_size = 64
        cfg.wm.num_batches, cfg.wm.batch_size = 1, 32
        cfg.policy.num_batches, cfg.policy.batch_size = 1, 32
    return cfg


def sources(baseline):
    import torch
    actor = torch.load(baseline / 'actor.pt', map_location='cpu', weights_only=True)
    bundle = torch.load(baseline / 'world_model.pt', map_location='cpu', weights_only=True)
    require(set(bundle) == {'dynamics', 'sim_context'}, 'Unexpected world-model bundle structure')
    return actor, bundle['dynamics']


def cpu_check(base, project, cfg, baseline, mode, seed):
    import numpy as np
    import torch
    from supermimic.models import Dynamics
    from supermimic.representations import create_representation, NUM_GOAL_FRAMES
    from supermimic.runners.supermimic_runner import WorldModel, build_actor
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    entity = cfg.scene.entities['robot'].build()
    model = entity.compile()
    saved = base['settings'](project)
    require((model.nq, model.nv, model.nu) == (29, 28, 22), 'Wrong compiled K1 entity dimensions')
    require(list(entity.joint_names) == saved['joint_names'], 'Compiled joint order mismatch')
    require([model.joint(int(j)).name for j in model.actuator_trnid[:, 0]] == saved['joint_names'],
            'Actuator order mismatch')
    for body in cfg.commands['motion'].body_names:
        require(body in entity.body_names, f'Missing tracked body: {body}')
    for name in ('imu_ang_vel', 'imu_lin_vel'):
        require(model.sensor(name).dim == 3, f'Invalid sensor: {name}')
    kp = np.array([saved['kp'][n] for n in saved['joint_names']])
    kd = np.array([saved['kd'][n] for n in saved['joint_names']])
    require(np.allclose(model.actuator_gainprm[:, 0], kp), 'Compiled Kp mismatch')
    require(np.allclose(-model.actuator_biasprm[:, 2], kd), 'Compiled Kd mismatch')
    home = torch.tensor([saved['home_joint_pos'][n] for n in saved['joint_names']], dtype=torch.float32)
    scale = torch.tensor([cfg.actions['joint_pos'].scale[re.escape(n)] for n in saved['joint_names']],
                         dtype=torch.float32).unsqueeze(0)
    rep = create_representation('gencoord', 57, 22, .02, cfg.decimation, home, 'proprio')
    rcfg = runner_config(seed, 16, False)
    dynamics = Dynamics(rep, 22, 26, scale, home.unsqueeze(0), rcfg.dynamics_hidden_dims)
    raw_goal_dim = NUM_GOAL_FRAMES * (2 * 22 + 9)
    actor = build_actor(rcfg, WorldModel(rep, dynamics, None, raw_goal_dim, 22), 'cpu')
    a, d = sources(baseline)
    reports = [transfer('actor', actor, a, mode), transfer('dynamics', dynamics, d, mode)]
    actor.eval(); dynamics.eval()
    from tensordict import TensorDict
    with torch.no_grad():
        td = TensorDict({'history': torch.zeros(2, 10, 72), 'goal_motion': torch.zeros(2, 500),
                         'goal_velocity': torch.zeros(2, 3)}, batch_size=[2])
        action = actor(td)
        require(action.shape == (2, 22) and torch.isfinite(action).all().item(), 'CPU Actor forward failed')
        state = torch.zeros(2, 57)
        state[:, 2], state[:, 3] = .6, 1.
        state[:, 7:29] = home
        aux = rep.extract_aux_state(state)
        next_aux, next_rep = dynamics(rep.represent(state), action, aux, torch.zeros(2, 26))
        require(torch.isfinite(next_aux).all().item() and torch.isfinite(next_rep).all().item(),
                'CPU dynamics forward failed')
    require(not torch.cuda.is_initialized(), 'CPU check unexpectedly initialized CUDA')
    return {'compiled_entity': {'nq': model.nq, 'nv': model.nv, 'nu': model.nu},
            'actor_obs_dim': 72, 'raw_goal_dim': raw_goal_dim, 'actor_goal_dim': 500,
            'state_dim': 57, 'sim_context_dim_expected': 26,
            'transfer': reports, 'cpu_forwards_finite': True,
            'gpu_environment_tested': False, 'training_started': False}


def choose_gpu(index, train):
    require(index in (0, 1, 2), 'Only physical GPUs 0/1/2 are allowed. GPU 3 is prohibited.')
    def rows(*args):
        return list(csv.reader(subprocess.check_output(['nvidia-smi', *args], text=True).splitlines()))
    row = rows(f'--id={index}', '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits')[0]
    uuid, free = row[0].strip(), float(row[1])
    busy = [r[0].strip() for r in rows('--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader')
            if len(r) == 2 and r[1].strip() == uuid]
    require(not busy, f'GPU {index} occupied by compute PIDs {busy}; no process was changed')
    require(free >= (32768 if train else 8192), f'GPU {index} insufficient free memory: {free} MiB')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    return {'physical_index': index, 'uuid': uuid, 'free_MiB': free}


def source_tree_hash(root):
    h = hashlib.sha256()
    for path in sorted((root / 'src').rglob('*.py')):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def contract(project, workspace, gmr, baseline, mode, seed,
             init_checkpoint=None, rescue_sigma=None, rescue_alpha=None):
    return {'entrypoint_sha256': sha(__file__), 'adapter_sha256': ADAPTER_SHA,
             'project': str(project), 'workspace': str(workspace), 'gmr': str(gmr),
             'baseline': str(baseline), 'init_mode': mode, 'transfer_policy': POLICY,
             'init_checkpoint': None if init_checkpoint is None else str(init_checkpoint),
             'rescue_sigma': rescue_sigma, 'rescue_alpha': rescue_alpha,
             'seed': seed, 'k1_config_sha256': sha(project / 'k1_sim_config.json'),
            'k1_snapshot_manifest_sha256': sha(project / 'source_manifest.json'),
            'source_tree_sha256': {name: source_tree_hash(workspace / name)
                                  for name in ('supermimic', 'mjlab_research')},
            'source_weights': WEIGHTS, 'references': [list(row) for row in REFERENCES]}


def checkpoint(torch, runner, output, counts, reason):
    folder = output / 'checkpoints' / f'raw_{counts["raw_steps_completed"]:09d}'
    folder.mkdir(parents=True, exist_ok=True)
    values = {'actor.pt': runner.policy_learner.actor.state_dict(),
              'world_model.pt': runner._wm.bundle(), 'critic.pt': runner.policy_learner.critic.state_dict()}
    for filename, value in values.items():
        target = folder / filename
        temp = target.with_name(filename + '.tmp')
        torch.save(value, temp)
        os.replace(temp, target)
    write_json(folder / 'checkpoint.json', {**counts, 'reason': reason,
               'weights_only': True, 'exact_training_resume_supported': False})
    write_json(output / 'latest_checkpoint.json', {**counts, 'reason': reason, 'directory': str(folder)})
    print('[SAVE]', counts['raw_steps_completed'], folder, flush=True)
    return folder


def gpu_run(args, base, rows, env_cfg, output, run_contract, hardware):
    import numpy as np
    import torch
    import wandb
    from supermimic.runners.supermimic_runner import SuperMimicRunner, Ratio
    from supermimic.scripts.train_utils import create_env
    from supermimic.envs.world_model_env import sample_start
    import supermimic.representations as repmod
    from mjlab.utils.lab_api.math import matrix_from_quat
    from supermimic.utils.helpers import rotation_error_magnitude
    official_tracking_reward = repmod.tracking_reward
    rescue_sigma, rescue_alpha = float(args.rescue_sigma), float(args.rescue_alpha)

    def rescue_tracking_reward(aux_state, pred_pos, pred_rot_mat, pred_lin_vel,
                               pred_ang_vel, joint_state, action, last_action,
                               target_pos, target_quat, target_lin_vel,
                               target_ang_vel, soft_joint_pos_limits, dt):
        official = official_tracking_reward(
            aux_state, pred_pos, pred_rot_mat, pred_lin_vel, pred_ang_vel,
            joint_state, action, last_action, target_pos, target_quat,
            target_lin_vel, target_ang_vel, soft_joint_pos_limits, dt)
        root_sq = rotation_error_magnitude(
            pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])) ** 2
        rescue = dt * (0.5 * rescue_alpha) * torch.exp(-root_sq / rescue_sigma**2)
        return official + rescue

    # The actor/critic learn rewards from WorldModelEnv; patch only this process's
    # reward call.  The replay/return-collector rewards remain the original ones.
    repmod.tracking_reward = rescue_tracking_reward
    smoke = args.command == 'smoke'
    budget = args.smoke_steps if smoke else args.raw_steps
    rcfg = runner_config(args.seed, budget, smoke)
    rcfg.run_name = f'k1_backflip_{args.init_mode}_{output.name}'
    env_cfg.seed = args.seed
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ['WANDB_MODE'] = 'offline'
    os.environ['WANDB_DIR'] = str(output)
    os.environ['WANDB_ENTITY'] = 'atom01'
    write_json(output / 'experiment.json', {'contract': run_contract, 'hardware': hardware,
        'references': rows, 'baseline_path': str(args.baseline),
        'runner_cfg': asdict(rcfg), 'seed': args.seed, 'num_envs': args.num_envs,
        'raw_steps_budget': budget, 'algorithm': 'Pinned official learners, Ratio and ReturnSampler',
        'initial_checkpoint': str(args.init_checkpoint), 'optimizer_replay_sampler': 'fresh_restart',
        'rescue': {'sigma': rescue_sigma, 'alpha': rescue_alpha,
                   'extra_root_peak_weight': 0.5 * rescue_alpha,
                   'formula': 'extra_wm_reward = dt * 0.5 * alpha * exp(-root_ori_err_sq / sigma^2)'},
        'loop_io': 'Local retained weight checkpoints and offline W&B, no API artifact pruning',
        'limitation': 'Partial hidden-layer warm start; not whole-network same-body E2. Benefit unverified.'})
    env = run = None
    stopped = False
    counts = {'raw_steps_completed': 0, 'policy_update_calls': 0, 'world_model_update_calls': 0,
              'raw_steps_budget': budget, 'log_blocks_written': 0}
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
        print('[STOP] Finish current cycle and save:', signum, flush=True)
    old_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        run = wandb.init(project=rcfg.wandb_project, name=rcfg.run_name, mode='offline', dir=str(output),
            settings=wandb.Settings(disable_git=True, console='off', save_code=False),
            config={'init_mode': args.init_mode, 'partial_transfer_policy': POLICY,
                    'num_envs': args.num_envs, 'raw_steps_budget': budget, 'seed': args.seed})
        env = create_env(env_cfg, args.num_envs, 'cuda:0')
        runner = SuperMimicRunner(env, rcfg, base['TASK'], registry_name=None, device='cuda:0')
        # ReturnSampler was already constructed with the original scalarisation.
        # It keeps its stored numeric max; only the learner's value ceiling changes.
        old_max = float(runner.wm_env.max_step_reward)
        extra_peak = float(runner.wm_env.representation.dt) * (0.5 * rescue_alpha)
        new_max = old_max + extra_peak
        runner.wm_env.max_step_reward = new_max
        if hasattr(runner.policy_learner, '_v_max'):
            runner.policy_learner._v_max = new_max / (1 - runner.policy_learner.cfg.gamma)
        print('[RESCUE]', {'sigma': rescue_sigma, 'alpha': rescue_alpha,
                           'old_max_step_reward': old_max, 'extra_peak': extra_peak,
                           'new_max_step_reward': new_max,
                           'critic_v_max': getattr(runner.policy_learner, '_v_max', None)}, flush=True)
        expected = [Path(row['path']).stem for row in rows]
        require(list(runner.motion.motion_names) == expected, 'Actual motion inventory/order mismatch')
        require(runner._num_actions == 22 and runner._num_goals == 530, 'Runtime K1 dimensions differ')
        require(runner._sim_context.output_dim == 26, 'Runtime sim-context differs from reviewed layout')
        require(runner._sampler is not None, 'Official ReturnSampler not active')
        require(runner.replay_buffer.num_transitions == 0, 'Replay is not fresh')
        critic_hash = state_hash(runner.policy_learner.critic.state_dict())
        context_hash = state_hash(runner._sim_context.state_dict())
        # Weight-only continuation from a completed K1 checkpoint.  Optimizers,
        # replay and sampler are fresh, and that limitation is recorded below.
        cp = Path(args.init_checkpoint)
        actor_state = torch.load(cp / 'actor.pt', map_location='cpu', weights_only=True)
        wm_bundle = torch.load(cp / 'world_model.pt', map_location='cpu', weights_only=True)
        critic_state = torch.load(cp / 'critic.pt', map_location='cpu', weights_only=True)
        runner.policy_learner.actor.load_state_dict(actor_state, strict=True)
        runner._wm.load_bundle(wm_bundle)
        runner.policy_learner.critic.load_state_dict(critic_state, strict=True)
        loaded = {
            'actor_sha256': tree_state_hash(runner.policy_learner.actor.state_dict()),
            'world_model_sha256': tree_state_hash(runner._wm.bundle()),
            'critic_sha256': tree_state_hash(runner.policy_learner.critic.state_dict()),
        }
        expected = {
            'actor_sha256': tree_state_hash(actor_state),
            'world_model_sha256': tree_state_hash(wm_bundle),
            'critic_sha256': tree_state_hash(critic_state),
        }
        require(loaded == expected, 'Full checkpoint state mismatch after loading')
        require(loaded['critic_sha256'] != critic_hash, 'Critic did not load')
        sim_context_unchanged = state_hash(runner._sim_context.state_dict()) == context_hash
        del actor_state, wm_bundle, critic_state
        transfers = [{'component': 'full_k1_checkpoint', 'path': str(cp), **loaded}]
        optimizers = (runner.world_model_learner.optimizers + runner.policy_learner.actor_optimizers
                      + runner.policy_learner.critic_optimizers)
        require(all(not opt.state for opt in optimizers), 'Optimizer state is not fresh')
        write_json(output / 'initialization.json', {'init_mode': 'k1_full_checkpoint_weight_only',
            'init_checkpoint': str(cp), 'loaded_hashes': loaded,
            'rescue_sigma': args.rescue_sigma, 'rescue_alpha': args.rescue_alpha,
            'sim_context_values_equal_fresh_init': sim_context_unchanged,
            'transfer': transfers, 'optimizers_replay_sampler': 'fresh'})
        for row in transfers:
            print('[TRANSFER]', row['component'], row['path'],
                  f'actor={row["actor_sha256"][:12]} wm={row["world_model_sha256"][:12]} critic={row["critic_sha256"][:12]}', flush=True)
        print('[INIT] Full K1 checkpoint loaded; fresh optimizers/replay/sampler', flush=True)
        env.reset(); runner._seed_sim_history()
        obs = env.get_observations()
        require(tuple(obs['actor'].shape) == (args.num_envs, 72), 'Runtime actor observation mismatch')
        rate = args.num_envs / rcfg.wm.num_batches / rcfg.wm.batch_size / rcfg.wm.horizon * rcfg.replay_ratio
        schedule = Ratio(rate)
        print('[BUDGET]', budget, 'raw steps; update rate=', rate, flush=True)
        checkpoint(torch, runner, output, counts, 'initialization')
        last_saved = 0
        loss = {}; collected = 0; wm_time = policy_time = 0.; tick = time.monotonic()
        for step in range(budget):
            if stopped:
                break
            collected += runner.step()
            counts['raw_steps_completed'] = step + 1
            for _ in range(schedule(step)):
                if runner.replay_buffer.num_transitions < rcfg.wm.horizon:
                    continue
                data = (runner.replay_buffer.sample(rcfg.wm.horizon, rcfg.wm.batch_size)
                        for _ in range(rcfg.wm.num_batches))
                starts = (sample_start(runner.replay_buffer, rcfg.history_length, rcfg.policy.batch_size)
                          for _ in range(rcfg.policy.num_batches))
                now = time.monotonic()
                loss.update(runner.world_model_learner.update(data))
                wm_time += time.monotonic() - now
                counts['world_model_update_calls'] += 1
                now = time.monotonic()
                loss.update(runner.policy_learner.update(starts))
                policy_time += time.monotonic() - now
                counts['policy_update_calls'] += 1
                for key, value in loss.items():
                    finite = bool(torch.isfinite(value).all()) if torch.is_tensor(value) else math.isfinite(float(value))
                    require(finite, f'Nonfinite learner metric: {key}')
            if step % rcfg.log_interval == 0 or step + 1 == budget:
                now = time.monotonic()
                runner.logger.log(it=counts['log_blocks_written'], total_it=math.ceil(budget / rcfg.log_interval),
                    collect_time=max(0., now - tick - wm_time - policy_time),
                    wm_learn_time=wm_time, policy_learn_time=policy_time,
                    loss_dict=loss, num_collected_steps=collected)
                counts['log_blocks_written'] += 1
                write_json(output / 'progress.json', counts)
                print('[PROGRESS]', json.dumps(counts), flush=True)
                tick = now; collected = 0; wm_time = policy_time = 0.
            if (step + 1) % rcfg.save_interval == 0:
                checkpoint(torch, runner, output, counts, 'periodic')
                last_saved = step + 1
        torch.cuda.synchronize()
        complete = counts['raw_steps_completed'] == budget and not stopped
        require(not smoke or (complete and counts['policy_update_calls'] > 0
                              and counts['world_model_update_calls'] > 0),
                'Smoke did not complete real learner updates')
        if counts['raw_steps_completed'] != last_saved:
            final_dir = checkpoint(torch, runner, output, counts, 'budget_complete' if complete else 'stopped')
        else:
            final_dir = output / 'checkpoints' / f'raw_{counts["raw_steps_completed"]:09d}'
        # Stable aliases point to the retained last checkpoint without duplicating arrays.
        for filename in ('actor.pt', 'world_model.pt', 'critic.pt'):
            (output / filename).symlink_to((final_dir / filename).relative_to(output))
        for module in (runner.policy_learner.actor, runner._dynamics, runner.policy_learner.critic):
            require(all(torch.isfinite(p).all().item() for p in module.parameters()), 'Nonfinite trained parameters')
        result = {**counts, 'completed_budget': complete, 'stop_requested': stopped,
                  'convergence_verified': False, 'contract': run_contract,
                  'note': 'Budget/interface verification is not full-motion performance or hardware validation.'}
        write_json(output / ('smoke.json' if smoke else 'finished.json'), result)
        write_json(output / 'progress.json', result)
        print('[SMOKE_PASS]' if smoke else '[TRAIN_END]', output, flush=True)
        return 0 if complete else 130
    except Exception as exc:
        write_json(output / 'failure.json', {**counts, 'error': str(exc)})
        raise
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        try:
            if env is not None:
                env.close()
        finally:
            if run is not None:
                wandb.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'smoke', 'train'))
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--workspace', type=Path, default=WORKSPACE)
    parser.add_argument('--gmr', type=Path, default=GMR)
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--init-mode', choices=('partial', 'scratch'), default='partial')
    parser.add_argument('--gpu', type=int, choices=(0, 1, 2))
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--raw-steps', type=int, default=50000)
    parser.add_argument('--smoke-steps', type=int, default=16)
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--rescue-sigma', type=float, default=1.6)
    parser.add_argument('--rescue-alpha', type=float, default=16.0)
    args = parser.parse_args()
    for attr in ('project', 'workspace', 'gmr', 'baseline', 'init_checkpoint'):
        value = getattr(args, attr)
        if value is not None:
            setattr(args, attr, value.resolve())
    require(args.init_checkpoint is not None and args.init_checkpoint.is_dir(),
            'Valid --init-checkpoint directory is required')
    require(args.raw_steps > 0 and args.smoke_steps >= 16, 'Invalid budget')
    require(args.rescue_sigma > 0.4 and math.isfinite(args.rescue_sigma), 'Invalid rescue sigma')
    require(args.rescue_alpha > 0 and math.isfinite(args.rescue_alpha), 'Invalid rescue alpha')
    if args.num_envs is None:
        args.num_envs = 32 if args.command == 'smoke' else 8192
    require(args.num_envs >= 1, 'num-envs must be positive')
    lock = None
    hardware = None
    if args.command == 'check':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    else:
        require(args.gpu is not None, '--gpu is required; GPU 3 is prohibited')
        import fcntl
        lock = (args.project / 'logs/gpu_smoke.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Existing K1 queue/job holds the lock; no duplicate started')
        hardware = choose_gpu(args.gpu, args.command == 'train')
    # Use the existing isolated K1 caches, never edit the shared home W&B settings.
    cache_vars = {'XDG_CACHE_HOME': 'xdg', 'WARP_CACHE_PATH': 'warp',
                  'TORCHINDUCTOR_CACHE_DIR': 'torchinductor', 'WANDB_CACHE_DIR': 'wandb',
                  'WANDB_CONFIG_DIR': 'wandb_config', 'WANDB_DATA_DIR': 'wandb_data', 'TMPDIR': 'tmp'}
    for variable, folder in cache_vars.items():
        path = args.project / 'cache' / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    base, saved, rows, cfg = preflight(args.project, args.workspace, args.gmr, args.baseline)
    run_contract = contract(args.project, args.workspace, args.gmr, args.baseline, args.init_mode, args.seed,
                            args.init_checkpoint, args.rescue_sigma, args.rescue_alpha)
    if args.command == 'train':
        proofs = []
        for path in (args.project / 'runs').glob('backflip_smoke_*/smoke.json'):
            item = json.loads(path.read_text())
            if (item.get('contract') == run_contract and item.get('completed_budget')
                    and item.get('policy_update_calls', 0) > 0 and item.get('world_model_update_calls', 0) > 0):
                proofs.append(str(path))
        require(bool(proofs), 'Run this entrypoint smoke with these motions and initialization before training')
    label = 'backflip_' + args.command + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = args.project / ('diagnostics' if args.command == 'check' else 'runs') / label
    output.mkdir(parents=True, exist_ok=False)
    print('[OUTPUT]', output, flush=True)
    write_json(output / 'contract.json', run_contract)
    if args.command == 'check':
        result = cpu_check(base, args.project, cfg, args.baseline, args.init_mode, args.seed)
        write_json(output / 'cpu_transfer_check.json', {**result, 'contract': run_contract, 'references': rows})
        for row in result['transfer']:
            print('[TRANSFER]', row['component'], 'copied parameters:', row['copied_parameter_count'],
                  '/', row['total_parameter_count'], flush=True)
        print('[CPU_PASS] K1 entity, reference identity, partial loading and finite forwards verified. No GPU/training.', flush=True)
    else:
        return gpu_run(args, base, rows, cfg, output, run_contract, hardware)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
