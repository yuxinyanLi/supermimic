#!/usr/bin/env python3
"""Frozen-checkpoint reward/actor-gradient diagnostic; never calls an optimizer.

Server: python3 tools/Audit_K1_Reward_Signal.py --group partial --gpu 1
Requires the existing Play_K1_Local.py and comparison helper in tools/.
Uses one native mjlab environment, then eager 32-step WM rollouts. No viewer.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import runpy
import sys
import textwrap
import zipfile

PROJECT = Path('/mnt/data/code_lyxy2/projects/supermimic_k1')
PYTHON = Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic/.venv/bin/python')
WORKSPACE = PYTHON.parent.parent.parent.parent
GMR = Path('/mnt/data/GMR_Motion_Pipeline_full_lyxy')
TERM_NAMES = ('root_pos', 'root_ori', 'body_pos', 'body_ori', 'body_lin_vel', 'body_ang_vel')

# Counterfactual-only additive rescue kernels.  The official root-orientation
# term (weight 0.5, sigma 0.4, unchanged) is NOT replaced.  The extra per-step
# reward is 0.5 * alpha * exp(-root_sq / sigma**2); alpha is measured relative
# to the official root-orientation coefficient 0.5.
RESCUE_SIGMAS = (0.8, 1.0, 1.2, 1.6)
RESCUE_ALPHAS = (0.1, 0.25, 0.5, 1.0)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def configure_retained_backward():
    # Compiled helpers can donate backward buffers by default. Our separate
    # objective gradients intentionally reuse the graph, unlike a training step.
    # Set this BEFORE importing/first calling any compiled model helpers.
    import torch._functorch.config as functorch_config
    functorch_config.donated_buffer = False
    require(functorch_config.donated_buffer is False, 'Cannot enable reusable backward buffers')
    print('[AUTOGRAD_CONFIG] donated_buffer=False; retained-graph diagnostics enabled.', flush=True)


def formula_rows():
    rows = []
    for deg in (0, 15, 30, 45, 60, 90, 120, 150, 180):
        angle = math.radians(deg)
        kernel = math.exp(-(angle / .4) ** 2)
        rows.append({'angle_deg': deg, 'kernel': kernel,
                     'abs_dr_dtheta': .5 * 2 * angle / .4**2 * kernel})
    return rows


def split_reward_source(source):
    """Expose the installed official terms without changing their expressions."""
    source = textwrap.dedent(source)
    old = '  reward = sum(w * torch.exp(-err / std**2) for err, w, std in terms)'
    new = ('  parts = {name: dt * w * torch.exp(-err / std**2)\n'
           '           for name, (err, w, std) in zip(TERM_NAMES, terms)}')
    tail = '  return dt * (reward - 0.1 * action_rate - 2.0 * joint_limit)'
    replacement = ("  parts['action_rate'] = -dt * 0.1 * action_rate\n"
                   "  parts['joint_limit'] = -dt * 2.0 * joint_limit\n"
                   '  return parts, terms')
    for a, b in ((old, new), (tail, replacement)):
        require(source.count(a) == 1, 'Reward source differs from the reviewed term interface; stopped.')
        source = source.replace(a, b, 1)
    compile(source, '<reward term diagnostic>', 'exec')
    return source


def load_critic(torch, checkpoint):
    path = checkpoint / 'critic.pt'
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, 'Critic archive CRC failed')
    state = torch.load(path, map_location='cpu', weights_only=True)
    require(isinstance(state, dict) and bool(state), 'Invalid Critic state')
    require(all(not torch.is_tensor(v) or bool(torch.isfinite(v).all()) for v in state.values()),
            'Critic contains nonfinite tensors')
    return state


def scalar(value):
    return float(value.detach().float().mean().cpu())


def gradients(torch, objective, parameters):
    values = torch.autograd.grad(objective.mean(), parameters, retain_graph=True, allow_unused=True)
    require(all(v is None or bool(torch.isfinite(v).all()) for v in values), 'Nonfinite actor gradient')
    return [None if v is None else v.detach() for v in values]


def grad_norm(torch, grad):
    return math.sqrt(sum(float(v.double().square().sum()) for v in grad if v is not None))


def cosine(torch, a, b):
    na, nb = grad_norm(torch, a), grad_norm(torch, b)
    if na < 1e-30 or nb < 1e-30:
        return None
    dot = sum(float((x.double() * y.double()).sum())
              for x, y in zip(a, b) if x is not None and y is not None)
    return max(-1.0, min(1.0, dot / na / nb))


def probe(torch, actor, wm_env, critic, start, policy_cfg, split_reward, original_reward, wide_std):
    """Same reward/survival/bootstrap algebra as the official policy learner.

    Gradient decomposition is BEFORE optimizer transformations. Widened kernels
    are only evaluated on this same graph: no weights or actions are changed.
    """
    actor.train()
    # Keep the checkpoint's normalization fixed in this diagnostic. Motion-only
    # routing has no latent BC contribution, and gradients remain enabled.
    actor.obs_normalizer.eval()
    actor.goal_normalizers.eval()
    obs = wm_env.reset(start)
    survival = torch.ones(start.batch_size, device=start['state'].device)
    returns = {name: torch.zeros_like(survival) for name in (*TERM_NAMES, 'action_rate', 'joint_limit')}
    wide = torch.zeros_like(survival)
    rescue = {sigma: torch.zeros_like(survival) for sigma in RESCUE_SIGMAS}
    correction = torch.zeros_like(survival)
    aux = torch.zeros_like(survival)
    details = []
    for t in range(policy_cfg.horizon):
        with torch.autocast('cuda', torch.bfloat16, enabled=obs.is_cuda):
            action = actor(obs).float()
        last_action = wm_env.last_actions
        reference = wm_env._ref_body_state
        obs, reward, term_prob = wm_env.step(action)
        args = (wm_env.aux_state,
                *wm_env.representation.world_frame_bodies(wm_env.aux_state, wm_env.rep_state),
                wm_env.joint_state, action, last_action, *reference,
                wm_env.representation._soft_joint_pos_limits, wm_env.representation.dt)
        parts, terms = split_reward(*args)
        decomposed = sum(parts.values())
        require(bool(torch.allclose(decomposed, reward, atol=2e-6, rtol=2e-5)),
                'Decomposed reward does not equal the official WorldModelEnv reward')
        require(bool(torch.allclose(original_reward(*args), reward, atol=2e-6, rtol=2e-5)),
                'Reference reward implementation mismatch')
        discount = policy_cfg.gamma**t
        for name, value in parts.items():
            returns[name] = returns[name] + discount * survival * value
        root_sq, body_sq = terms[1][0], terms[3][0]
        wide_reward = wm_env.representation.dt * (
            .5 * torch.exp(-root_sq / wide_std**2) + torch.exp(-body_sq / wide_std**2))
        wide = wide + discount * survival * wide_reward
        for sigma in RESCUE_SIGMAS:
            # Keep the original precision kernels untouched; add a rescue tail
            # that still has gradient when the official kernel has saturated.
            rescue_reward = wm_env.representation.dt * 0.5 * torch.exp(-root_sq / sigma**2)
            rescue[sigma] = rescue[sigma] + discount * survival * rescue_reward
        # Diagnostic direction only: reducing root orientation squared error.
        # No survival factor, so terminating cannot improve this proxy by masking errors.
        correction = correction - discount * root_sq
        aux = aux + actor.auxiliary_loss()
        details.append({'imagined_step': t + 1,
                        'root_orientation_deg': scalar(root_sq.sqrt() * (180 / math.pi)),
                        'body_orientation_rms_deg': scalar(body_sq.sqrt() * (180 / math.pi)),
                        'root_kernel': scalar(torch.exp(-root_sq / .4**2)),
                        'survival_before': scalar(survival), 'termination_probability': scalar(term_prob),
                        **{name: scalar(v) for name, v in parts.items()}})
        if policy_cfg.survival_masking:
            survival = survival * (1 - term_prob)
    vmax = wm_env.max_step_reward / (1 - policy_cfg.gamma)
    value = critic(obs['critic']).clamp(max=vmax).squeeze(-1)
    alive = survival if policy_cfg.survival_masking else 1 - term_prob
    bootstrap = policy_cfg.gamma**policy_cfg.horizon * value * alive
    total = sum(returns.values()) + bootstrap - aux
    parameters = [p for p in actor.parameters() if p.requires_grad]
    proxy_grad = gradients(torch, correction, parameters)
    total_grad = gradients(torch, total, parameters)
    objectives = {
        'root_orientation': returns['root_ori'],
        'body_orientation': returns['body_ori'],
        'orientation_combined': returns['root_ori'] + returns['body_ori'],
        'position_combined': returns['root_pos'] + returns['body_pos'],
        'velocity_combined': returns['body_lin_vel'] + returns['body_ang_vel'],
        'penalties_combined': returns['action_rate'] + returns['joint_limit'],
        'critic_bootstrap': bootstrap,
        'auxiliary_objective': -aux,
        'orientation_wide_counterfactual': wide,
    }
    metrics = {'total': {'value': scalar(total), 'gradient_norm': grad_norm(torch, total_grad),
                         'cosine_to_root_correction': cosine(torch, total_grad, proxy_grad)}}
    for name, objective in objectives.items():
        grad = gradients(torch, objective, parameters) if objective.requires_grad else [None] * len(parameters)
        metrics[name] = {'value': scalar(objective), 'gradient_norm': grad_norm(torch, grad),
                         'cosine_to_root_correction': cosine(torch, grad, proxy_grad),
                         'cosine_to_total': cosine(torch, grad, total_grad)}
        del grad
    norm = grad_norm(torch, total_grad)
    factor = min(1.0, 1.0 / (norm + 1e-6))
    clipped = [None if v is None else (v * factor).clamp(-policy_cfg.grad_clip_value,
                                                        policy_cfg.grad_clip_value)
               for v in total_grad]
    metrics['clipped_total'] = {
        'gradient_norm': grad_norm(torch, clipped),
        'cosine_to_root_correction': cosine(torch, clipped, proxy_grad)}
    # Candidate screening: add each broad rescue kernel to the ORIGINAL total
    # objective gradient.  Original root+body precision rewards, all penalties,
    # survival, and Critic bootstrap stay unchanged.
    candidates = []
    for sigma in RESCUE_SIGMAS:
        extra_grad = gradients(torch, rescue[sigma], parameters)
        extra_norm = grad_norm(torch, extra_grad)
        extra_cos = cosine(torch, extra_grad, proxy_grad)
        for alpha in RESCUE_ALPHAS:
            candidate_grad = [
                None if extra is None and base is None else
                (alpha * (extra if extra is not None else torch.zeros_like(base)))
                + (base if base is not None else torch.zeros_like(extra))
                for base, extra in zip(total_grad, extra_grad)
            ]
            candidates.append({
                'sigma': sigma, 'alpha': alpha,
                'extra_gradient_norm': extra_norm,
                'extra_cosine_to_correction': extra_cos,
                'candidate_total_norm': grad_norm(torch, candidate_grad),
                'candidate_cosine_to_correction': cosine(torch, candidate_grad, proxy_grad),
                'baseline_total_cosine': metrics['total']['cosine_to_root_correction'],
                'baseline_total_norm': metrics['total']['gradient_norm'],
            })
        del extra_grad
    metrics['rescue_candidates'] = candidates
    return metrics, details


def run(args):
    os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', WANDB_MODE='offline',
                      MUJOCO_EGL_DEVICE_ID=str(args.gpu))
    for variable, folder in {'XDG_CACHE_HOME': 'xdg', 'WARP_CACHE_PATH': 'warp',
                             'TORCHINDUCTOR_CACHE_DIR': 'torchinductor', 'WANDB_CACHE_DIR': 'wandb',
                             'WANDB_CONFIG_DIR': 'wandb_config', 'WANDB_DATA_DIR': 'wandb_data',
                             'TMPDIR': 'tmp'}.items():
        path = PROJECT / 'cache' / folder
        require(path.is_dir(), f'Existing cache missing: {path}')
        os.environ[variable] = str(path)
    play = runpy.run_path(str(PROJECT / 'tools/Play_K1_Local.py'))
    helper = runpy.run_path(str(PROJECT / 'tools/Evaluate_K1_V11_Comparison.py'))
    experiment = helper['verify_runs'](PROJECT)[args.group]
    contract = experiment['contract']
    baseline = Path(contract['baseline'])
    entry_name = 'k1_backflip_transfer_v11.py' if args.group == 'partial' else 'k1_backflip_scratch_v11.py'
    entry = runpy.run_path(str(PROJECT / 'tools' / entry_name))
    require(entry['contract'](PROJECT, WORKSPACE, GMR, baseline, contract['init_mode'], contract['seed']) == contract,
            'Training source/model/data contract differs; stopped')
    hardware = entry['choose_gpu'](args.gpu, False)
    import torch
    configure_retained_backward()
    torch.set_num_threads(4)
    checkpoint = PROJECT / 'runs' / play['RUNS'][args.group] / 'checkpoints' / f'raw_{args.checkpoint_raw:09d}'
    states = play['load_checkpoint'](torch, checkpoint)
    critic_state = load_critic(torch, checkpoint)
    base, saved, references, _ = entry['preflight'](PROJECT, WORKSPACE, GMR, baseline)
    reference = next(r for r in references if r['label'] == args.clip)
    cfg = base['env_cfg'](PROJECT, play=True, motion_file=Path(reference['path']))
    cfg.scene.num_envs = 1
    cfg.seed = experiment['seed']
    cfg.observations['actor'].enable_corruption = False  # Representation owns sensor noise.
    cfg.commands['motion'].sampling_mode = 'start'
    cfg.episode_length_s = max(float(cfg.episode_length_s), (reference['frames'] - 1) / reference['fps'] + 2)
    rcfg = entry['runner_config'](experiment['seed'], experiment['raw_steps_budget'], False)
    actual, expected = json.loads(json.dumps(asdict(rcfg))), dict(experiment['runner_cfg'])
    actual.pop('run_name', None)
    expected.pop('run_name', None)
    require(actual == expected and rcfg.policy.horizon == 32, 'Learner configuration mismatch')
    import random
    import numpy as np
    from tensordict import TensorDict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends
    from supermimic.runners.supermimic_runner import build_actor, build_world_model
    from supermimic.models import build_mlp
    from supermimic.envs.world_model_env import WorldModelEnv
    from supermimic.tasks.task_spec import build_actor_obs_td
    from supermimic.utils.tracking_reward import tracking_reward

    configure_torch_backends()
    random.seed(experiment['seed'])
    np.random.seed(experiment['seed'])
    torch.manual_seed(experiment['seed'])
    torch.cuda.manual_seed_all(experiment['seed'])
    source = inspect.getsource(tracking_reward)
    namespace = dict(tracking_reward.__globals__, TERM_NAMES=TERM_NAMES)
    exec(compile(split_reward_source(source), '<reward term diagnostic>', 'exec'), namespace)
    split_reward = namespace['tracking_reward']
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    output = PROJECT / 'diagnostics' / f'reward_rescue_{args.group}_{args.clip}_{stamp}'
    output.mkdir(exist_ok=False)
    metadata = {
        'group': args.group, 'checkpoint_raw': args.checkpoint_raw, 'reference': reference,
        'hardware': hardware, 'requested_times_s': args.times, 'sensor_noise': args.sensor_noise,
        'policy_cfg': asdict(rcfg.policy), 'wide_std_counterfactual': args.wide_std,
        'rescue_definition': 'official rewards unchanged; extra root_ori reward = 0.5*alpha*exp(-root_sq/sigma**2); alpha relative to official root weight 0.5',
        'rescue_sigmas': RESCUE_SIGMAS, 'rescue_alphas': RESCUE_ALPHAS,
        'training_contract': contract,
        'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'diagnostic_autograd': {'donated_buffer': False, 'retain_graph': True},
        'weight_sha256': {name: entry['sha'](checkpoint / name)
                          for name in ('actor.pt', 'world_model.pt', 'critic.pt')},
        'limitations': [
            'One native rollout from frame zero, not the original 8192-env training replay distribution.',
            'Each gradient probe has one start state, not a 4096-start training minibatch.',
            'Gradients use the learned model; simulator gradients and model-Jacobian correctness are not established.',
            'A root-error correction cosine is a diagnostic proxy, not overall task success.',
            'Wider rewards use identical imagined states; no retraining benefit is established.',
            'Reports gradients and clipping, not Adam/Muon updates: optimizer states were not saved.',
            'Checkpoint normalizers stay frozen, even while the motion actor is in training mode.',
            'Startup domain randomization is retained; compare groups with the same settings.',
        ],
    }
    save_json(output / 'audit_config.json', metadata)
    print('[OUTPUT]', output, flush=True)
    env = None
    try:
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device='cuda:0'))
        wm = build_world_model(rcfg, env, 'cuda:0')
        wm.load_bundle(states['world_model.pt'])
        actor = build_actor(rcfg, wm, 'cuda:0')
        actor.load_state_dict(states['actor.pt'], strict=True)
        actor.set_slot_mix({'motion': 1.0})
        critic = build_mlp(wm.representation.rep_state_dim + wm.num_goals + wm.sim_context.output_dim,
                           rcfg.critic_hidden_dims, output_dim=1).to('cuda:0')
        critic.load_state_dict(critic_state, strict=True)
        del states, critic_state
        actor.eval()
        critic.eval().requires_grad_(False)
        wm.dynamics.eval().requires_grad_(False)
        wm.representation.eval().requires_grad_(False)
        modules = {'actor': actor, 'dynamics': wm.dynamics, 'representation': wm.representation,
                   'sim_context': wm.sim_context, 'critic': critic}
        before = {name: entry['state_hash'](module.state_dict()) for name, module in modules.items()}
        command = env.unwrapped.command_manager.get_term('motion')
        require(len(command.motion.motion_ends) == 1, 'Expected one selected reference clip')
        command.reset_to_frame(torch.tensor([0], device=env.device), 0)
        raw_env = env.unwrapped
        raw_env.scene.write_data_to_sim()
        raw_env.sim.forward()
        raw_env.sim.sense()
        raw_env.observation_manager.compute(update_history=True)
        active_tasks = [ts for ts in actor.task_specs if ts.name == 'motion']
        noisy = args.sensor_noise == 'training'

        class DiagnosticWMEnv(WorldModelEnv):
            def _synth_sensor(self):
                return self.representation.compute_actor_sensor(
                    self.rep_state, self.sim_ctx, aux_state=self.aux_state,
                    joint_state=self.joint_state, last_action=self.last_actions, noisy=noisy)

            def _warmstart_past_sensors(self, batch):
                return super()._warmstart_past_sensors(batch) if noisy else batch['sensor_window'][:, :-1]

        wm_env = DiagnosticWMEnv(wm.dynamics, wm.representation, env, active_tasks,
                                  rcfg.history_length, rcfg.termination_softness)
        dt = raw_env.step_dt
        require(abs(dt - .02) < 1e-10, 'Expected 50 Hz native environment')
        wanted = {int(round(t / dt)): t for t in args.times}
        require(all(0 <= frame < reference['frames'] - rcfg.policy.horizon for frame in wanted),
                'A requested time does not leave 32 steps before clip end')
        starts, real_rows = [], []
        raw_history = history = None
        with torch.no_grad():
            for frame_index in range(max(wanted) + 1):
                obs = env.get_observations()
                motion_time = command.time_steps.clone()
                require(int(motion_time[0]) == frame_index, 'Unexpected reset or frame jump during native collection')
                state = obs['full_state']
                rep = wm.representation.represent(state)
                aux_state = wm.representation.extract_aux_state(state)
                context = wm.sim_context.read(raw_env)
                sensor = wm.representation.compute_actor_sensor(rep, context, aux_state=aux_state,
                                                                sim_actor_obs=obs['actor'], noisy=noisy)
                history = (sensor.unsqueeze(1).repeat(1, rcfg.history_length, 1) if history is None else
                           torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1))
                raw_history = (obs['actor'].unsqueeze(1).repeat(1, rcfg.history_length, 1) if raw_history is None else
                               torch.cat((raw_history[:, 1:], obs['actor'].unsqueeze(1)), dim=1))
                goals = {ts.name: ts.extract_training_goal(command.motion, motion_time, aux_state)
                         for ts in active_tasks}
                action = actor(build_actor_obs_td(goals, history))
                root_q, ref_q = state[0, 3:7], command.anchor_quat_w[0]
                dot = torch.abs((root_q / root_q.norm() * ref_q / ref_q.norm()).sum()).clamp(0, 1)
                angle_deg = scalar(2 * torch.acos(dot) * (180 / math.pi))
                real_rows.append({'reference_frame': frame_index, 'reference_time_s': frame_index * dt,
                                  'root_orientation_deg': angle_deg,
                                  'root_kernel_pre_step_proxy': math.exp(-(math.radians(angle_deg) / .4)**2)})
                if frame_index in wanted:
                    pad = torch.arange(rcfg.history_length, device=state.device)[None, :] < max(0, rcfg.history_length - 1 - frame_index)
                    start = TensorDict({'state': state.detach().clone(),
                                        'prev_action': raw_env.action_manager.action.detach().clone(),
                                        'motion_time': motion_time.detach().clone(),
                                        'sim_ctx': context.detach().clone(),
                                        'sensor_window': raw_history.detach().clone(), 'pad_mask': pad}, batch_size=[1])
                    starts.append((frame_index, angle_deg, start))
                    print('[COLLECTED]', frame_index * dt, 's; root error=', round(angle_deg, 2), 'deg', flush=True)
                if frame_index == max(wanted):
                    break
                _, _, dones, _ = env.step(action)
                require(not bool(dones.any()), f'Native rollout terminated at {frame_index * dt:.2f}s; inspect failure before requested samples')
        with (output / 'native_tracking.csv').open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(real_rows[0]))
            writer.writeheader()
            writer.writerows(real_rows)
        results = []
        for frame, angle, start in starts:
            # Same diagnostic RNG at a given reference time in each group.
            torch.manual_seed(12345 + frame)
            torch.cuda.manual_seed_all(12345 + frame)
            metrics, details = probe(torch, actor, wm_env, critic, start, rcfg.policy,
                                     split_reward, tracking_reward, args.wide_std)
            result = {'reference_frame': frame, 'reference_time_s': frame * dt,
                      'native_root_orientation_deg': angle, 'metrics': metrics, 'imagined_steps': details}
            results.append(result)
            save_json(output / 'gradient_results.json', {'samples': results, 'completed': False})
            brief = {k: result[k] for k in ('reference_time_s', 'native_root_orientation_deg')}
            brief.update(orientation_gradient_norm=metrics['orientation_combined']['gradient_norm'],
                         total_gradient_norm=metrics['total']['gradient_norm'],
                         total_cosine_to_root_correction=metrics['total']['cosine_to_root_correction'],
                         wide_orientation_gradient_norm=metrics['orientation_wide_counterfactual']['gradient_norm'],
                         bootstrap_gradient_norm=metrics['critic_bootstrap']['gradient_norm'])
            print('[GRADIENT]', json.dumps(brief, allow_nan=False), flush=True)
        after = {name: entry['state_hash'](module.state_dict()) for name, module in modules.items()}
        require(before == after, 'Unexpected in-memory state change; diagnostic failed invariant')
        save_json(output / 'gradient_results.json', {'samples': results, 'completed': True,
                                                     'all_network_states_unchanged': True,
                                                     'state_hashes': after})
        print('[AUDIT_COMPLETE] All network states unchanged. No optimizer was created or stepped.', flush=True)
        print('[RESULT]', output / 'gradient_results.json', flush=True)
    finally:
        if env is not None:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('partial', 'scratch'))
    parser.add_argument('--clip', choices=('90_19_v16', '85_14_v11'), default='85_14_v11')
    parser.add_argument('--checkpoint-raw', type=int, default=48000)
    parser.add_argument('--gpu', type=int, choices=(0, 1, 2), default=1)
    parser.add_argument('--times', type=float, nargs='+', default=[4, 8, 10, 10.5, 11, 12, 15, 18, 21])
    parser.add_argument('--wide-std', type=float, default=.8)
    parser.add_argument('--sensor-noise', choices=('training', 'off'), default='training')
    parser.add_argument('--formula-only', action='store_true', help='Stdlib-only formula check; no GPU, model load or file writes.')
    args = parser.parse_args()
    if args.formula_only:
        print(json.dumps(formula_rows(), ensure_ascii=False, indent=2))
        return
    require(args.group is not None, 'Specify --group partial or --group scratch')
    require(args.checkpoint_raw > 0 and args.wide_std > .4 and math.isfinite(args.wide_std), 'Invalid checkpoint or wide std')
    require(all(math.isfinite(t) and t >= 0 for t in args.times), 'Times must be finite and nonnegative')
    require(PYTHON.is_file() and PROJECT.is_dir(), 'Run this diagnostic in the server project')
    if Path(sys.prefix).resolve() != PYTHON.parent.parent.resolve():
        os.execv(str(PYTHON), [str(PYTHON), '-u', str(Path(__file__).resolve()), *sys.argv[1:]])
    run(args)


if __name__ == '__main__':
    main()
