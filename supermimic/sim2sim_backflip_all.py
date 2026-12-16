"""G1 CMU E0-E4 native MuJoCo CPU Sim2Sim and matched Play comparison.
Uses the completed Play run as the source protocol. Policy inference and physics
run on CPU. Generates new native trajectories, reports and synchronized MP4s.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace


import csv
import gc
import importlib.util
sys.dont_write_bytecode=True
import play_backflip_all as play
ROOT=play.ROOT
OUT=ROOT/'logs/backflip_sim2sim_all'
PLAY_SOURCE=ROOT/'logs/backflip_play_all/20261216_125243_381564'
PLAY_SCRIPT_SHA='bfcd54cf74febbdbd4832ea27ac33bc4fdbdef370e2808863b6fe259dbf5fb17'
ARMS=play.ARMS
METRICS=('error_anchor_pos','error_anchor_rot','error_body_pos','error_body_rot','error_joint_pos')
BASELINE={}
def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def configure_cpu(output):
    # Set before importing any heavy project module; never select a physical GPU.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '2'
    cache = output / 'cache'
    for name, folder in {
        'TMPDIR': 'tmp', 'XDG_CACHE_HOME': 'xdg', 'TORCHINDUCTOR_CACHE_DIR': 'inductor',
        'TORCH_EXTENSIONS_DIR': 'torch', 'TRITON_CACHE_DIR': 'triton',
        'CUDA_CACHE_PATH': 'cuda', 'WANDB_CACHE_DIR': 'wandb',
    }.items():
        path = cache / folder
        path.mkdir(parents=True, exist_ok=False)
        os.environ[name] = str(path)
    os.environ['TMP'] = os.environ['TEMP'] = os.environ['TMPDIR']


def rotation(q):
    """wxyz -> rotation matrix, including batched arrays."""
    import numpy as np
    q = np.asarray(q, dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(q).all() or (norms < 1e-12).any():
        raise RuntimeError('Invalid quaternion')
    w, x, y, z = np.moveaxis(q / norms, -1, 0)
    return np.stack([
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ], axis=-1).reshape(q.shape[:-1] + (3, 3))


def quat_product(a, b):
    import numpy as np
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def make_goal(motion, frame, root_quat):
    import numpy as np
    idx = np.minimum(frame + np.arange(10) * 5, len(motion['joint_pos']) - 1)
    content = np.concatenate([motion['joint_pos'][idx], motion['joint_vel'][idx]], axis=-1).reshape(-1)
    relative = rotation(root_quat).T @ rotation(motion['root_quat_w'][idx])
    # Match official quat_to_rot6d: first two columns, flattened in row order.
    return np.concatenate([content, relative[..., :2].reshape(-1)]).astype(np.float32)


def scene_and_contract():
    import numpy as np
    import mujoco
    import torch
    import mjlab
    import supermimic
    from mjlab.scene import Scene
    from mjlab.utils.lab_api.string import resolve_matching_names_values
    from supermimic.tasks.env_cfgs import gencoord_env_cfg

    for package, root in ((supermimic, ROOT), (mjlab, ROOT.parent / 'mjlab_research')):
        if not Path(package.__file__).resolve().is_relative_to(root.resolve()):
            raise RuntimeError(f'Imported package is outside the pinned repository: {package.__file__}')
    cfg = gencoord_env_cfg(play=True)
    cfg.scene.num_envs = 1
    scene = Scene(cfg.scene, device='cpu')  # Compile-time MjSpec only; no Simulation/put_model.
    model = scene.compile()
    cfg.sim.mujoco.apply(model)
    if mujoco.__version__ != '4.0.1':
        raise RuntimeError(f'Unexpected native MuJoCo version: {mujoco.__version__}')
    robot = scene['robot']
    names = list(robot.joint_names)
    action_cfg = cfg.actions['joint_pos']
    _, action_names = robot.find_joints_by_actuator_names(action_cfg.actuator_names)
    if list(action_names) != names or len(names) != 29 or model.nu != 29:
        raise RuntimeError('Expected the pinned 29-joint natural action order')
    if action_cfg.clip is not None or not action_cfg.use_default_offset:
        raise RuntimeError('Unexpected position-action preprocessing')
    if list(cfg.actions) != ['joint_pos']:
        raise RuntimeError('Additional action terms are unsupported')
    for act in robot.actuators:
        if type(act).__name__ != 'BuiltinPositionActuator' or act.cfg.delay_max_lag != 0:
            raise RuntimeError('This bridge requires the original non-delayed built-in position actuators')
    if list(cfg.observations['actor'].terms) != ['projected_gravity', 'base_ang_vel', 'joint_pos', 'joint_vel', 'actions']:
        raise RuntimeError('Actor observation contract changed')
    if set(cfg.terminations) != {'time_out', 'motion_end', 'anchor_pos', 'anchor_ori'}:
        raise RuntimeError('Termination contract changed')
    joint_ids = np.array([model.joint('robot/' + name).id for name in names], dtype=int)
    if not np.all(model.jnt_type[joint_ids] == int(mujoco.mjtJoint.mjJNT_HINGE)):
        raise RuntimeError('Non-hinge policy joints are unsupported')
    qadr, vadr = model.jnt_qposadr[joint_ids].copy(), model.jnt_dofadr[joint_ids].copy()
    free = np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
    if len(free) != 1 or model.nq != 36 or model.nv != 35 or model.nkey != 1:
        raise RuntimeError('Unexpected floating-base scene topology/keyframe')
    free_q, free_v = int(model.jnt_qposadr[free[0]]), int(model.jnt_dofadr[free[0]])
    default_pos = model.key_qpos[0, qadr].astype(np.float32)
    default_vel = np.zeros(29, dtype=np.float32)
    indices, _, values = resolve_matching_names_values(robot.cfg.init_state.joint_vel, names)
    default_vel[indices] = values
    scales = np.ones(29, dtype=np.float32)
    if isinstance(action_cfg.scale, dict):
        indices, _, values = resolve_matching_names_values(action_cfg.scale, names)
        scales[indices] = values
    else:
        scales.fill(action_cfg.scale)
    ctrl_ids = []
    for jid in joint_ids:
        ids = np.flatnonzero((model.actuator_trnid[:, 0] == jid) &
                             (model.actuator_trntype == int(mujoco.mjtTrn.mjTRN_JOINT)))
        if len(ids) != 1 or not np.allclose(model.actuator_gear[ids[0]], [1, 0, 0, 0, 0, 0]):
            raise RuntimeError('Expected exactly one direct native position actuator per joint')
        ctrl_ids.append(int(ids[0]))
    friction_cfg = cfg.events['foot_friction'].params
    if friction_cfg['operation'] != 'abs':
        raise RuntimeError('Unexpected friction operation')
    import re
    expression = friction_cfg['asset_cfg'].geom_names
    foot_ids = [i for i in range(model.ngeom)
                if re.fullmatch(expression, model.geom(i).name.removeprefix('robot/'))]
    if len(foot_ids) != 14:
        raise RuntimeError(f'Expected 14 foot collision geoms, got {len(foot_ids)}')
    # Official scalar friction randomization targets the sliding component only.
    model.geom_friction[foot_ids, 0] = 1.0
    root_id = model.body('robot/pelvis').id
    gyro = model.sensor('robot/imu_ang_vel').id
    if int(model.sensor_type[gyro]) != int(mujoco.mjtSensor.mjSENS_GYRO) or model.sensor_dim[gyro] != 3:
        raise RuntimeError('Expected the pinned pelvis gyroscope')
    body_ids = np.array([model.body('robot/' + n).id for n in cfg.commands['motion'].body_names])
    return model, cfg, {
        'joint_names': names, 'joint_ids': joint_ids, 'qadr': qadr, 'vadr': vadr,
        'ctrl_ids': np.array(ctrl_ids), 'free_q': free_q, 'free_v': free_v,
        'root_id': root_id, 'body_ids': body_ids, 'default_pos': default_pos,
        'default_vel': default_vel, 'scale': scales, 'gyro_adr': int(model.sensor_adr[gyro]),
        'foot_ids': foot_ids, 'soft_limit_factor': float(robot.cfg.articulation.soft_joint_pos_limit_factor),
    }


def load_motion(path, row, names, dt):
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        motion = {name: archive[name].copy() for name in archive.files}
    if motion['joint_names'].tolist() != names:
        raise RuntimeError('NPZ joint order differs from the pinned robot')
    if not math.isclose(float(motion['fps'].item()) * dt, 1.0, abs_tol=1e-8):
        raise RuntimeError('NPZ frame rate differs from the control frequency')
    length = row['output_frames']
    for name, width in {'joint_pos': 29, 'joint_vel': 29, 'root_pos_w': 3,
                        'root_quat_w': 4, 'root_lin_vel_w': 3, 'root_ang_vel_w': 3}.items():
        if motion[name].shape != (length, width) or not np.isfinite(motion[name]).all():
            raise RuntimeError(f'Invalid motion array: {name}')
    if np.max(np.abs(np.linalg.norm(motion['root_quat_w'], axis=-1) - 1)) > 1e-4:
        raise RuntimeError('Reference quaternions are not normalized')
    return motion


def set_reference(model, data, contract, motion, frame, *, clamp_initial=False):
    import numpy as np
    import mujoco
    q, v = contract['free_q'], contract['free_v']
    data.qpos[:] = model.key_qpos[0]
    data.qvel[:] = 0
    data.qpos[q:q+3] = motion['root_pos_w'][frame]
    quat = motion['root_quat_w'][frame]
    data.qpos[q+3:q+7] = quat
    positions = motion['joint_pos'][frame]
    if clamp_initial:
        limits = model.jnt_range[contract['joint_ids']].astype(np.float32)
        center = limits.mean(axis=-1)
        half = (limits[:, 1] - limits[:, 0]) * 0.5 * contract['soft_limit_factor']
        positions = np.clip(positions, center-half, center+half)
    data.qpos[contract['qadr']] = positions
    data.qvel[v:v+3] = motion['root_lin_vel_w'][frame]
    data.qvel[v+3:v+6] = rotation(quat).T @ motion['root_ang_vel_w'][frame]
    data.qvel[contract['vadr']] = motion['joint_vel'][frame]
    if clamp_initial:
        data.ctrl[contract['ctrl_ids']] = positions
        mujoco.mj_forward(model, data)
    else:
        mujoco.mj_kinematics(model, data)


def observe(data, contract, last_action):
    import numpy as np
    gravity = rotation(data.xquat[contract['root_id']]).T @ np.array([0., 0., -1.])
    adr = contract['gyro_adr']
    return np.concatenate([gravity, data.sensordata[adr:adr+3],
                           data.qpos[contract['qadr']] - contract['default_pos'],
                           data.qvel[contract['vadr']] - contract['default_vel'],
                           last_action]).astype(np.float32)


def export_actor(path, output, motion, initial_quat):
    import numpy as np
    import torch
    import torch.nn as nn
    from supermimic.models import MultiEncoderAE
    from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td
    from supermimic.representations import motion_goal_window, assemble_anchor_window

    def unused(*_):
        raise RuntimeError('Training goal extractor is not used by this CPU actor')

    actor = MultiEncoderAE(
        obs_dim=93, action_dim=29,
        task_specs=[TaskSpec('motion', 640, unused), TaskSpec('velocity', 3, unused)],
        slot_mix={'motion': 1.0, 'velocity': 0.0}, latent_dim=32,
        hidden_dims=(2048, 1024, 512, 256), latent_bc_weight=0.1, history_length=10,
    ).cpu().eval()
    weights = torch.load(path, map_location='cpu', weights_only=True)
    if not weights or any(not torch.isfinite(value).all().item() for value in weights.values()):
        raise RuntimeError('Invalid actor checkpoint')
    actor.load_state_dict(weights, strict=True)
    actor.requires_grad_(False)

    class MotionActor(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.obs_normalizer = copy.deepcopy(original.obs_normalizer)
            self.goal_normalizer = copy.deepcopy(original.goal_normalizers['motion'])
            self.encoder = copy.deepcopy(original.encoders['motion'])
            self.decoder = copy.deepcopy(original.decoder)

        def forward(self, history, goal):
            z = torch.tanh(self.encoder(self.goal_normalizer(goal)))
            return self.decoder(torch.cat([z, self.obs_normalizer(history).flatten(1)], dim=-1))

    wrapper = MotionActor(actor).eval().requires_grad_(False)
    history = torch.zeros(1, 10, 93)
    goal = torch.from_numpy(make_goal(motion, 0, initial_quat))[None]
    with torch.no_grad():
        exported = torch.jit.trace(wrapper, (history, goal), check_trace=True)
    torch.jit.save(exported, str(output / 'policy_cpu.ts'))
    exported = torch.jit.load(str(output / 'policy_cpu.ts'), map_location='cpu').eval()
    for parameter in exported.parameters():
        parameter.requires_grad_(False)
    loader = SimpleNamespace(**{k: torch.from_numpy(motion[k].astype(np.float32)) for k in
                               ('joint_pos', 'joint_vel', 'root_pos_w', 'root_quat_w')},
                             motion_ends=torch.tensor([len(motion['joint_pos'])]))
    max_goal_error = max_action_error = 0.0
    rng = np.random.default_rng(0)
    # Check random orientations, late-window clamping, and nonzero history inputs
    # against the pinned official goal functions and actual loaded official actor.
    for frame in (0, 1, len(motion['joint_pos'])//2, len(motion['joint_pos'])-2,
                  len(motion['joint_pos'])-1):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        idx = np.minimum(frame + np.arange(10)*5, len(motion['joint_pos'])-1)
        content = motion_goal_window(loader, torch.tensor([frame]))
        _, ori = assemble_anchor_window(
            torch.zeros(1, 3), torch.tensor(quat, dtype=torch.float32)[None],
            loader.root_pos_w[torch.tensor(idx)][None], loader.root_quat_w[torch.tensor(idx)][None],
        )
        official_goal = torch.cat([content, ori], dim=-1)
        actual_goal = torch.from_numpy(make_goal(motion, frame, quat))[None]
        np.testing.assert_allclose(actual_goal.numpy(), official_goal.numpy(), atol=3e-5, rtol=2e-5)
        max_goal_error = max(max_goal_error, float((actual_goal-official_goal).abs().max()))
        history = torch.tensor(rng.normal(0, 0.1, size=(1, 10, 93)), dtype=torch.float32)
        with torch.no_grad():
            reference = actor(build_actor_obs_td({'motion': official_goal}, history))
            deployed = exported(history, official_goal)
        torch.testing.assert_close(deployed, reference, atol=2e-5, rtol=2e-5)
        max_action_error = max(max_action_error, float((deployed-reference).detach().abs().max().item()))
    checks = {'goal_max_abs_error_vs_official': max_goal_error,
              'export_max_abs_action_error_vs_loaded_official_actor': max_action_error,
              'strict_checkpoint_loading': True,
              'gpu_vs_cpu_observation_parity_tested': False,
              'note': 'Pure goal/export checks; full GPU/CPU trajectory parity remains empirical.'}
    write_json(output / 'contract_checks.json', checks)
    print(f'[CONTRACT] official goal and exported policy checks passed: {checks}', flush=True)
    return exported


def errors(data, reference, contract):
    import numpy as np
    root, bodies = contract['root_id'], contract['body_ids']
    robot_q, ref_q = data.xquat[root], reference.xquat[root]
    dot = float(abs(np.dot(robot_q, ref_q)))
    delta = quat_product(robot_q, ref_q * np.array([1., -1., -1., -1.]))
    w, x, y, z = delta
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    c, s = math.cos(yaw), math.sin(yaw)
    yaw_matrix = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    origin = data.xpos[root].copy()
    origin[2] = reference.xpos[root, 2]
    aligned = origin + (reference.xpos[bodies] - reference.xpos[root]) @ yaw_matrix.T
    return {'error_anchor_pos': float(np.linalg.norm(data.xpos[root]-reference.xpos[root])),
            'error_anchor_rot': float(2*math.acos(min(1., max(0., dot)))),
            'error_body_pos': float(np.linalg.norm(aligned-data.xpos[bodies], axis=-1).mean()),
            'error_body_rot': body_rotation_error(data.xquat[bodies],reference.xquat[bodies],yaw_matrix),
            'error_joint_pos': float(np.linalg.norm(data.qpos[contract['qadr']]-reference.qpos[contract['qadr']]))}


def failure_reasons(data, reference, contract, cfg):
    root = contract['root_id']
    reasons = []
    if abs(float(data.xpos[root, 2] - reference.xpos[root, 2])) > cfg.terminations['anchor_pos'].params['threshold']:
        reasons.append('anchor_pos')
    ref_g = (rotation(reference.xquat[root]).T @ [0., 0., -1.])[2]
    robot_g = (rotation(data.xquat[root]).T @ [0., 0., -1.])[2]
    if abs(float(ref_g-robot_g)) > cfg.terminations['anchor_ori'].params['threshold']:
        reasons.append('anchor_ori')
    return reasons




def body_rotation_error(actual,reference,yaw):
    import numpy as np
    a=rotation(actual)
    b=yaw@rotation(reference)
    cos=(np.einsum('bij,bij->b',a,b)-1.)/2
    return float(np.arccos(np.clip(cos,-1.,1.)).mean())


class NativeBatch:
    """Independent worlds with per-clip clocks and no reset-on-failure."""

    def __init__(self, model, cfg, contract, motions, rows, seconds, full):
        import numpy as np
        import mujoco
        self.model, self.cfg, self.contract = model, cfg, contract
        self.motions, self.rows = motions, rows
        self.count = len(rows)
        self.dt = float(model.opt.timestep)*cfg.decimation
        self.lengths = np.array([len(motion['joint_pos']) for motion in motions], dtype=int)
        self.limits = self.lengths.copy() if full else np.minimum(
            self.lengths, max(1, math.floor(seconds/self.dt+1e-8)))
        self.datas = [mujoco.MjData(model) for _ in rows]
        self.references = [mujoco.MjData(model) for _ in rows]
        self.steps = np.zeros(self.count, dtype=int)
        self.statuses = ['running']*self.count
        self.reasons = [[] for _ in rows]
        self.sums = np.zeros((self.count, len(METRICS)), dtype=np.float64)
        self.max_contacts = np.zeros(self.count, dtype=int)
        self.solver_limits = np.zeros(self.count, dtype=int)
        self.substeps = np.zeros(self.count, dtype=int)
        self.history = np.empty((self.count, 10, 93), dtype=np.float32)
        self.last = np.zeros((self.count, 29), dtype=np.float32)
        self.ticks = 0
        self.reward_scorer = None
        self.pose_trace=[[] for _ in rows]
        self.metric_trace=[[] for _ in rows]
        for i, (data, motion) in enumerate(zip(self.datas, motions, strict=True)):
            set_reference(model, data, contract, motion, 0, clamp_initial=True)
            self.check_physics(i, check_clock=False)
            sensor = observe(data, contract, self.last[i])
            self.history[i] = np.repeat(sensor[None], 10, axis=0)

    def active(self):
        return [i for i, status in enumerate(self.statuses) if status == 'running']

    def check_physics(self, i, *, check_clock, previous_time=None):
        import numpy as np
        data = self.datas[i]
        if any(not np.isfinite(getattr(data, key)).all() for key in ('qpos', 'qvel', 'qacc', 'sensordata')):
            raise RuntimeError(f'{self.rows[i]["name"]}: non-finite native state/sensor')
        warnings = [int(w.number) for w in data.warning]
        if any(warnings):
            raise RuntimeError(f'{self.rows[i]["name"]}: native physics warning counters {warnings}')
        if check_clock and not math.isclose(float(data.time)-previous_time, self.model.opt.timestep, abs_tol=1e-8):
            raise RuntimeError(f'{self.rows[i]["name"]}: native physics time did not advance correctly')

    def tick(self, policy):
        import numpy as np
        import mujoco
        active = self.active()
        if not active:
            return []
        goals = []
        for i in active:
            data, reference, motion = self.datas[i], self.references[i], self.motions[i]
            frame = int(self.steps[i])
            set_reference(self.model, reference, self.contract, motion, frame)
            all_ids=self.contract['all_body_ids']
            self.pose_trace[i].append(np.concatenate([data.xpos[all_ids],data.xquat[all_ids]],axis=-1).astype(np.float32))
            error = errors(data, reference, self.contract)
            self.metric_trace[i].append([error['error_body_pos'],error['error_body_rot']])
            self.sums[i] += [error[key] for key in METRICS]
            goals.append(make_goal(motion, frame, data.xquat[self.contract['root_id']]))
        actions = policy(self.history[active].copy(), np.stack(goals))
        if actions.shape != (len(active), 29) or not np.isfinite(actions).all():
            raise RuntimeError('Shared actor returned invalid batch actions')
        if self.reward_scorer is not None:
            self.reward_scorer.begin_tick(active, actions)
        finished = []
        for slot, i in enumerate(active):
            data, reference = self.datas[i], self.references[i]
            action = actions[slot]
            data.ctrl[self.contract['ctrl_ids']] = action*self.contract['scale']+self.contract['default_pos']
            for _ in range(self.cfg.decimation):
                previous = float(data.time)
                mujoco.mj_step(self.model, data)
                self.substeps[i] += 1
                self.check_physics(i, check_clock=True, previous_time=previous)
                self.max_contacts[i] = max(self.max_contacts[i], int(data.ncon))
                iterations = np.asarray(data.solver_niter)
                self.solver_limits[i] += int(iterations.size > 0 and iterations.max() >= self.model.opt.iterations)
            if self.reward_scorer is not None:
                self.reward_scorer.capture_world(i)
            # Same timing as the pinned source: check before final forward.
            reasons = failure_reasons(data, reference, self.contract, self.cfg)
            self.steps[i] += 1
            if reasons:
                self.statuses[i], self.reasons[i] = 'failed', reasons
            elif self.steps[i] == self.lengths[i]:
                self.statuses[i], self.reasons[i] = 'full_clip_completed', ['motion_end']
            elif self.steps[i] == self.limits[i]:
                self.statuses[i] = 'segment_completed'
            mujoco.mj_forward(self.model, data)
            self.check_physics(i, check_clock=False)
            self.last[i] = action
            sensor = observe(data, self.contract, action)
            self.history[i, :-1] = self.history[i, 1:].copy()
            self.history[i, -1] = sensor
            if self.statuses[i] != 'running':
                finished.append(i)
        if self.reward_scorer is not None:
            self.reward_scorer.finish_tick(active)
        self.ticks += 1
        return finished

    def stop_active(self, reason):
        for i in self.active():
            self.statuses[i] = reason

    def records(self):
        result = []
        for i, row in enumerate(self.rows):
            steps = int(self.steps[i])
            error = (self.sums[i]/steps).tolist() if steps else [None]*len(METRICS)
            result.append({
                'name': row['name'], 'status': self.statuses[i],
                'steps': steps, 'requested_steps': int(self.limits[i]),
                'full_clip_steps': int(self.lengths[i]), 'completion_fraction': steps/int(self.lengths[i]),
                'tracked_duration_seconds': steps*self.dt,
                'full_clip_duration_seconds': int(self.lengths[i])*self.dt,
                'completed_without_failure': self.statuses[i] == 'full_clip_completed',
                'termination_reasons': self.reasons[i], **dict(zip(METRICS, error)),
                'native_physics': {'substeps': int(self.substeps[i]),
                    'max_contacts': int(self.max_contacts[i]),
                    'solver_substeps_at_iteration_limit': int(self.solver_limits[i]),
                    'warning_counts': [int(w.number) for w in self.datas[i].warning]},
                'source_play': BASELINE[row['name']],
                'failed': self.statuses[i]=='failed',
            })
            if self.reward_scorer is not None:
                result[-1].update(self.reward_scorer.record(i))
        return result


class NativeRewardScorer:
    def __init__(self, batch, output):
        import numpy as np
        import torch
        from mjlab.utils.forward_kinematics import ForwardKinematics
        from mjlab.tasks.tracking.mdp.commands import MotionCommand
        from mjlab.entity.data import compute_velocity_from_cvel
        self.np, self.torch = np, torch
        self.batch, self.output = batch, Path(output)
        self.MotionCommand = MotionCommand
        self.velocity_from_cvel = compute_velocity_from_cvel
        expected = {'motion_global_root_pos', 'motion_global_root_ori', 'motion_body_pos',
                    'motion_body_ori', 'motion_body_lin_vel', 'motion_body_ang_vel',
                    'action_rate_l2', 'joint_limit'}
        if set(batch.cfg.rewards) != expected or not batch.cfg.scale_rewards_by_dt:
            raise RuntimeError('Unexpected reward terms or dt scaling; refuse mismatched normalized return')
        self.terms = list(batch.cfg.rewards.items())
        if any(not math.isfinite(term.weight) for _, term in self.terms):
            raise RuntimeError('Non-finite reward weight')
        self.positive_weight_sum = sum(term.weight for _, term in self.terms if term.weight > 0)
        if self.positive_weight_sum <= 0:
            raise RuntimeError('No positive reward ceiling')
        self.weights = {name: term.weight for name, term in self.terms}
        c, model = batch.contract, batch.model
        tracked = c['body_ids']
        self.anchor_index = batch.cfg.commands['motion'].body_names.index('pelvis')
        if int(tracked[self.anchor_index]) != c['root_id']:
            raise RuntimeError('Expected pelvis anchor')
        self.fk = ForwardKinematics(model, torch.tensor(tracked), torch.tensor(c['qadr']),
                                   torch.arange(len(tracked)), device='cpu')
        if self.fk.joint_names != c['joint_names']:
            raise RuntimeError('Reward reference FK joint order mismatch')
        limits = torch.tensor(model.jnt_range[c['joint_ids']], dtype=torch.float32)
        center = limits.mean(-1, keepdim=True)
        soft = center+(limits-center)*c['soft_limit_factor']
        unlimited = ~torch.tensor(model.jnt_limited[c['joint_ids']], dtype=torch.bool)
        soft[unlimited, 0], soft[unlimited, 1] = -torch.inf, torch.inf
        self.soft_limits = soft
        self.returns = torch.zeros(batch.count, dtype=torch.float32)
        self.term_returns = torch.zeros(batch.count, len(self.terms), dtype=torch.float32)
        self.trace = np.zeros((int(batch.limits.max()), batch.count, len(self.terms)+1), dtype=np.float32)
        self.active = None
        self.post = {}

        class CommandView:
            @property
            def yaw_offset_quat_w(view):
                return MotionCommand.yaw_offset_quat_w.fget(view)

            def to_robot_heading(view, vec):
                return MotionCommand.to_robot_heading(view, vec)

        self.CommandView = CommandView
        self._verify_adapter()
        self._write_protocol()

    def tensor(self, values):
        return self.torch.as_tensor(self.np.asarray(values).copy(), dtype=self.torch.float32)

    def reference_state(self, active):
        b, np = self.batch, self.np
        names = ('root_pos_w', 'root_quat_w', 'joint_pos',
                 'root_lin_vel_w', 'root_ang_vel_w', 'joint_vel')
        values = [self.tensor(np.stack([b.motions[i][key][int(b.steps[i])] for i in active])) for key in names]
        return self.fk(*values)

    def begin_tick(self, active, actions):
        b, np, torch = self.batch, self.np, self.torch
        self.active = list(active)
        self.post = {}
        positions, quats, linear, angular = self.reference_state(active)
        cmd = self.CommandView()
        cmd.cfg = b.cfg.commands['motion']
        cmd.body_pos_w, cmd.body_quat_w = positions, quats
        cmd.body_lin_vel_w, cmd.body_ang_vel_w = linear, angular
        cmd.anchor_pos_w, cmd.anchor_quat_w = positions[:, self.anchor_index], quats[:, self.anchor_index]
        root = b.contract['root_id']
        cmd.robot_anchor_pos_w = self.tensor(np.stack([b.datas[i].xpos[root] for i in active]))
        cmd.robot_anchor_quat_w = self.tensor(np.stack([b.datas[i].xquat[root] for i in active]))
        # Source command alignment is cached at the PRE-action forward state.
        # It is not recomputed after the physics step for the position/ori terms.
        self.MotionCommand.update_relative_body_poses(cmd)
        self.command = cmd
        self.actions = self.tensor(actions)
        self.previous_actions = self.tensor(b.last[active])

    def capture_world(self, i):
        """Called after decimation, BEFORE forward and BEFORE action history update."""
        b, np = self.batch, self.np
        data, c = b.datas[i], b.contract
        ids = c['body_ids']
        self.post[i] = {
            'positions': data.xpos[ids].copy(), 'quats': data.xquat[ids].copy(),
            'cvel': data.cvel[ids].copy(), 'com': data.subtree_com[c['root_id']].copy(),
            'joint_pos': data.qpos[c['qadr']].copy(),
        }

    def finish_tick(self, active):
        torch, np, b = self.torch, self.np, self.batch
        if list(active) != self.active or set(self.post) != set(active):
            raise RuntimeError('Reward phase snapshots missing or mismatched')
        command = self.command
        stack = lambda key: self.tensor(np.stack([self.post[i][key] for i in active]))
        command.robot_body_pos_w = stack('positions')
        command.robot_body_quat_w = stack('quats')
        command.robot_anchor_pos_w = command.robot_body_pos_w[:, self.anchor_index]
        command.robot_anchor_quat_w = command.robot_body_quat_w[:, self.anchor_index]
        velocity = self.velocity_from_cvel(command.robot_body_pos_w, stack('com')[:, None, :], stack('cvel'))
        command.robot_body_lin_vel_w, command.robot_body_ang_vel_w = velocity[..., :3], velocity[..., 3:]
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda _: command),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                joint_pos=stack('joint_pos'),
                soft_joint_pos_limits=self.soft_limits[None].expand(len(active), -1, -1)))},
            action_manager=SimpleNamespace(action=self.actions, prev_action=self.previous_actions),
        )
        values = []
        total = torch.zeros(len(active), dtype=torch.float32)
        for name, term in self.terms:
            value = term.func(env, **term.params)
            if value.shape != (len(active),) or not torch.isfinite(value).all().item():
                raise RuntimeError(f'Invalid official reward term: {name}')
            weighted = value*term.weight*b.dt  # Same multiplication order as RewardManager.compute.
            total += weighted
            values.append(weighted)
        weighted_terms = torch.stack(values, -1)
        index = torch.tensor(active, dtype=torch.long)
        self.returns[index] += total
        self.term_returns[index] += weighted_terms
        self.trace[b.ticks, active, 0] = total.numpy()
        self.trace[b.ticks, active, 1:] = weighted_terms.numpy()

    def record(self, i):
        b = self.batch
        valid = b.statuses[i] in ('full_clip_completed', 'failed')
        denominator = int(b.lengths[i])*b.dt*self.positive_weight_sum
        # Use float32 division like the original CUDA evaluator's tensor score.
        score = float((self.returns[i]/denominator).item()) if valid else None
        if score is not None and (not math.isfinite(score) or score > 1.0001):
            raise RuntimeError('Invalid normalized reward ceiling')
        return {'normalized_return': score, 'reward_sum': float(self.returns[i]),
                'reward_normalization_denominator': denominator,
                'reward_score_valid_for_full_protocol': valid,
                'weighted_reward_sums': {name: float(self.term_returns[i,j]) for j,(name,_) in enumerate(self.terms)}}

    def summary(self, records, run_valid):
        eligible = run_valid and all(row['reward_score_valid_for_full_protocol'] for row in records)
        mean = self.torch.tensor([row['normalized_return'] for row in records], dtype=self.torch.float32).mean().item() if eligible else None
        return {'normalized_return': mean, 'mean_normalized_return': mean,
                'reward_note': 'Pinned official reward functions on native CPU snapshots; same local-evaluator normalization, not authors Fig4 scorer.',
                'normalization': 'sum of dt-scaled rewards up to first termination / (full NPZ frames * control_dt * sum of positive reward weights); two clips equally weighted',
                'reward_positive_weight_sum': self.positive_weight_sum,
                'reward_protocol_valid': eligible}

    def _write_protocol(self):
        write_json(self.output/'reward_protocol.json', {
            'terms': {name: {'function': term.func.__module__+'.'+term.func.__name__,
                              'weight': term.weight, 'params': repr(term.params)} for name,term in self.terms},
            'positive_weight_sum': self.positive_weight_sum, 'control_dt': self.batch.dt,
            'source_reward_functions_reused': True,
            'reference': 'Pinned official ForwardKinematics from current motion frame and original NPZ twist',
            'reward_phase': 'after 4 native substeps, before final forward; xpos/xquat/cvel one substep stale, joint_pos post-integration',
            'alignment_phase': 'body position/orientation targets cached at pre-action pose; reference velocity heading uses post-step stale pose, matching MotionCommand',
            'precision': 'float32 reward and return accumulation, same term order as source RewardManager',
            'score_scope': 'local evaluator convention; not a claim of identical authors scorer or bitwise CUDA parity',
        })

    def _verify_adapter(self):
        """Runtime checks using real installed Torch/MuJoCo before scoring."""
        import mujoco
        torch, np, b = self.torch, self.np, self.batch
        # Check the cvel convention against the native API at a real initial state.
        data = b.datas[0]
        ids = b.contract['body_ids']
        pos = self.tensor(data.xpos[ids])[None]
        com = self.tensor(data.subtree_com[b.contract['root_id']])[None,None]
        cvel = self.tensor(data.cvel[ids])[None]
        converted = self.velocity_from_cvel(pos,com,cvel).numpy()[0]
        for j,body in enumerate(ids):
            result = np.empty(6)
            mujoco.mj_objectVelocity(b.model,data,mujoco.mjtObj.mjOBJ_XBODY,int(body),result,0)
            np.testing.assert_allclose(converted[j],np.r_[result[3:],result[:3]],atol=2e-4,rtol=2e-4)
        reference = self.reference_state(list(range(b.count)))
        max_fk_error = 0.
        for i in range(b.count):
            native_ref = b.references[i]
            set_reference(b.model,native_ref,b.contract,b.motions[i],0)
            error = float(np.abs(reference[0][i].numpy()-native_ref.xpos[ids]).max())
            if error > 1e-4:
                raise RuntimeError(f'Reference FK mismatch for {b.rows[i]["name"]}: {error}')
            max_fk_error = max(max_fk_error,error)
        # Analytic reward identity: perfect aligned states, zero action change,
        # joints inside soft limits -> positive ceiling; then raw-action penalty.
        class Perfect:
            cfg = b.cfg.commands['motion']
            def to_robot_heading(self,v): return v
        perfect = Perfect()
        zero_pos = torch.zeros(1,len(ids),3)
        identity = torch.zeros(1,len(ids),4);identity[...,0]=1
        for key in ('body_pos_relative_w','robot_body_pos_w','body_lin_vel_w','robot_body_lin_vel_w',
                    'body_ang_vel_w','robot_body_ang_vel_w'):
            setattr(perfect,key,zero_pos)
        perfect.anchor_pos_w=perfect.robot_anchor_pos_w=torch.zeros(1,3)
        perfect.anchor_quat_w=perfect.robot_anchor_quat_w=identity[:,0]
        perfect.body_quat_relative_w=perfect.robot_body_quat_w=identity
        center = torch.where(torch.isfinite(self.soft_limits).all(-1),self.soft_limits.mean(-1),0.)
        env=SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _:perfect),
            action_manager=SimpleNamespace(action=torch.zeros(1,29),prev_action=torch.zeros(1,29)),
            scene={'robot':SimpleNamespace(data=SimpleNamespace(joint_pos=center[None],soft_joint_pos_limits=self.soft_limits[None]))})
        total = sum(term.func(env,**term.params)*term.weight for _,term in self.terms)
        torch.testing.assert_close(total,torch.tensor([self.positive_weight_sum]),atol=1e-5,rtol=1e-5)
        env.action_manager.action=torch.ones(1,29)
        changed=sum(term.func(env,**term.params)*term.weight for _,term in self.terms)
        torch.testing.assert_close(changed,total+29*self.weights['action_rate_l2'],atol=1e-5,rtol=1e-5)
        write_json(self.output/'reward_adapter_checks.json', {
            'native_body_velocity_convention_checked': True,
            'initial_reference_FK_checked_clips':b.count,'max_abs_reference_position_error':max_fk_error,
            'perfect_tracking_reward_ceiling_checked': True,'raw_action_change_penalty_checked': True,
            'full_gpu_reward_adapter_parity_verified':False,
        })
        print('[REWARD] Official term functions, native velocity convention, reference FK and reward ceiling checks passed.',flush=True)



def preflight(folder):
    if digest(Path(play.__file__))!=PLAY_SCRIPT_SHA:
        raise RuntimeError('play_backflip_all.py differs from the delivered version')
    manifest,checkpoints=play.verify()
    if importlib.metadata.version('mujoco-core')!='4.0.1':
        raise RuntimeError('Expected existing mujoco-core 4.0.1; no environment change was made')
    if not folder.resolve().is_relative_to((ROOT/'logs/backflip_play_all').resolve()):
        raise RuntimeError('Expected a completed timestamped backflip_play_all folder')
    source=play.read(folder/'summary.json')
    plan=play.read(folder/'plan.json')
    if set(source)!=set(ARMS) or plan['checkpoints']!=checkpoints or plan['motions']!=manifest:
        raise RuntimeError('Source Play weights or motions differ from the five verified policies')
    for arm in ARMS:
        if len(source[arm])!=2 or {x['name'] for x in source[arm]}!={x['name'] for x in manifest['clips']}:
            raise RuntimeError('Source Play motion inventory mismatch')
    play.encoder()
    if not Path('/usr/share/glvnd/egl_vendor.d/50_mesa.json').is_file():
        raise RuntimeError('Mesa software-rendering vendor file missing')
    print('[CHECK] E0-E4 weights, CMU motions, source Play and native CPU prerequisites verified.',flush=True)
    return manifest,checkpoints,source


def same_goals_and_batches(actor,batch,out):
    import numpy as np
    import torch
    from supermimic.representations import motion_goal_window,assemble_anchor_window
    max_error=0.
    for motion in batch.motions:
        loader=SimpleNamespace(**{k:torch.from_numpy(motion[k].astype(np.float32)) for k in
                                ('joint_pos','joint_vel','root_pos_w','root_quat_w')},
                               motion_ends=torch.tensor([len(motion['joint_pos'])]))
        for frame in (0,len(motion['joint_pos'])//2,len(motion['joint_pos'])-1):
            q=motion['root_quat_w'][frame]
            idx=np.minimum(frame+np.arange(10)*5,len(motion['joint_pos'])-1)
            _,ori=assemble_anchor_window(torch.zeros(1,3),torch.tensor(q)[None],
                 loader.root_pos_w[torch.tensor(idx)][None],loader.root_quat_w[torch.tensor(idx)][None])
            expected=torch.cat([motion_goal_window(loader,torch.tensor([frame])),ori],-1)
            actual=make_goal(motion,frame,q)
            np.testing.assert_allclose(actual,expected.numpy()[0],atol=3e-5,rtol=2e-5)
            max_error=max(max_error,float(np.abs(actual-expected.numpy()[0]).max()))
    goals=torch.from_numpy(np.stack([make_goal(m,0,d.xquat[batch.contract['root_id']])
        for m,d in zip(batch.motions,batch.datas,strict=True)]))
    history=torch.from_numpy(batch.history)
    with torch.no_grad():
        x=actor(history,goals)
        y=torch.cat([actor(history[i:i+1],goals[i:i+1]) for i in range(batch.count)])
        torch.testing.assert_close(x,y,atol=5e-4,rtol=5e-4)
    write_json(out/'batch_checks.json',dict(goal_max_abs_error=max_error,batch_sizes_checked=[2,1]))


def execute_arm(arm,checkpoint,manifest,source,folder,body_names):
    global BASELINE
    import mujoco
    import numpy as np
    import torch
    BASELINE={r['name']:r for r in source[arm]}
    out=folder/arm
    out.mkdir()
    model,cfg,c=scene_and_contract()
    dt=float(model.opt.timestep)*cfg.decimation
    if not math.isclose(dt,.02,abs_tol=1e-9) or not math.isclose(float(model.opt.timestep),.005,abs_tol=1e-9):
        raise RuntimeError('Expected 50 Hz control and 0.005 s native physics')
    c['all_body_ids']=np.array([model.body('robot/'+name).id for name in body_names],dtype=int)
    rows=manifest['clips']
    for row in rows:
        if digest(Path(row['npz']))!=row['npz_sha256']:raise RuntimeError('Motion changed during evaluation')
    motions=[load_motion(Path(r['npz']),r,c['joint_names'],dt) for r in rows]
    if digest(Path(checkpoint['source']))!=checkpoint['sha256']:raise RuntimeError('Actor changed')
    actor=export_actor(Path(checkpoint['source']),out,motions[0],motions[0]['root_quat_w'][0])
    batch=NativeBatch(model,cfg,c,motions,rows,None,True)
    same_goals_and_batches(actor,batch,out)
    scorer=batch.reward_scorer=NativeRewardScorer(batch,out)
    contract={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in c.items()}
    write_json(out/'contract.json',dict(**contract,control_dt=dt,physics_dt=float(model.opt.timestep),
        decimation=cfg.decimation,history_length=10,obs_dim=93,goal_dim=640,action_dim=29,
        action_preprocessing='default_pos + raw_action*scale, native built-in position actuators',
        observation_noise=False,domain_randomization=False,foot_sliding_friction=1.0))
    mujoco.mj_saveModel(model,str(out/'scene.mjb'),None)
    write_json(out/'body_names.json',body_names)
    if arm=='E0':
        for motion,row in zip(motions,rows,strict=True):
            ref=mujoco.MjData(model)
            all_poses=[]
            for tick in range(row['output_frames']):
                set_reference(model,ref,c,motion,tick)
                all_poses.append(np.concatenate([ref.xpos[c['all_body_ids']],ref.xquat[c['all_body_ids']]],axis=-1))
            np.save(out/(row['name']+'_ref.npy'),np.asarray(all_poses,dtype=np.float32))
    def policy(history,goals):
        with torch.no_grad():
            return actor(torch.from_numpy(history),torch.from_numpy(goals)).detach().cpu().numpy()
    started=time.monotonic()
    while batch.active():
        batch.tick(policy)
        if batch.ticks%250==0 or not batch.active():
            print(f'[NATIVE] {arm} tick={batch.ticks} finished={batch.count-len(batch.active())}/2',flush=True)
    records=batch.records()
    for i,row in enumerate(records):
        steps=row['steps']
        np.savez_compressed(out/(row['name']+'.npz'),poses=np.asarray(batch.pose_trace[i],dtype=np.float32),
            metrics=np.asarray(batch.metric_trace[i],dtype=np.float32),rewards=scorer.trace[:steps,i,0],
            weighted_reward_terms=scorer.trace[:steps,i,1:])
        old=row['source_play']
        print(f"[SIM2SIM] {arm} {row['name']} {steps}/{row['full_clip_steps']} "
              f"return={row['normalized_return']:.5f} body={100*row['error_body_pos']:.2f}cm "
              f"reason={row['termination_reasons']} | Play return={old['normalized_return']:.5f}",flush=True)
    if digest(Path(checkpoint['source']))!=checkpoint['sha256']:raise RuntimeError('Actor changed during evaluation')
    write_json(out/'report.json',dict(arm=arm,checkpoint=checkpoint,clips=records,
        completed_without_failure=sum(r['completed_without_failure'] for r in records),
        physics_backend='native MuJoCo CPU mj_step',policy_backend='TorchScript CPU',
        physics_valid=True,no_auto_reset=True,wall_seconds=time.monotonic()-started,
        scope='MuJoCo-family backend transfer; not a cross-engine or sim-to-real test',
        uncertainty='One rollout per motion. Numerical trajectory and reward-adapter parity with Warp are not guaranteed.'))
    return records


def compare_tables(folder,summary,source):
    rows=[]
    for arm in ARMS:
        for new in summary[arm]:
            old=next(r for r in source[arm] if r['name']==new['name'])
            row=dict(arm=arm,clip=new['name'],play_steps=old['steps'],native_steps=new['steps'],
                full_steps=new['full_clip_steps'],play_end='+'.join(old['termination_reasons']),
                native_end='+'.join(new['termination_reasons']))
            for key in ('normalized_return',*METRICS):
                row['play_'+key]=old[key]
                row['native_'+key]=new[key]
                row['delta_'+key]=new[key]-old[key]
            rows.append(row)
    with (folder/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    write_json(folder/'comparison.json',dict(clips=rows,source_play=str(PLAY_SOURCE),
        normalization='Sum of positive-weight reward ceiling * full clip frames * 0.02s',
        limit='Same source functions. Backend and adapter numerics may differ. No claim of bitwise parity.'))


def build_replay(folder):
    # Reuse the checked Play file format and model geometry, then label the videos as native Sim2Sim.
    data=play.trajectory_data(folder)
    return data


def prepare_play_renderer():
    # These processes start without importing native physics or PyTorch. Mesa selection happens first.
    os.environ.update(CUDA_VISIBLE_DEVICES='',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='true',
        __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json')


def render_native_movie(clip,data,r,dest,binary,preview=False):
    from PIL import Image,ImageDraw
    count=len(data['names'])
    poses=[play.decode(clip['ref'],'<f4').reshape(-1,count,7)]+[
        play.decode(a['poses'],'<f4').reshape(-1,count,7) for a in clip['arms']]
    if len(poses)!=6 or len(poses[0])!=clip['n']:raise ValueError('Wrong clip inventory')
    pelvis=data['names'].index('pelvis')
    v=poses[0][-1,pelvis,:2]-poses[0][0,pelvis,:2]
    angle=math.atan2(v[1],v[0])-.15
    graph=play.curve(clip)
    def frame(k):
        first=r.frame(poses[:4],k,pelvis,angle,palette=play.COLORS[:4])
        second=r.frame(poses[4:],k,pelvis,angle,palette=play.COLORS[4:])
        im=Image.new('RGB',(1440,1080),'#101722')
        d=ImageDraw.Draw(im)
        title='90_19 | RUN-UP BACKFLIP' if '90' in clip['name'] else '85_14 | MULTIPLE BACKFLIPS'
        d.text((15,10),title+' | SIM2SIM / NATIVE MUJOCO CPU',font=play.font(23),fill='#edf4ff')
        d.text((1090,14),f't={k/50:.2f} s | frame {k+1}/{clip["n"]}',font=play.font(17),fill='#c2d1e6')
        for i in range(6):
            x=(i%3)*480;y=55+(i//3)*415
            src=first if i<4 else second
            j=i if i<4 else i-4
            im.paste(src.crop((j*480,0,(j+1)*480,play.H)),(x,y+49))
            d.text((x+12,y+1),play.TITLES[i],font=play.font(19),fill=play.COLORS[i])
            if i:
                a=clip['arms'][i-1]
                idx=min(k,a['steps']-1)
                stopped=a['failed'] and k>=a['steps']-1
                text=('STOP: '+','.join(a['termination_reasons'])) if stopped else f'error {a["cm"][idx]:.2f} cm'
                d.text((x+12,y+26),text,font=play.font(15),fill=play.COLORS[i])
                if stopped:
                    d.rounded_rectangle((x+100,y+200,x+380,y+237),radius=7,fill='#352224')
                    d.text((x+115,y+208),'TRACKING STOPPED',font=play.font(20),fill='#ffb39c')
            d.rectangle((x,y,x+479,y+409),outline='#344257',width=1)
        im.paste(graph,(0,890))
        d=ImageDraw.Draw(im)
        x=60+1340*k/(clip['n']-1)
        d.line((x,920,x,1005),fill='white',width=2)
        d.text((15,1042),'All views share the reference clock. Each camera follows its own pelvis. Ended policies freeze.',font=play.font(16),fill='#b1c3d9')
        return im
    frame(0).save(dest/(clip['name']+'_preview.png'))
    if preview:
        frame(min(clip['n']-1,clip['arms'][0]['steps']+20)).save(dest/(clip['name']+'_termination.png'))
        return
    video=dest/(clip['name']+'_E0_E4_Sim2Sim.mp4')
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


def render_native(folder):
    data=play.read(folder/'replay_data.json')
    if digest(Path(play.__file__))!=PLAY_SCRIPT_SHA:raise RuntimeError('Play renderer changed')
    binary=play.encoder()
    source=play.read(PLAY_SOURCE/'replay_data.json')
    dest=folder/('videos_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir()
    renderer=play.Renderer(data['parts'])
    try:
        for clip in data['clips']:
            render_native_movie(clip,data,renderer,dest,binary)
            compare_movie(clip,source,data,renderer,dest,binary)
    finally:renderer.close()
    write_json(dest/'render_report.json',{'directory':str(dest),'source_play':str(PLAY_SOURCE)})
    print('[VIDEOS]',dest,flush=True)
    print('[WINDOWS CMD]')
    print('scp cx@100.114.139.82:'+str(dest)+'/*.mp4 "%USERPROFILE%\\Downloads"')
    print('explorer "%USERPROFILE%\\Downloads"')


def compare_movie(clip,source,data,renderer,dest,binary):
    import numpy as np
    from PIL import Image,ImageDraw
    if data['names']!=source['names']:raise RuntimeError('Play/native body order mismatch')
    old=next(c for c in source['clips'] if c['name']==clip['name'])
    if old['n']!=clip['n']:raise RuntimeError('Play/native reference length mismatch')
    count=len(data['names'])
    ref=play.decode(clip['ref'],'<f4').reshape(-1,count,7)
    np.testing.assert_allclose(ref,play.decode(old['ref'],'<f4').reshape(-1,count,7),atol=1e-4,rtol=1e-5)
    byid=lambda c:{a['id']:a for a in c['arms']}
    groups=[[byid(c)[a] for a in ARMS] for c in (old,clip)]
    poses=[[play.decode(a['poses'],'<f4').reshape(-1,count,7) for a in group] for group in groups]
    pelvis=data['names'].index('pelvis')
    v=ref[-1,pelvis,:2]-ref[0,pelvis,:2]
    angle=math.atan2(v[1],v[0])-.15
    def frame(k):
        im=Image.new('RGB',(1440,720),'#101722')
        d=ImageDraw.Draw(im)
        name='90_19 | RUN-UP BACKFLIP' if '90' in clip['name'] else '85_14 | MULTIPLE BACKFLIPS'
        d.text((12,8),name+' | PLAY vs SIM2SIM',font=play.font(23),fill='#eef5ff')
        d.text((1150,13),f'{k/50:.2f} s / {(clip["n"]-1)/50:.2f} s',font=play.font(18),fill='#bfd0e8')
        for row in range(2):
            y=50+row*302
            d.text((12,y),'PLAY / MUJOCO WARP GPU' if not row else 'SIM2SIM / NATIVE MUJOCO CPU',font=play.font(17),fill='#b4c8e2')
            a=renderer.frame(poses[row][:4],k,pelvis,angle,palette=play.COLORS[1:5])
            b=renderer.frame(poses[row][4:],k,pelvis,angle,palette=play.COLORS[5:])
            for j,arm in enumerate(ARMS):
                x=j*288
                src=a if j<4 else b
                slot=j if j<4 else j-4
                im.paste(src.crop((slot*480,0,(slot+1)*480,play.H)).resize((288,216)),(x,y+57))
                d.text((x+9,y+28),play.TITLES[j+1],font=play.font(15),fill=play.COLORS[j+1])
                record=groups[row][j]
                idx=min(k,record['steps']-1)
                failed=record['failed'] and k>=record['steps']-1
                status='STOP: '+','.join(record['termination_reasons']) if failed else f'body error {record["cm"][idx]:.2f} cm'
                d.text((x+9,y+273),status,font=play.font(14),fill=play.COLORS[j+1])
                d.rectangle((x,y+24,x+287,y+296),outline='#344458')
        d.text((12,669),'Same reference frame and actor weights | XY-following cameras | terminated policies freeze',font=play.font(17),fill='#b5c7df')
        d.line((18,706,1420,706),fill='#344458',width=4)
        d.line((18,706,18+1402*k/(clip['n']-1),706),fill='#7de5cb',width=4)
        return im
    target=dest/(clip['name']+'_Play_vs_Sim2Sim_E0_E4.mp4')
    partial=target.with_suffix('.partial.mp4')
    command=[binary,'-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1440x720','-r','25','-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','veryfast',
        '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(partial)]
    with (dest/(clip['name']+'_comparison_ffmpeg.log')).open('xb') as log:
        proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        try:
            indices=list(range(0,clip['n'],2))
            if indices[-1]!=clip['n']-1:indices.append(clip['n']-1)
            for i,k in enumerate(indices):
                pixels=frame(k).tobytes()
                proc.stdin.write(pixels)
                if i%100==0:print(f'[COMPARISON VIDEO] {clip["name"]} {i+1}/{len(indices)}',flush=True)
            for _ in range(50):proc.stdin.write(pixels)
            proc.stdin.close()
            if proc.wait():raise RuntimeError('Comparison video encoding failed; inspect its ffmpeg log')
        except BaseException:
            if proc.poll() is None:proc.terminate()
            proc.wait()
            raise
    partial.rename(target)
    print('[MP4]',target,flush=True)


def main():
    global PLAY_SOURCE
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('check','evaluate','render'))
    p.add_argument('--play-folder',type=Path,default=PLAY_SOURCE)
    p.add_argument('--folder',type=Path,help='Existing native output for rendering again')
    args=p.parse_args()
    PLAY_SOURCE=args.play_folder.resolve()
    if args.command=='render':
        if not args.folder or args.folder.resolve().parent!=OUT.resolve():
            p.error('render requires --folder logs/backflip_sim2sim_all/<timestamp>')
        folder=args.folder.resolve()
        plan=play.read(folder/'plan.json')
        PLAY_SOURCE=Path(plan['source_play'])
        prepare_play_renderer()
        return render_native(folder)
    manifest,checkpoints,source=preflight(PLAY_SOURCE)
    if args.command=='check':return 0
    import fcntl
    OUT.mkdir(exist_ok=True,parents=True)
    lock=os.open(OUT,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock)
        raise RuntimeError('Another native comparison is already active; no duplicate started')
    folder=OUT/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(exist_ok=False)
    print('[OUTPUT]',folder,flush=True)
    write_json(folder/'plan.json',dict(source_play=str(PLAY_SOURCE),checkpoints=checkpoints,manifest=manifest,
        source_entrypoint_sha256=digest(Path(__file__)),play_entrypoint_sha256=digest(Path(play.__file__)),
        physical_backend='native MuJoCo CPU mj_step',inference='CPU TorchScript',threads=2,packages=play.package_versions(),
        transfer_scope='MuJoCo-family GPU-to-CPU backend transfer, not cross-engine or sim-to-real'))
    stage='native_evaluation'
    try:
        configure_cpu(folder)
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
        if torch.cuda.is_available():raise RuntimeError('CPU-only configuration did not hide CUDA')
        body_names=play.read(PLAY_SOURCE/'E0/body_names.json')
        source_data=play.read(PLAY_SOURCE/'replay_data.json')
        if source_data['names']!=body_names:raise RuntimeError('Source Play replay body order differs')
        summary={}
        for arm in ARMS:
            print('[START NATIVE]',arm,flush=True)
            summary[arm]=execute_arm(arm,checkpoints[arm],manifest,source,folder,body_names)
            gc.collect()
        write_json(folder/'summary.json',summary)
        compare_tables(folder,summary,source)
        build_replay(folder)
        print('[NATIVE COMPLETE] All five policies tested. Reports saved.',flush=True)
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='true',
            __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json')
        stage='video_export'
        command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'render','--folder',str(folder)]
        subprocess.run(command,cwd=ROOT,env=env,check=True)
        print('[DONE] Native CPU Sim2Sim and Play comparison complete.',flush=True)
    except BaseException as exc:
        if not (folder/'failure.json').exists():
            write_json(folder/'failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc()))
        raise
    finally:
        os.close(lock)


if __name__=='__main__':
    raise SystemExit(main())
