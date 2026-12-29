#!/usr/bin/env python3
"""Pinned K1 CPU MuJoCo diagnostic with side-by-side video and contact forces.

Physics/inference use CPU. Default rendering uses CPU OSMesa; --gl egl uses
an idle physical GPU 1 (never GPU 3). No installation or source modification.
The original K1 ground is retained; terrain equivalence is NOT established.
This is a nominal, reference-initialized diagnostic, not a success-rate test.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
PROJECT = Path('/mnt/data/code_lyxy2/projects/supermimic_k1')
RUNS = {'partial': 'backflip_train_20261222_191529_647391', 'scratch': 'backflip_train_20261222_194620_470143'}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def ffmpeg_path():
    found = shutil.which('ffmpeg')
    if not found and importlib.util.find_spec('imageio_ffmpeg'):
        import imageio_ffmpeg
        found = imageio_ffmpeg.get_ffmpeg_exe()
    require(found, 'No existing ffmpeg/imageio_ffmpeg. Nothing installed; report this message.')
    result = subprocess.run([found, '-hide_banner', '-encoders'], capture_output=True, text=True)
    require(result.returncode == 0 and 'libx264' in result.stdout,
            'The existing ffmpeg lacks libx264; no installation performed.')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True, choices=('partial', 'scratch'))
    parser.add_argument('--gl', choices=('osmesa', 'egl'), default='osmesa')
    parser.add_argument('--clip', choices=('both', '90_19_v16', '85_14_v11'), default='both')
    parser.add_argument('--contact-threshold', type=float, default=1.0,
                        help='Solved normal contact force threshold in N; diagnostic only.')
    args = parser.parse_args()
    require(args.contact_threshold >= 0, 'Contact threshold must be nonnegative.')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['WANDB_MODE'] = 'offline'
    encoder = ffmpeg_path()
    require(importlib.util.find_spec('PIL') is not None,
            'Existing Pillow is missing; nothing installed. Report this message.')

    run = PROJECT / 'runs' / RUNS[args.group]
    checkpoint = run / 'checkpoints/raw_000050000'
    experiment = json.loads((run / 'experiment.json').read_text())
    for variable, folder in {
        'XDG_CACHE_HOME': 'xdg', 'WARP_CACHE_PATH': 'warp',
        'TORCHINDUCTOR_CACHE_DIR': 'torchinductor',
        'WANDB_CACHE_DIR': 'wandb', 'WANDB_CONFIG_DIR': 'wandb_config',
        'WANDB_DATA_DIR': 'wandb_data', 'TMPDIR': 'tmp',
    }.items():
        path = PROJECT / 'cache' / folder
        require(path.is_dir(), f'Existing cache missing: {path}')
        os.environ[variable] = str(path)

    entry_name = 'k1_backflip_transfer_v11.py' if args.group == 'partial' else 'k1_backflip_scratch_v11.py'
    entry = runpy.run_path(str(PROJECT / 'tools' / entry_name))
    hardware = {'mode': 'CPU-only control audit; no renderer, no GPU used'}
    workspace, gmr, baseline = entry['WORKSPACE'], entry['GMR'], entry['BASELINE']
    contract = experiment['contract']
    require(entry['contract'](PROJECT, workspace, gmr, baseline,
                             contract['init_mode'], contract['seed']) == contract,
            'Training source/config contract differs; stop without changing it.')
    base, saved, references, cfg = entry['preflight'](PROJECT, workspace, gmr, baseline)

    import numpy as np
    import torch
    import mujoco
    from PIL import Image, ImageDraw
    from mjlab.tasks.tracking.mdp.commands import MotionLoader
    from supermimic.representations import (
        create_representation, motion_goal_window, motion_anchor_window,
        assemble_anchor_window,
    )
    from supermimic.runners.supermimic_runner import build_actor
    from supermimic.tasks.task_spec import build_actor_obs_td

    torch.set_num_threads(4)
    torch.manual_seed(experiment['seed'])
    rcfg = entry['runner_config'](experiment['seed'], experiment['raw_steps_budget'], False)
    actual, expected = json.loads(json.dumps(asdict(rcfg))), dict(experiment['runner_cfg'])
    actual.pop('run_name', None)
    expected.pop('run_name', None)
    require(actual == expected, 'Actor configuration differs from training.')
    require(rcfg.actor_obs == 'proprio' and rcfg.representation == 'gencoord',
            'Only the reviewed proprio/gencoord layout is supported.')
    names = saved['joint_names']
    home = np.array([saved['home_joint_pos'][n] for n in names])
    scale = np.array([cfg.actions['joint_pos'].scale[re.escape(n)] for n in names])
    require(cfg.actions['joint_pos'].clip is None, 'Unexpected action clipping.')
    entity = cfg.scene.entities['robot'].build()
    compiled = entity.compile()
    require(list(entity.joint_names) == names, 'Entity joint order differs.')

    tree = base['xml_tree'](PROJECT)
    for section in list(tree.findall('sensor')):
        tree.remove(section)
    sensor = ET.SubElement(tree, 'sensor')
    ET.SubElement(sensor, 'gyro', name='sim2sim_gyro', site='imu')
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
    for m in (model, compiled):
        require((m.nq, m.nv, m.nu, m.na) == (29, 28, 22, 0), 'Unexpected model dimensions.')
        require([m.joint(i).name for i in range(1, m.njnt)] == names, 'Joint order differs.')

    def actuator_map(m):
        mapping = {}
        for i in range(m.nu):
            require(int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT),
                    'Non-joint actuator found.')
            name = m.joint(int(m.actuator_trnid[i, 0])).name
            require(name not in mapping, 'Multiple actuators per joint.')
            mapping[name] = i
        require(set(mapping) == set(names), 'Actuator inventory differs.')
        return mapping

    dst, src = actuator_map(model), actuator_map(compiled)
    fields = ('actuator_dyntype', 'actuator_gaintype', 'actuator_biastype',
              'actuator_dynprm', 'actuator_gainprm', 'actuator_biasprm',
              'actuator_gear', 'actuator_ctrllimited', 'actuator_ctrlrange',
              'actuator_forcelimited', 'actuator_forcerange')
    for name in names:
        for field in fields:
            getattr(model, field)[dst[name]] = getattr(compiled, field)[src[name]]
    for field in ('dof_damping', 'dof_armature', 'dof_frictionloss',
                  'jnt_stiffness', 'jnt_limited', 'jnt_range',
                  'jnt_actfrclimited', 'jnt_actfrcrange'):
        if hasattr(model, field) and hasattr(compiled, field):
            getattr(model, field)[:] = getattr(compiled, field)
    opt = cfg.sim.mujoco
    for field in ('timestep', 'impratio', 'iterations', 'tolerance',
                  'ls_iterations', 'ls_tolerance', 'ccd_iterations', 'gravity'):
        setattr(model.opt, field, getattr(opt, field))
    require((opt.integrator, opt.cone, opt.jacobian, opt.solver) ==
            ('implicitfast', 'pyramidal', 'auto', 'newton'), 'Unexpected solver settings.')
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_AUTO
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    require(not opt.disableflags and not opt.enableflags, 'Unexpected physics flags.')
    model.opt.disableflags = model.opt.enableflags = 0
    dt = model.opt.timestep * cfg.decimation
    require(abs(dt - .02) < 1e-10, 'Control rate must be 50 Hz.')

    qadr = np.array([model.joint(n).qposadr[0] for n in names])
    vadr = np.array([model.joint(n).dofadr[0] for n in names])
    aids = np.array([dst[n] for n in names])
    trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'Trunk')
    feet = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in saved['foot_body_names']}
    require(trunk >= 0 and -1 not in feet, 'Missing trunk or foot.')
    rep = create_representation('gencoord', 57, 22, dt, cfg.decimation,
                                torch.tensor(home, dtype=torch.float32), 'proprio')
    actor = build_actor(rcfg, SimpleNamespace(representation=rep, num_goals=530,
                                             num_actions=22), 'cpu')
    actor.load_state_dict(torch.load(checkpoint / 'actor.pt', map_location='cpu',
                                    weights_only=True), strict=True)
    actor.eval()
    actor.set_slot_mix({'motion': 1.0})

    def tensor(x):
        return torch.as_tensor(np.array(x, copy=True), dtype=torch.float32)

    def set_reference(data, motion, k):
        data.qpos[:3] = motion.root_pos_w[k].numpy()
        data.qpos[3:7] = motion.root_quat_w[k].numpy()
        data.qpos[qadr] = motion.joint_pos[k].numpy()
        data.qvel[:3] = motion.root_lin_vel_w[k].numpy()
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
        data.qvel[3:6] = rotation.reshape(3, 3).T @ motion.root_ang_vel_w[k].numpy()
        data.qvel[vadr] = motion.joint_vel[k].numpy()
        data.ctrl[aids] = home
        mujoco.mj_forward(model, data)

    # Control-feasibility audit: CPU policy + CPU MuJoCo, no viewer/renderer/video.
    renderer = None
    camera = None
    output = PROJECT / 'diagnostics' / ('control_audit_' + args.group + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    metadata = {
        'training_run': str(run), 'group': args.group,
        'checkpoint': str(checkpoint), 'physics': 'CPU MuJoCo',
        'rendering': None, 'control_dt': dt, 'video_fps': None,
        'contact_normal_force_threshold_N': args.contact_threshold,
        'observation_noise': False, 'domain_randomization': False,
        'automatic_resets': 0, 'initialization': 'reference frame 0 pose and velocities',
        'ground': 'original K1 XML, not fully aligned with training terrain',
        'limits': 'One nominal rollout per clip; not success-rate validation. Control/torque audit only; no weights updated.',
        'script_sha256': entry['sha'](__file__),
        'actor_sha256': entry['sha'](checkpoint / 'actor.pt'),
        'training_contract': contract,
    }
    (output / 'test_config.json').write_text(json.dumps(metadata, indent=2))
    print('[OUTPUT]', output, flush=True)
    # Numeric actuator geometry for interpreting control feasibility.
    force_limit = np.maximum(np.abs(model.actuator_forcerange[aids, 0]),
                             np.abs(model.actuator_forcerange[aids, 1])).astype(np.float64)
    ctrl_low = model.actuator_ctrlrange[aids, 0].astype(np.float64)
    ctrl_high = model.actuator_ctrlrange[aids, 1].astype(np.float64)
    joint_range_by_name = np.array([
        model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in names
    ], dtype=np.float64)
    jnt_low = joint_range_by_name[:, 0]
    jnt_high = joint_range_by_name[:, 1]
    (output / 'control_audit_model.json').write_text(json.dumps({
        'note': 'Read-only CPU rollout; no weights are changed. Torque from MuJoCo data.actuator_force.',
        'joint_names': list(names),
        'home_joint_pos': home.tolist(),
        'action_scale': scale.tolist(),
        'actuator_forcelimited': model.actuator_forcelimited[aids].astype(int).tolist(),
        'actuator_forcerange': model.actuator_forcerange[aids].tolist(),
        'actuator_ctrllimited': model.actuator_ctrllimited[aids].astype(int).tolist(),
        'actuator_ctrlrange': model.actuator_ctrlrange[aids].tolist(),
        'joint_range': joint_range_by_name.tolist(),
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[MODEL_LIMITS] force_limit=' + np.array2string(force_limit, precision=1, threshold=200), flush=True)
    print('[MODEL_LIMITS] ctrlrange=' + np.array2string(np.stack([ctrl_low, ctrl_high], axis=1), precision=2, threshold=200), flush=True)
    print('[MODEL_LIMITS] jnt_range=' + np.array2string(np.stack([jnt_low, jnt_high], axis=1), precision=2, threshold=200), flush=True)

    results = []
    try:
        for row in references:
            if args.clip != 'both' and args.clip != row['label']:
                continue
            label = row['label']
            motion = MotionLoader(row['path'], SimpleNamespace(joint_names=names), device='cpu')
            data, ref = mujoco.MjData(model), mujoco.MjData(model)
            set_reference(data, motion, 0)
            set_reference(ref, motion, 0)
            require(np.allclose(data.xpos[trunk], data.qpos[:3], atol=1e-6),
                    'Root link and free-joint origins differ.')
            total = motion.time_step_total
            errors, heights, history = [], [], None
            previous = np.zeros(22, dtype=np.float32)
            contact_summary = {}
            nonfoot_steps = completed = frames_written = 0
            status = 'reference_horizon_completed'
            csvfile = (output / f'{label}_contacts.csv').open('x', newline='')
            writer = csv.writer(csvfile)
            writer.writerow(['time_s', 'body', 'ground_geom', 'peak_normal_force_N',
                             'normal_impulse_Ns', 'foot'])
            control_trace = {k: [] for k in ('action_raw', 'ctrl_target_q', 'qpos', 'qvel',
                                              'actuator_force', 'peak_abs_actuator_force')}
            control_rows = []
            print('[START]', label, 'frames=', total, flush=True)
            try:
                with torch.inference_mode():
                    for t in range(total - 1):
                        times = torch.tensor([t], dtype=torch.long)
                        content = motion_goal_window(motion, times)
                        tp, tq = motion_anchor_window(motion, times)
                        _, ori = assemble_anchor_window(
                            tensor(data.xpos[trunk]).unsqueeze(0),
                            tensor(data.xquat[trunk]).unsqueeze(0), tp, tq)
                        goal = torch.cat([content, ori], dim=-1)
                        gravity = data.xmat[trunk].reshape(3, 3).T @ np.array([0., 0., -1.])
                        obs = tensor(np.concatenate([
                            gravity, data.sensor('sim2sim_gyro').data,
                            data.qpos[qadr] - home, data.qvel[vadr], previous,
                        ])).unsqueeze(0)
                        require(obs.shape == (1, 72) and goal.shape == (1, 500), 'Input layout differs.')
                        history = (obs.unsqueeze(1).repeat(1, actor.history_length, 1)
                                   if history is None else torch.cat([history[:, 1:], obs.unsqueeze(1)], 1))
                        action = actor(build_actor_obs_td({'motion': goal}, history))
                        previous = action[0].cpu().numpy().copy()
                        if not np.isfinite(previous).all():
                            status = 'nonfinite_action'
                            break
                        target_q = home + scale * previous
                        data.ctrl[aids] = target_q
                        contacts = {}
                        bad_names = set()
                        bad_numeric = False
                        for _ in range(cfg.decimation):
                            mujoco.mj_step(model, data)
                            if (not np.isfinite(data.qpos).all() or
                                    not np.isfinite(data.qvel).all() or any(w.number for w in data.warning)):
                                status, bad_numeric = 'numerical_failure_or_warning', True
                                break
                            if _ == 0:
                                step_peak_force = np.zeros(len(aids), dtype=np.float64)
                            step_peak_force = np.maximum(
                                step_peak_force,
                                np.abs(np.asarray(data.actuator_force[aids], dtype=np.float64)))
                            # Contact force belongs to this solved physics substep.
                            for cindex in range(data.ncon):
                                c = data.contact[cindex]
                                b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
                                if c.efc_address < 0 or (b1 == 0) == (b2 == 0):
                                    continue
                                body = b2 if b1 == 0 else b1
                                ground = int(c.geom1 if b1 == 0 else c.geom2)
                                force = np.zeros(6)
                                mujoco.mj_contactForce(model, data, cindex, force)
                                normal = float(force[0])
                                if normal <= args.contact_threshold:
                                    continue
                                key = (body, ground)
                                value = contacts.setdefault(key, [0., 0.])
                                value[0] = max(value[0], normal)
                                value[1] += normal * model.opt.timestep
                                if body not in feet:
                                    bad_names.add(model.body(body).name or f'body_{body}')
                        completed += 1
                        if bad_numeric:
                            break
                        # Refresh kinematics/sensors at the integrated state for the next policy call.
                        mujoco.mj_forward(model, data)
                        nonfoot_steps += bool(bad_names)
                        for (body, ground), (peak, impulse) in contacts.items():
                            bname = model.body(body).name or f'body_{body}'
                            gname = model.geom(ground).name or f'geom_{ground}'
                            writer.writerow([(t+1)*dt, bname, gname, peak, impulse, body in feet])
                            s = contact_summary.setdefault(bname, {'loaded_control_steps': 0,
                                'peak_normal_force_N': 0., 'normal_impulse_Ns': 0., 'foot': body in feet})
                            # Deduplicate control-step counts below when multiple ground geoms touch.
                            s['peak_normal_force_N'] = max(s['peak_normal_force_N'], peak)
                            s['normal_impulse_Ns'] += impulse
                        for body in {key[0] for key in contacts}:
                            bname = model.body(body).name or f'body_{body}'
                            contact_summary[bname]['loaded_control_steps'] += 1
                        k = t + 1
                        set_reference(ref, motion, k)
                        pos_error = np.linalg.norm(data.xpos[trunk] - ref.xpos[trunk])
                        dot = abs(float(np.dot(data.xquat[trunk], ref.xquat[trunk])))
                        ori_error = 2*np.arccos(np.clip(dot, 0., 1.))
                        joint_mse = np.mean((data.qpos[qadr] - ref.qpos[qadr])**2)
                        errors.append([pos_error, ori_error, joint_mse])
                        heights.append(float(data.xpos[trunk, 2]))
                        # Control/torque tracking instrumentation (no rendering, no weight changes).
                        q_now = np.asarray(data.qpos[qadr], dtype=np.float64)
                        qvel_now = np.asarray(data.qvel[vadr], dtype=np.float64)
                        ref_joints = motion.joint_pos[k].numpy().astype(np.float64)
                        ref_joint_vel = motion.joint_vel[k].numpy().astype(np.float64)
                        force_now = np.asarray(data.actuator_force[aids], dtype=np.float64)
                        peak_force = np.maximum(np.abs(force_now), step_peak_force)
                        force_util = peak_force / np.maximum(force_limit, 1e-12)
                        over_ctrl = np.maximum(ctrl_low - target_q, 0.0) + np.maximum(target_q - ctrl_high, 0.0)
                        over_joint = np.maximum(jnt_low - q_now, 0.0) + np.maximum(q_now - jnt_high, 0.0)
                        control_rows.append([
                            float(k * dt),
                            float(np.sqrt(np.mean(previous.astype(np.float64)**2))),
                            float(np.max(np.abs(previous))),
                            float(over_ctrl.max()),
                            float(over_ctrl.mean()),
                            float(force_util.max()),
                            float(np.sqrt(np.mean(force_util**2))),
                            float(np.mean(force_util >= 0.99)),
                            float(over_joint.max()),
                            float(over_joint.mean()),
                            float(np.sqrt(np.mean((target_q - ref_joints)**2))),
                            float(np.sqrt(np.mean((qvel_now - ref_joint_vel)**2))),
                        ])
                        for key, arr in (('action_raw', previous), ('ctrl_target_q', target_q),
                                         ('qpos', q_now), ('qvel', qvel_now),
                                         ('actuator_force', force_now), ('peak_abs_actuator_force', peak_force)):
                            control_trace[key].append(np.asarray(arr, dtype=np.float32).copy())
                        if k % 100 == 0:
                            print(f'[PROGRESS] {label} {k}/{total-1}', flush=True)
            finally:
                csvfile.close()
                np.savez_compressed(output / f'{label}_control_trace.npz',
                                    **{key: np.asarray(value, dtype=np.float32) for key, value in control_trace.items()})
                if control_rows:
                    np.savetxt(output / f'{label}_control_summary.csv', np.asarray(control_rows),
                               delimiter=',', comments='',
                               header=('time_s,action_rms,action_maxabs,target_over_ctrlrange_max_rad,'
                                       'target_over_ctrlrange_absmean,torque_peak_util,torque_rms_util,'
                                       'torque_fraction_over_0p99,joint_limit_overshoot_max_rad,'
                                       'joint_limit_overshoot_absmean,target_vs_ref_joint_rmse,'
                                       'qvel_vs_ref_joint_rmse'))
            result = {'motion': label, 'status': status, 'control_steps': completed,
                      'expected_control_steps': total-1, 'automatic_resets': 0,
                      'contact_threshold_N': args.contact_threshold,
                      'force_confirmed_nonfoot_control_step_fraction': nonfoot_steps/max(1, len(errors)),
                      'minimum_trunk_height_m': min(heights) if heights else None,
                      'video_frames': 0, 'video': None,
                      'contacts_by_body': contact_summary,
                      'success_verified': False}
            if errors:
                e = np.asarray(errors)
                sample_times = np.arange(1, len(e) + 1) * dt
                trajectory = output / f'{label}_tracking.csv'
                np.savetxt(trajectory, np.column_stack((sample_times, e, heights)),
                           delimiter=',', comments='',
                           header='time_s,root_position_error_m,root_orientation_error_rad,joint_mse_rad2,trunk_height_m')
                result['tracking_csv'] = str(trajectory)
                result['evaluated_control_steps'] = len(e)
                result['reference_horizon_completed'] = (
                    status == 'reference_horizon_completed' and len(e) == total - 1)
                result['max_root_position_error_m'] = float(e[:, 0].max())
                result['max_root_orientation_error_deg'] = float(np.rad2deg(e[:, 1].max()))
                result['window_metrics'] = {}
                for window, start, end in (
                    ('0_10s', 0., 10.), ('10_18s', 10., 18.),
                    ('18_19s', 18., 19.), ('19_22s', 19., 22.),
                    ('22s_end', 22., float('inf')),
                ):
                    mask = (sample_times >= start) & (sample_times < end)
                    if not mask.any():
                        continue
                    segment = e[mask]
                    result['window_metrics'][window] = {
                        'samples': int(mask.sum()),
                        'mean_root_position_error_m': float(segment[:, 0].mean()),
                        'mean_root_orientation_error_deg': float(np.rad2deg(segment[:, 1].mean())),
                        'joint_rmse_rad': float(np.sqrt(segment[:, 2].mean())),
                    }
                with (output / f'{label}_contacts.csv').open(newline='') as contact_file:
                    first_contact = next((float(r['time_s']) for r in csv.DictReader(contact_file)
                                          if r['foot'] == 'False'), None)
                result['first_force_confirmed_nonfoot_contact_s'] = first_contact
                result.update(mean_root_position_error_m=float(e[:, 0].mean()),
                              mean_root_orientation_error_deg=float(np.rad2deg(e[:, 1].mean())),
                              joint_rmse_rad=float(np.sqrt(e[:, 2].mean())),
                              final_trunk_height_m=heights[-1])
            (output / f'{label}_summary.json').write_text(json.dumps(result, indent=2))
            results.append(result)
            print('[RESULT]', json.dumps(result), flush=True)
    finally:
        if renderer is not None:
            renderer.close()
    require(not torch.cuda.is_initialized(), 'Unexpected CUDA use for policy/physics.')
    (output / 'summary.json').write_text(json.dumps(results, indent=2))
    print('[DONE]', output, flush=True)
    print('Send both MP4 files and summary.json for review. Completion is not proof of a successful flip.')


if __name__ == '__main__':
    main()
