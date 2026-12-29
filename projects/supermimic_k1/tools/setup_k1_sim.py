#!/usr/bin/env python3
"""Freeze the audited GMR K1 model and run CPU-only PD diagnostics.

This is stage 1 of a SuperMimic K1 port, not a training or hardware controller.
Only the new --project directory is written. No downloads or installations.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

SOURCE_ROOT = Path('/mnt/data/GMR_Motion_Pipeline_full_lyxy')
DEFAULT_PROJECT = Path('/mnt/data/code_lyxy2/projects/supermimic_k1')
MODEL_HASH = 'ca24d9c2d11ec0c30827eaa7cd2183f60ff83c6aeca94659f7c482588b329303'
JOINTS = (
    'AAHead_yaw', 'Head_pitch',
    'ALeft_Shoulder_Pitch', 'Left_Shoulder_Roll', 'Left_Elbow_Pitch', 'Left_Elbow_Yaw',
    'ARight_Shoulder_Pitch', 'Right_Shoulder_Roll', 'Right_Elbow_Pitch', 'Right_Elbow_Yaw',
    'Left_Hip_Pitch', 'Left_Hip_Roll', 'Left_Hip_Yaw', 'Left_Knee_Pitch', 'Left_Ankle_Pitch', 'Left_Ankle_Roll',
    'Right_Hip_Pitch', 'Right_Hip_Roll', 'Right_Hip_Yaw', 'Right_Knee_Pitch', 'Right_Ankle_Pitch', 'Right_Ankle_Roll',
)
OFFICIAL_PD_SOURCE = {
    'url': 'https://github.com/BoosterRobotics/booster_deploy/blob/main/booster_deploy/robots/k1.py',
    'git_blob_sha': 'fac69dd04d376a050f015baf284863e5f4e8ac39',
    'note': 'Initial simulation gains referenced by semantic joint correspondence. '
            'The upstream robot asset differs from this GMR model; hardware compatibility is NOT established.',
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: dict) -> None:
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def make_config() -> dict:
    home = {name: 0.0 for name in JOINTS}
    home.update({'Left_Shoulder_Roll': -1.3, 'Right_Shoulder_Roll': 1.3})
    for side in ('Left', 'Right'):
        home.update({f'{side}_Hip_Pitch': -0.12, f'{side}_Knee_Pitch': 0.24,
                     f'{side}_Ankle_Pitch': -0.12})
    kp, kd = {}, {}
    for index, name in enumerate(JOINTS):
        kp[name] = 4.0 if index < 10 else (30.0 if 'Ankle' in name else 80.0)
        kd[name] = 1.0 if index < 10 else 2.0
    return {
        'stage': 'model snapshot and CPU control diagnostics only',
        'robot': 'Booster K1 / GMR K1_serial variant',
        'model': 'models/booster_k1/K1_serial.xml',
        'joint_names': list(JOINTS), 'root_body_name': 'Trunk',
        'foot_body_names': ['left_foot_link', 'right_foot_link'],
        'hand_body_names': ['left_hand_link', 'right_hand_link'],
        'home_joint_pos': home, 'kp': kp, 'kd': kd,
        'pd_parameter_source': OFFICIAL_PD_SOURCE,
        'physics_dt': 0.002, 'proposed_policy_dt': 0.02,
        'proposed_decimation': 10,
        'actor_proprio_layout': ['gravity_direction(3)', 'base_ang_vel(3)',
                                 'joint_pos_rel(22)', 'joint_vel(22)', 'previous_action(22)'],
        'proposed_proprio_dim': 72,
        'limits': ['No K1 SuperMimic task or training has been created yet.',
                   'No motion reference has been generated yet.',
                   'PD and force limits are simulation settings, not a hardware calibration.',
                   'A 2-second stance diagnostic does not establish robust balance or motion tracking.'],
    }


def source_files(root: Path) -> list[tuple[Path, Path]]:
    asset_dir = root / 'third_party/GMR/assets/booster_k1'
    xml_path = asset_dir / 'K1_serial.xml'
    if digest(xml_path) != MODEL_HASH:
        raise RuntimeError('K1 source model changed since the user audit; no project was created.')
    tree = ET.parse(xml_path).getroot()
    if tree.findall('include'):
        raise RuntimeError('Unexpected XML includes; inspect them before preparing a snapshot.')
    compiler = tree.find('compiler')
    meshdir = compiler.get('meshdir', '') if compiler is not None else ''
    files = [(xml_path, Path('models/booster_k1/K1_serial.xml'))]
    for mesh in tree.findall('./asset/mesh'):
        relative = Path(meshdir) / mesh.attrib['file']
        source = (asset_dir / relative).resolve()
        if not source.is_relative_to(asset_dir.resolve()):
            raise RuntimeError(f'Unexpected external mesh path: {relative}')
        files.append((source, Path('models/booster_k1') / relative))
    for label, relative in (
        ('pipeline', 'configs/retargeting/smplx_to_k1.json'),
        ('gmr_upstream', 'third_party/GMR/general_motion_retargeting/ik_configs/smplx_to_k1.json'),
    ):
        source = root / relative
        config = json.loads(source.read_text())
        if config.get('robot_root_name') != 'Trunk':
            raise RuntimeError(f'Unexpected root in {source}')
        files.append((source, Path(f'configs/smplx_to_k1_{label}.json')))
    for source, _ in files:
        if not source.is_file():
            raise FileNotFoundError(source)
    return files


def prepare(project: Path, source_root: Path) -> None:
    if project.exists():
        raise FileExistsError(f'{project} already exists; use check to inspect it. Nothing overwritten.')
    files = source_files(source_root)
    # All source validation precedes writes. mkdir(exist_ok=False) protects existing work.
    project.parent.mkdir(parents=True, exist_ok=True)
    project.mkdir(exist_ok=False)
    records = []
    for source, relative in files:
        destination = project / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        original_hash = digest(source)
        with destination.open('xb') as out:
            out.write(source.read_bytes())
        if digest(destination) != original_hash:
            raise RuntimeError(f'Snapshot verification failed for {source}')
        records.append({'source': str(source), 'snapshot': str(relative), 'sha256': original_hash})
    (project / 'tools').mkdir()
    shutil.copyfile(Path(__file__).resolve(), project / 'tools/setup_k1_sim.py')
    write_json(project / 'source_manifest.json', {
        'created_at': datetime.now().astimezone().isoformat(),
        'source_model_sha256': MODEL_HASH, 'files': records,
        'scope': 'Independent simulation baseline using the existing GMR asset.',
    })
    write_json(project / 'k1_sim_config.json', make_config())
    print(f'[PREPARED] {project}', flush=True)
    print(f'[SNAPSHOT] {len(files)} model, mesh and retarget-config files verified.', flush=True)


def pd_effort(np, desired, position, velocity, kp, kd, lower, upper):
    return np.clip(kp * (desired - position) - kd * velocity, lower, upper)


def check(project: Path, seconds: float) -> int:
    import mujoco
    import numpy as np

    manifest = json.loads((project / 'source_manifest.json').read_text())
    for record in manifest['files']:
        path = (project / record['snapshot']).resolve()
        if not path.is_relative_to(project.resolve()) or digest(path) != record['sha256']:
            raise RuntimeError(f'Snapshot mismatch: {path}')
    cfg = json.loads((project / 'k1_sim_config.json').read_text())
    model = mujoco.MjModel.from_xml_path(str(project / cfg['model']))
    model.opt.timestep = cfg['physics_dt']
    if (model.nq, model.nv, model.nu) != (29, 28, 22):
        raise RuntimeError('Unexpected K1 dimensions.')
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if names != list(JOINTS):
        raise RuntimeError('Joint order differs from the audited model.')
    actuator_names = [model.actuator(i).name for i in range(model.nu)]
    if actuator_names != list(JOINTS):
        raise RuntimeError('Actuator order differs from the audited model.')
    if not np.all(model.actuator_trnid[:, 0] == np.arange(1, 23)):
        raise RuntimeError('Actuator-to-joint mapping differs from the audit.')
    if not np.all(model.actuator_trntype == int(mujoco.mjtTrn.mjTRN_JOINT)):
        raise RuntimeError('Expected direct joint transmission.')
    if not np.allclose(model.actuator_gear[:, 0], 1):
        raise RuntimeError('Non-unit motor gear requires an explicit torque conversion.')
    if not np.allclose(model.actuator_gainprm[:, 0], 1) or not np.allclose(model.actuator_biasprm, 0):
        raise RuntimeError('Expected unit-gain, zero-bias motors for the explicit PD effort controller.')
    if not np.all(model.actuator_forcelimited):
        raise RuntimeError('Every actuator must have a declared force limit.')

    qadr, vadr = model.jnt_qposadr[1:].copy(), model.jnt_dofadr[1:].copy()
    home = np.array([cfg['home_joint_pos'][n] for n in JOINTS])
    kp = np.array([cfg['kp'][n] for n in JOINTS])
    kd = np.array([cfg['kd'][n] for n in JOINTS])
    if not np.all(np.isfinite([home, kp, kd])) or np.any(kp <= 0) or np.any(kd < 0):
        raise RuntimeError('Invalid PD configuration.')
    if np.any(home < model.jnt_range[1:, 0]) or np.any(home > model.jnt_range[1:, 1]):
        raise RuntimeError('Initial joint pose violates the audited joint limits.')
    lower, upper = model.actuator_forcerange.T.copy()
    limited = model.actuator_ctrllimited.astype(bool)
    lower[limited] = np.maximum(lower[limited], model.actuator_ctrlrange[limited, 0])
    upper[limited] = np.minimum(upper[limited], model.actuator_ctrlrange[limited, 1])
    if np.any(lower > upper):
        raise RuntimeError('Actuator control and force limits have no common range.')

    def initial_data(clearance):
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        data.qpos[qadr] = home
        mujoco.mj_forward(model, data)
        bottoms = []
        for name in cfg['foot_body_names']:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise RuntimeError(f'Missing foot body: {name}')
            for gid in range(model.ngeom):
                if model.geom_bodyid[gid] != bid or model.geom_type[gid] != int(mujoco.mjtGeom.mjGEOM_BOX):
                    continue
                if not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                    continue
                rotation = data.geom_xmat[gid].reshape(3, 3)
                bottoms.append(float(data.geom_xpos[gid, 2] - np.abs(rotation[2]).dot(model.geom_size[gid])))
        if len(bottoms) < 2:
            raise RuntimeError('Expected collidable box soles on both feet.')
        data.qpos[2] += clearance - min(bottoms)
        mujoco.mj_forward(model, data)
        return data

    def rollout(root_locked):
        data = initial_data(0.30 if root_locked else 0.003)
        root_pose = data.qpos[:7].copy()
        start_height = float(data.qpos[2])
        samples, reason, saturated, finite = [], 'duration_complete', 0, True
        steps = max(1, math.ceil(seconds / model.opt.timestep))
        for step in range(steps):
            if root_locked:
                # Diagnostic only: reset floating base every physics step.
                # This is NOT a physical standing or balance test.
                data.qpos[:7] = root_pose
                data.qvel[:6] = 0
                mujoco.mj_forward(model, data)
            command = pd_effort(np, home, data.qpos[qadr], data.qvel[vadr], kp, kd, lower, upper)
            saturated += int(np.any((command <= lower + 1e-8) | (command >= upper - 1e-8)))
            data.ctrl[:] = command
            mujoco.mj_step(model, data)
            numerical_warning = any(
                data.warning[int(warning)].number > 0
                for warning in (
                    mujoco.mjtWarning.mjWARN_BADQPOS,
                    mujoco.mjtWarning.mjWARN_BADQVEL,
                    mujoco.mjtWarning.mjWARN_BADQACC,
                    mujoco.mjtWarning.mjWARN_BADCTRL,
                )
            )
            if numerical_warning:
                finite, reason = False, 'mujoco_numerical_warning'
                break
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                finite, reason = False, 'non_finite_state'
                break
            samples.append(float(np.mean((home - data.qpos[qadr]) ** 2)))
            root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg['root_body_name'])
            mujoco.mj_forward(model, data)
            up_z = float(data.xmat[root_id].reshape(3, 3)[2, 2])
            if not root_locked and (float(data.qpos[2]) < start_height * 0.55 or up_z < 0.5):
                reason = 'height_or_tilt_threshold'
                break
        tail = samples[len(samples) // 2:]
        return {'mode': 'root_reset_each_step_joint_diagnostic' if root_locked else 'free_base_stance_diagnostic',
                'elapsed_sim_seconds': float(data.time), 'reason': reason, 'finite': finite,
                'joint_rmse_last_half_rad': math.sqrt(sum(tail) / len(tail)) if tail else None,
                'start_root_height_m': start_height, 'end_root_height_m': float(data.qpos[2]),
                'saturated_step_fraction': saturated / (step + 1)}

    results = [rollout(True), rollout(False)]
    report = {'stage': 1, 'mujoco_version': mujoco.__version__,
              'model_sha256': MODEL_HASH, 'model_mass_kg': float(model.body_mass.sum()),
              'physics_dt': float(model.opt.timestep), 'requested_seconds_per_check': seconds,
              'joint_names': list(JOINTS), 'results': results,
              'basic_interface_passed': all(r['finite'] for r in results),
              'short_stance_completed': results[1]['reason'] == 'duration_complete',
              'balance_or_training_validated': False,
              'note': 'CPU diagnostics only. No GPU, policy, learning, motion tracking or hardware validation.'}
    folder = project / 'diagnostics'
    folder.mkdir(exist_ok=True)
    destination = folder / (datetime.now().strftime('cpu_%Y%m%d_%H%M%S_%f') + '.json')
    write_json(destination, report)
    for result in results:
        print('[CPU]', json.dumps(result, ensure_ascii=False), flush=True)
    print('[REPORT]', destination, flush=True)
    print('[INTERFACE]', 'PASS' if report['basic_interface_passed'] else 'FAIL', flush=True)
    print('[STANCE]', 'short diagnostic completed' if report['short_stance_completed'] else 'requires review; no training started', flush=True)
    print('[NEXT] K1 task adaptation and motion preparation remain to be implemented.', flush=True)
    return 0 if report['basic_interface_passed'] else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'check'])
    parser.add_argument('--project', type=Path, default=DEFAULT_PROJECT)
    parser.add_argument('--source-root', type=Path, default=SOURCE_ROOT)
    parser.add_argument('--seconds', type=float, default=2.0)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 10:
        parser.error('--seconds must be positive and at most 10.')
    if args.project.is_symlink():
        raise RuntimeError('The project root must not be a symlink.')
    project, source = args.project.resolve(), args.source_root.resolve()
    if project == source or project.is_relative_to(source) or source.is_relative_to(project):
        raise RuntimeError('Source and project directories must be separate.')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if args.command == 'prepare':
        prepare(project, source)
    return check(project, args.seconds)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
