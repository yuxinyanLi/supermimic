"""Pinned SuperMimic policy -> native MuJoCo CPU, with no GPU simulation.

Run `--check` first in the existing server project. A run reconstructs the
official scene on CPU, loads the exact evaluated actor, checks the goal/export
contract, and drives native mujoco.mj_step. It never constructs mjlab's RL env.
This is a backend transfer within the MuJoCo family, not a PhysX comparison.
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

sys.dont_write_bytecode = True
ROOT = Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic')
RUN = ROOT / 'logs/lafan40_retrains/20261211_092634_562598'
REVISIONS = {
    'supermimic': '5fb92297ab4fe3d86629d9f0c635334791bb0d5f',
    'mjlab_research': '379c55e88b1dec73f93943e524a879b2ebbf45c5',
}
ACTOR_SHA = '66916e36eb90603a1f1683c049ac0b406411d300f00a16834c6ec7fd6ebf900a'
MANIFEST_SHA = 'a9bb4465888a70ac06d9513623574d075b8178a26fc592b982b3a41883bbc03e'
BASELINE = {'dance1_subject1': {'normalized_return': 0.8615525960922241,
                     'steps': 6574,
                     'reference_duration_seconds': 131.48,
                     'error_anchor_pos': 1.0636677742004395,
                     'error_anchor_rot': 0.04580220580101013,
                     'error_body_pos': 0.027730729430913925},
 'dance1_subject2': {'normalized_return': 0.8382430076599121,
                     'steps': 6574,
                     'reference_duration_seconds': 131.48,
                     'error_anchor_pos': 0.48419421911239624,
                     'error_anchor_rot': 0.04542427882552147,
                     'error_body_pos': 0.024798087775707245},
 'dance1_subject3': {'normalized_return': 0.9001936912536621,
                     'steps': 6574,
                     'reference_duration_seconds': 131.48,
                     'error_anchor_pos': 0.35577237606048584,
                     'error_anchor_rot': 0.03599027544260025,
                     'error_body_pos': 0.022932736203074455},
 'dance2_subject1': {'normalized_return': 0.8477329015731812,
                     'steps': 11284,
                     'reference_duration_seconds': 225.68,
                     'error_anchor_pos': 1.25169038772583,
                     'error_anchor_rot': 0.05387755110859871,
                     'error_body_pos': 0.028560934588313103},
 'dance2_subject2': {'normalized_return': 0.847795844078064,
                     'steps': 11284,
                     'reference_duration_seconds': 225.68,
                     'error_anchor_pos': 1.3127422332763672,
                     'error_anchor_rot': 0.043443724513053894,
                     'error_body_pos': 0.02559962123632431},
 'dance2_subject3': {'normalized_return': 0.8805668950080872,
                     'steps': 11284,
                     'reference_duration_seconds': 225.68,
                     'error_anchor_pos': 0.7543160319328308,
                     'error_anchor_rot': 0.0327790230512619,
                     'error_body_pos': 0.023029498755931854},
 'dance2_subject4': {'normalized_return': 0.8486264944076538,
                     'steps': 11284,
                     'reference_duration_seconds': 225.68,
                     'error_anchor_pos': 1.2398223876953125,
                     'error_anchor_rot': 0.04159460589289665,
                     'error_body_pos': 0.026097573339939117},
 'dance2_subject5': {'normalized_return': 0.8764824271202087,
                     'steps': 11284,
                     'reference_duration_seconds': 225.68,
                     'error_anchor_pos': 1.4003620147705078,
                     'error_anchor_rot': 0.03768807649612427,
                     'error_body_pos': 0.024226117879152298},
 'fallAndGetUp1_subject1': {'normalized_return': 0.8569057583808899,
                            'steps': 8411,
                            'reference_duration_seconds': 168.22,
                            'error_anchor_pos': 0.5676963925361633,
                            'error_anchor_rot': 0.05794205144047737,
                            'error_body_pos': 0.03104749321937561},
 'fallAndGetUp1_subject4': {'normalized_return': 0.849765956401825,
                            'steps': 8411,
                            'reference_duration_seconds': 168.22,
                            'error_anchor_pos': 0.602751612663269,
                            'error_anchor_rot': 0.05762840434908867,
                            'error_body_pos': 0.03178851306438446},
 'fallAndGetUp1_subject5': {'normalized_return': 0.8644617795944214,
                            'steps': 8411,
                            'reference_duration_seconds': 168.22,
                            'error_anchor_pos': 0.37032532691955566,
                            'error_anchor_rot': 0.054689228534698486,
                            'error_body_pos': 0.029821695759892464},
 'fallAndGetUp2_subject2': {'normalized_return': 0.9045486450195312,
                            'steps': 8196,
                            'reference_duration_seconds': 163.92000000000002,
                            'error_anchor_pos': 0.26336419582366943,
                            'error_anchor_rot': 0.052356887608766556,
                            'error_body_pos': 0.03096875548362732},
 'fallAndGetUp2_subject3': {'normalized_return': 0.9163832664489746,
                            'steps': 8196,
                            'reference_duration_seconds': 163.92000000000002,
                            'error_anchor_pos': 0.1653011441230774,
                            'error_anchor_rot': 0.058630481362342834,
                            'error_body_pos': 0.03507054224610329},
 'fallAndGetUp3_subject1': {'normalized_return': 0.8911088109016418,
                            'steps': 5109,
                            'reference_duration_seconds': 102.18,
                            'error_anchor_pos': 0.2976604402065277,
                            'error_anchor_rot': 0.0455545037984848,
                            'error_body_pos': 0.0291714109480381},
 'fight1_subject2': {'normalized_return': 0.851060152053833,
                     'steps': 12244,
                     'reference_duration_seconds': 244.88,
                     'error_anchor_pos': 0.9528148770332336,
                     'error_anchor_rot': 0.05330303683876991,
                     'error_body_pos': 0.026751164346933365},
 'fight1_subject3': {'normalized_return': 0.8609152436256409,
                     'steps': 12244,
                     'reference_duration_seconds': 244.88,
                     'error_anchor_pos': 1.15005362033844,
                     'error_anchor_rot': 0.04097316041588783,
                     'error_body_pos': 0.02574923075735569},
 'fight1_subject5': {'normalized_return': 0.8879784345626831,
                     'steps': 12244,
                     'reference_duration_seconds': 244.88,
                     'error_anchor_pos': 0.43671756982803345,
                     'error_anchor_rot': 0.04091700538992882,
                     'error_body_pos': 0.023820191621780396},
 'fightAndSports1_subject1': {'normalized_return': 0.8473224639892578,
                              'steps': 12257,
                              'reference_duration_seconds': 245.14000000000001,
                              'error_anchor_pos': 1.6889657974243164,
                              'error_anchor_rot': 0.045838937163352966,
                              'error_body_pos': 0.028026487678289413},
 'fightAndSports1_subject4': {'normalized_return': 0.8685346245765686,
                              'steps': 12257,
                              'reference_duration_seconds': 245.14000000000001,
                              'error_anchor_pos': 0.8420794010162354,
                              'error_anchor_rot': 0.04491494968533516,
                              'error_body_pos': 0.02472635731101036},
 'jumps1_subject1': {'normalized_return': 0.86365807056427,
                     'steps': 12222,
                     'reference_duration_seconds': 244.44,
                     'error_anchor_pos': 0.5807221531867981,
                     'error_anchor_rot': 0.041249386966228485,
                     'error_body_pos': 0.02801894210278988},
 'jumps1_subject2': {'normalized_return': 0.8837522268295288,
                     'steps': 12222,
                     'reference_duration_seconds': 244.44,
                     'error_anchor_pos': 0.3344806134700775,
                     'error_anchor_rot': 0.05041631683707237,
                     'error_body_pos': 0.029632121324539185},
 'jumps1_subject5': {'normalized_return': 0.8579534888267517,
                     'steps': 12222,
                     'reference_duration_seconds': 244.44,
                     'error_anchor_pos': 1.1820663213729858,
                     'error_anchor_rot': 0.04483683407306671,
                     'error_body_pos': 0.02700084075331688},
 'run1_subject2': {'normalized_return': 0.8589863181114197,
                   'steps': 11891,
                   'reference_duration_seconds': 237.82,
                   'error_anchor_pos': 0.7164469957351685,
                   'error_anchor_rot': 0.03863632306456566,
                   'error_body_pos': 0.0264255553483963},
 'run1_subject5': {'normalized_return': 0.8540473580360413,
                   'steps': 11891,
                   'reference_duration_seconds': 237.82,
                   'error_anchor_pos': 0.71534663438797,
                   'error_anchor_rot': 0.04831533879041672,
                   'error_body_pos': 0.02776232175529003},
 'run2_subject1': {'normalized_return': 0.8535177111625671,
                   'steps': 12241,
                   'reference_duration_seconds': 244.82,
                   'error_anchor_pos': 0.8308234214782715,
                   'error_anchor_rot': 0.04361980780959129,
                   'error_body_pos': 0.028607051819562912},
 'run2_subject4': {'normalized_return': 0.8522610068321228,
                   'steps': 12241,
                   'reference_duration_seconds': 244.82,
                   'error_anchor_pos': 0.554902195930481,
                   'error_anchor_rot': 0.04238876327872276,
                   'error_body_pos': 0.028906192630529404},
 'sprint1_subject2': {'normalized_return': 0.880388081073761,
                      'steps': 13656,
                      'reference_duration_seconds': 273.12,
                      'error_anchor_pos': 0.5624222755432129,
                      'error_anchor_rot': 0.03825903311371803,
                      'error_body_pos': 0.025505125522613525},
 'sprint1_subject4': {'normalized_return': 0.8461230993270874,
                      'steps': 13656,
                      'reference_duration_seconds': 273.12,
                      'error_anchor_pos': 0.6761341094970703,
                      'error_anchor_rot': 0.04390311241149902,
                      'error_body_pos': 0.028681699186563492},
 'walk1_subject1': {'normalized_return': 0.8995805978775024,
                    'steps': 13066,
                    'reference_duration_seconds': 261.32,
                    'error_anchor_pos': 0.4848230481147766,
                    'error_anchor_rot': 0.03233219310641289,
                    'error_body_pos': 0.022174738347530365},
 'walk1_subject2': {'normalized_return': 0.9160056114196777,
                    'steps': 13066,
                    'reference_duration_seconds': 261.32,
                    'error_anchor_pos': 0.7380529046058655,
                    'error_anchor_rot': 0.03265602886676788,
                    'error_body_pos': 0.021031687036156654},
 'walk1_subject5': {'normalized_return': 0.8930113315582275,
                    'steps': 13066,
                    'reference_duration_seconds': 261.32,
                    'error_anchor_pos': 0.9625065326690674,
                    'error_anchor_rot': 0.049120038747787476,
                    'error_body_pos': 0.022877458482980728},
 'walk2_subject1': {'normalized_return': 0.9033909440040588,
                    'steps': 11909,
                    'reference_duration_seconds': 238.18,
                    'error_anchor_pos': 0.3797912299633026,
                    'error_anchor_rot': 0.03725384548306465,
                    'error_body_pos': 0.024519970640540123},
 'walk2_subject3': {'normalized_return': 0.9144270420074463,
                    'steps': 11909,
                    'reference_duration_seconds': 238.18,
                    'error_anchor_pos': 0.32416677474975586,
                    'error_anchor_rot': 0.03211383894085884,
                    'error_body_pos': 0.02241107076406479},
 'walk2_subject4': {'normalized_return': 0.9252302050590515,
                    'steps': 11909,
                    'reference_duration_seconds': 238.18,
                    'error_anchor_pos': 0.2638614773750305,
                    'error_anchor_rot': 0.028089094907045364,
                    'error_body_pos': 0.019113576039671898},
 'walk3_subject1': {'normalized_return': 0.9066157341003418,
                    'steps': 12331,
                    'reference_duration_seconds': 246.62,
                    'error_anchor_pos': 0.34376928210258484,
                    'error_anchor_rot': 0.033728163689374924,
                    'error_body_pos': 0.02562795951962471},
 'walk3_subject2': {'normalized_return': 0.9038071632385254,
                    'steps': 12331,
                    'reference_duration_seconds': 246.62,
                    'error_anchor_pos': 0.4600464701652527,
                    'error_anchor_rot': 0.029468797147274017,
                    'error_body_pos': 0.020074618980288506},
 'walk3_subject3': {'normalized_return': 0.8695603013038635,
                    'steps': 12331,
                    'reference_duration_seconds': 246.62,
                    'error_anchor_pos': 0.8444210290908813,
                    'error_anchor_rot': 0.04461713507771492,
                    'error_body_pos': 0.04615112766623497},
 'walk3_subject4': {'normalized_return': 0.923081636428833,
                    'steps': 12331,
                    'reference_duration_seconds': 246.62,
                    'error_anchor_pos': 0.29237282276153564,
                    'error_anchor_rot': 0.029649922624230385,
                    'error_body_pos': 0.02031160704791546},
 'walk3_subject5': {'normalized_return': 0.8833135962486267,
                    'steps': 12331,
                    'reference_duration_seconds': 246.62,
                    'error_anchor_pos': 1.1433664560317993,
                    'error_anchor_rot': 0.03414245694875717,
                    'error_body_pos': 0.01920538768172264},
 'walk4_subject1': {'normalized_return': 0.9529557228088379,
                    'steps': 8196,
                    'reference_duration_seconds': 163.92000000000002,
                    'error_anchor_pos': 0.17505577206611633,
                    'error_anchor_rot': 0.02221403270959854,
                    'error_body_pos': 0.019474800676107407}}


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def preflight(clip):
    """Standard library only: no model imports, file writes, or GPU calls."""
    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError(f'Run this script from {ROOT}')
    if Path(sys.prefix).resolve() != (ROOT / '.venv').resolve() or sys.prefix == sys.base_prefix:
        raise RuntimeError('Use the existing project .venv/bin/python')
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError('This pinned project requires its existing Python 3.13')
    for name, revision in REVISIONS.items():
        repo = ROOT if name == 'supermimic' else ROOT.parent / name
        head = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        if head != revision:
            raise RuntimeError(f'{name}: expected {revision}, found {head}')
        subprocess.run(['git', '-C', str(repo), 'diff', '--exit-code', '--quiet', 'HEAD', '--'], check=True)
    actor = RUN / 'actor.pt'
    if digest(actor) != ACTOR_SHA:
        raise RuntimeError('actor.pt differs from the evaluated checkpoint; stop and identify the correct weight')
    data_root = ROOT / 'data/lafan1_g1_full40'
    manifest_path = data_root / 'manifest.json'
    if digest(manifest_path) != MANIFEST_SHA:
        raise RuntimeError('Dataset manifest differs from the evaluated manifest')
    manifest = json.loads(manifest_path.read_text())
    rows = manifest['clips']
    if len(rows) != 40 or len({row['name'] for row in rows}) != 40:
        raise RuntimeError('Expected 40 distinct motions')
    for row in rows:
        path = (data_root / row['npz']).resolve()
        if not path.is_relative_to(data_root.resolve()) or digest(path) != row['npz_sha256']:
            raise RuntimeError(f'Motion file differs from the manifest: {row["name"]}')
    selected = next((row for row in rows if row['name'] == clip), None)
    if selected is None:
        raise RuntimeError(f'Unknown clip: {clip}')
    versions = {}
    for name in ('torch', 'numpy', 'mujoco-core', 'mujoco-warp', 'rsl-rl-lib', 'viser', 'mjviser'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    if not versions['torch'] or not versions['numpy']:
        raise RuntimeError('Existing torch/numpy package metadata is missing; no packages were installed')
    if versions['mujoco-core'] != '4.0.1':
        raise RuntimeError('Expected the evaluated native mujoco-core 4.0.1; no environment changes were made')
    print(f'[CHECK] source revisions, evaluated actor SHA256, and all 40 motion hashes match', flush=True)
    print(f'[CHECK] clip={clip}; frames={selected["output_frames"]}; target=native MuJoCo CPU', flush=True)
    print(f'[CHECK] packages={json.dumps(versions)}', flush=True)
    return selected, versions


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


def snapshot(source, destination, expected):
    before = source.stat()
    if time.time() - before.st_mtime < 5:
        raise RuntimeError(f'File was just written: {source}')
    with source.open('rb') as inp, destination.open('xb') as out:
        shutil.copyfileobj(inp, out)
    after = source.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError(f'Input changed during copying: {source}')
    if digest(destination) != expected:
        raise RuntimeError(f'Snapshot hash mismatch: {source}')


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

    wrapper = MotionActor(actor).eval()
    history = torch.zeros(1, 10, 93)
    goal = torch.from_numpy(make_goal(motion, 0, initial_quat))[None]
    exported = torch.jit.trace(wrapper, (history, goal), check_trace=True)
    torch.jit.save(exported, str(output / 'policy_cpu.ts'))
    exported = torch.jit.load(str(output / 'policy_cpu.ts'), map_location='cpu').eval()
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
        reference = actor(build_actor_obs_td({'motion': official_goal}, history))
        deployed = exported(history, official_goal)
        torch.testing.assert_close(deployed, reference, atol=2e-5, rtol=2e-5)
        max_action_error = max(max_action_error, float((deployed-reference).abs().max()))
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
            'error_body_pos': float(np.linalg.norm(aligned-data.xpos[bodies], axis=-1).mean())}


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


def start_viewer(model, data, port):
    import socket
    import threading
    import viser
    from mjviser import ViserMujocoScene
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))
    server = viser.ViserServer(host='127.0.0.1', port=port, label='SuperMimic native MuJoCo CPU')
    if server.get_port() != port:
        server.stop()
        raise RuntimeError('Viewer port became busy; no other process was changed')
    scene = ViserMujocoScene(server, model, 1)
    scene.update_from_mjdata(data)
    play, stop = threading.Event(), threading.Event()
    button = server.gui.add_button('Play / Pause')
    end = server.gui.add_button('Stop and save')
    @button.on_click
    def toggle(_):
        play.clear() if play.is_set() else play.set()
    @end.on_click
    def finish(_):
        stop.set()
    server.gui.add_markdown('Native MuJoCo CPU physics and the evaluated policy. Starts paused. This first viewer shows the controlled robot; tracking errors are saved separately.')
    print(f'[VIEWER] Forward port {port} in VS Code, open http://127.0.0.1:{port}, then click Play / Pause.', flush=True)
    return server, scene, play, stop


def execute(args, row, versions, output):
    import numpy as np
    import torch
    import mujoco
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    model, cfg, contract = scene_and_contract()
    original_iterations = int(model.opt.iterations)
    if args.iterations is not None:
        model.opt.iterations = args.iterations
    dt = float(model.opt.timestep) * cfg.decimation
    if not math.isclose(dt, 0.02, abs_tol=1e-10) or cfg.decimation != 4:
        raise RuntimeError('Expected 0.005-second physics and decimation 4')
    motion = load_motion(output / 'motion.npz', row, contract['joint_names'], dt)
    data, reference = mujoco.MjData(model), mujoco.MjData(model)
    set_reference(model, data, contract, motion, 0, clamp_initial=True)
    mujoco.mj_saveModel(model, str(output / 'scene.mjb'), None)
    length = len(motion['joint_pos'])
    requested = length if args.full else min(length, max(1, math.floor(args.seconds/dt+1e-8)))
    contract_record = {key: value.tolist() if isinstance(value, np.ndarray) else value
                       for key, value in contract.items()}
    write_json(output / 'contract.json', {
        **contract_record, 'obs_dim': 93, 'history_length': 10, 'goal_dim': 640,
        'goal_frames': 10, 'goal_frame_stride': 5, 'action_dim': 29,
        'quaternion_order': 'wxyz', 'history_order': 'oldest to newest, frame-major',
        'raw_action_clipping': False, 'control_dt': dt, 'physics_dt': float(model.opt.timestep),
        'decimation': cfg.decimation, 'original_iterations': original_iterations,
        'iterations': int(model.opt.iterations), 'ls_iterations': int(model.opt.ls_iterations),
        'foot_sliding_friction': 1.0, 'source_event_noise_DR': 'disabled as in evaluated report',
    })
    with torch.inference_mode():
        actor = export_actor(output / 'actor.pt', output, motion, data.xquat[contract['root_id']])
    last = np.zeros(29, dtype=np.float32)
    sensor = observe(data, contract, last)
    history = np.repeat(sensor[None], 10, axis=0)
    qpos_trace, actions_trace, metric_trace = [], [], []
    warning_baseline = np.array([int(w.number) for w in data.warning])
    if warning_baseline.any():
        raise RuntimeError(f'Native initialization emitted physics warnings: {warning_baseline.tolist()}')
    steps = substeps = solver_at_limit = max_ncon = 0
    status, reasons = 'running', []
    viewer = None
    started = time.monotonic()
    if args.viewer:
        viewer = start_viewer(model, data, args.port)
    print(f'[RUN] {args.clip}: {requested}/{length} control steps; native mj_step; CPU inference, 2 threads.', flush=True)
    try:
        for frame in range(requested):
            if viewer:
                server, view_scene, play, stop = viewer
                while not play.is_set() and not stop.is_set():
                    time.sleep(0.05)
                if stop.is_set():
                    status = 'user_stopped'
                    break
            tick_start = time.monotonic()
            set_reference(model, reference, contract, motion, frame)
            metrics = errors(data, reference, contract)
            goal = make_goal(motion, frame, data.xquat[contract['root_id']])
            with torch.inference_mode():
                action = actor(torch.from_numpy(history)[None], torch.from_numpy(goal)[None])[0].numpy().copy()
            if action.shape != (29,) or not np.isfinite(action).all():
                raise RuntimeError('Actor produced invalid actions')
            qpos_trace.append(data.qpos.copy())
            actions_trace.append(action)
            metric_trace.append([metrics[k] for k in ('error_anchor_pos', 'error_anchor_rot', 'error_body_pos')])
            # Native position actuators already contain kp/kd and force limits.
            data.ctrl[contract['ctrl_ids']] = action * contract['scale'] + contract['default_pos']
            for _ in range(cfg.decimation):
                previous_time = float(data.time)
                mujoco.mj_step(model, data)
                substeps += 1
                if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                        or not np.isfinite(data.qacc).all()):
                    raise RuntimeError('Non-finite native physics state')
                if not math.isclose(float(data.time)-previous_time, model.opt.timestep, abs_tol=1e-8):
                    raise RuntimeError('Native physics reset or failed to advance time')
                now = np.array([int(w.number) for w in data.warning])
                if np.any(now > warning_baseline):
                    raise RuntimeError(f'Native MuJoCo warning counters increased: {(now-warning_baseline).tolist()}')
                max_ncon = max(max_ncon, int(data.ncon))
                niter = np.asarray(data.solver_niter)
                solver_at_limit += int(niter.size > 0 and niter.max() >= model.opt.iterations)
            steps += 1
            # Match pinned env timing: failure checks before the final forward(),
            # on pre-integration derived state and the current reference frame.
            reasons = failure_reasons(data, reference, contract, cfg)
            if reasons:
                status = 'failed'
            elif steps == length:
                status = 'full_clip_completed'
            mujoco.mj_forward(model, data)
            if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                    or not np.isfinite(data.sensordata).all()):
                raise RuntimeError('Non-finite state or sensor output after native forward')
            after_forward = np.array([int(w.number) for w in data.warning])
            if np.any(after_forward > warning_baseline):
                raise RuntimeError(f'Native forward emitted physics warnings: {after_forward.tolist()}')
            last = action
            sensor = observe(data, contract, last)
            history = np.concatenate([history[1:], sensor[None]], axis=0)
            if viewer:
                view_scene.update_from_mjdata(data)
                time.sleep(max(0., dt - (time.monotonic()-tick_start)))
            if steps == 1 or steps % 250 == 0 or reasons or steps == requested:
                print(f'[STEP] {steps}/{requested}; t={steps*dt:.2f}s; anchor={metrics["error_anchor_pos"]:.4f}m; body={metrics["error_body_pos"]:.4f}m; {status}', flush=True)
            if reasons:
                break
    except KeyboardInterrupt:
        status = 'interrupted'
    finally:
        if viewer:
            viewer[0].stop()
        # Preserve useful traces even if native physics aborted. Only normal
        # return below creates report.json; exceptions create error.json in main.
        np.savez_compressed(output / 'trajectory.npz',
                            qpos=np.asarray(qpos_trace), actions=np.asarray(actions_trace),
                            errors=np.asarray(metric_trace), terminal_qpos=data.qpos.copy(),
                            control_dt=np.array(dt))
    averages = np.mean(metric_trace, axis=0).tolist() if metric_trace else [None]*3
    if status == 'running':
        status = 'segment_completed'
    baseline = BASELINE.get(args.clip)
    report = {
        'status': status, 'clip': args.clip, 'checkpoint_sha256': ACTOR_SHA,
        'dataset_manifest_sha256': MANIFEST_SHA, 'motion_sha256': row['npz_sha256'],
        'source_backend': 'MuJoCo Warp 4.0.1 GPU', 'target_backend': 'native MuJoCo 4.0.1 CPU mj_step',
        'comparison_scope': 'same MuJoCo family/model; different simulation backend; CPU FP32 policy',
        'revisions': REVISIONS, 'packages': versions, 'seed': 0,
        'steps': steps, 'requested_steps': requested, 'full_clip_steps': length,
        'completion_fraction_of_full_clip': steps/length,
        'tracked_duration_seconds': steps*dt, 'full_clip_duration_seconds': length*dt,
        'completed_without_failure': status == 'full_clip_completed',
        'termination_reasons': reasons or (['motion_end'] if status == 'full_clip_completed' else []),
        **dict(zip(('error_anchor_pos', 'error_anchor_rot', 'error_body_pos'), averages)),
        'metrics_timing': 'pre-action state, same as uploaded evaluator; per-step means',
        'native_physics': {'substeps': substeps, 'max_contacts': max_ncon,
                           'solver_substeps_at_iteration_limit': solver_at_limit,
                           'iterations': int(model.opt.iterations), 'ls_iterations': int(model.opt.ls_iterations),
                           'warning_counts': [int(w.number) for w in data.warning]},
        'source_full_clip_baseline': baseline,
        'baseline_comparison': 'Descriptive only for a short segment; compare full-clip means only after --full.',
        'normalized_return': None,
        'reward_note': 'This first standalone backend test does not implement the training reward scorer.',
        'remaining_validation': 'GPU-vs-CPU observation/action parity at identical states; robustness; full40 transfer.',
        'wall_seconds': time.monotonic()-started,
    }
    write_json(output / 'report.json', report)
    print(f'[RESULT] {status}; {steps}/{length} full-clip steps; mean anchor={averages[0]}; mean body={averages[2]}', flush=True)
    print(f'[REPORT] {output / "report.json"}', flush=True)
    if status == 'failed':
        print('[NEXT] Preserve the failure report; diagnose input/physics differences before retraining.', flush=True)
        return 2
    return 0 if status in ('segment_completed', 'full_clip_completed') else 130


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Read-only standard-library preflight; no simulator imports')
    parser.add_argument('--clip', default='walk1_subject1')
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument('--seconds', type=float, default=20.0)
    duration.add_argument('--full', action='store_true')
    parser.add_argument('--viewer', action='store_true', help='Optional localhost Viser viewer, initially paused')
    parser.add_argument('--port', type=int, default=18083)
    parser.add_argument('--iterations', type=int, help='Optional isolated solver-sensitivity run; default retains 10')
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be finite and positive')
    if args.iterations is not None and args.iterations < 1:
        parser.error('--iterations must be positive')
    if not 1024 <= args.port <= 65535:
        parser.error('--port must be 1024..65535')
    row, versions = preflight(args.clip)
    if args.check:
        print('[CHECK] PASS. No simulation started and no output directory was created.', flush=True)
        return 0
    output = ROOT / 'logs/lafan40_sim2sim' / f'{args.clip}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output.mkdir(parents=True, exist_ok=False)
    print(f'[OUTPUT] {output}', flush=True)
    try:
        configure_cpu(output)
        snapshot(RUN / 'actor.pt', output / 'actor.pt', ACTOR_SHA)
        snapshot(ROOT / 'data/lafan1_g1_full40' / row['npz'], output / 'motion.npz', row['npz_sha256'])
        return execute(args, row, versions, output)
    except BaseException as error:
        write_json(output / 'error.json', {'error': repr(error), 'traceback': traceback.format_exc(),
                                         'clip': args.clip, 'checkpoint_sha256': ACTOR_SHA})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
