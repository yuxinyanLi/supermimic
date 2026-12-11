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
RUN = ROOT / 'logs/SuperMimic-GenCoord-G1/2026-12-09_13-07-59'
REVISIONS = {
    'supermimic': '5fb92297ab4fe3d86629d9f0c635334791bb0d5f',
    'mjlab_research': '379c55e88b1dec73f93943e524a879b2ebbf45c5',
}
ACTOR_SHA = 'b2ce609eaa47b7672444ecca7e3b23fbf1ab5de31dbb88a8ac81acdedc90299c'
MANIFEST_SHA = 'a9bb4465888a70ac06d9513623574d075b8178a26fc592b982b3a41883bbc03e'
BASELINE = {'dance1_subject1': {'normalized_return': 0.8441617488861084,
                     'steps': 6574,
                     'reference_duration_seconds': 131.48,
                     'error_anchor_pos': 1.446455478668213,
                     'error_anchor_rot': 0.0590316541492939,
                     'error_body_pos': 0.029644079506397247},
 'dance1_subject2': {'normalized_return': 0.7969986796379089,
                     'steps': 6574,
                     'reference_duration_seconds': 131.48,
                     'error_anchor_pos': 1.2678297758102417,
                     'error_anchor_rot': 0.06868285685777664,
                     'error_body_pos': 0.031770605593919754},
 'dance1_subject3': {'normalized_return': 0.879473865032196,
                     'steps': 6574,
                     'reference_duration_seconds': 131.48,
                     'error_anchor_pos': 0.7233270406723022,
                     'error_anchor_rot': 0.04262663796544075,
                     'error_body_pos': 0.027092376723885536},
 'dance2_subject1': {'normalized_return': 0.8229738473892212,
                     'steps': 11284,
                     'reference_duration_seconds': 225.68,
                     'error_anchor_pos': 2.1160967350006104,
                     'error_anchor_rot': 0.07445309311151505,
                     'error_body_pos': 0.03439800813794136},
 'dance2_subject2': {'normalized_return': 0.8128803968429565,
                     'steps': 11284,
                     'reference_duration_seconds': 225.68,
                     'error_anchor_pos': 2.1318728923797607,
                     'error_anchor_rot': 0.056024592369794846,
                     'error_body_pos': 0.031501103192567825},
 'dance2_subject3': {'normalized_return': 0.8877748250961304,
                     'steps': 11284,
                     'reference_duration_seconds': 225.68,
                     'error_anchor_pos': 0.4861890375614166,
                     'error_anchor_rot': 0.040669530630111694,
                     'error_body_pos': 0.026989106088876724},
 'dance2_subject4': {'normalized_return': 0.8153259754180908,
                     'steps': 11284,
                     'reference_duration_seconds': 225.68,
                     'error_anchor_pos': 3.0976977348327637,
                     'error_anchor_rot': 0.05455029383301735,
                     'error_body_pos': 0.03114873357117176},
 'dance2_subject5': {'normalized_return': 0.8537116646766663,
                     'steps': 11284,
                     'reference_duration_seconds': 225.68,
                     'error_anchor_pos': 1.8024780750274658,
                     'error_anchor_rot': 0.051143597811460495,
                     'error_body_pos': 0.0282113216817379},
 'fallAndGetUp1_subject1': {'normalized_return': 0.8519402742385864,
                            'steps': 8411,
                            'reference_duration_seconds': 168.22,
                            'error_anchor_pos': 0.6986883282661438,
                            'error_anchor_rot': 0.06231560930609703,
                            'error_body_pos': 0.03238512575626373},
 'fallAndGetUp1_subject4': {'normalized_return': 0.8366857171058655,
                            'steps': 8411,
                            'reference_duration_seconds': 168.22,
                            'error_anchor_pos': 1.1220661401748657,
                            'error_anchor_rot': 0.06505292654037476,
                            'error_body_pos': 0.03423241153359413},
 'fallAndGetUp1_subject5': {'normalized_return': 0.84880530834198,
                            'steps': 8411,
                            'reference_duration_seconds': 168.22,
                            'error_anchor_pos': 0.529290497303009,
                            'error_anchor_rot': 0.0650145635008812,
                            'error_body_pos': 0.03318491205573082},
 'fallAndGetUp2_subject2': {'normalized_return': 0.8987323641777039,
                            'steps': 8196,
                            'reference_duration_seconds': 163.92000000000002,
                            'error_anchor_pos': 0.1987152397632599,
                            'error_anchor_rot': 0.05796277895569801,
                            'error_body_pos': 0.03335026651620865},
 'fallAndGetUp2_subject3': {'normalized_return': 0.8674649000167847,
                            'steps': 8196,
                            'reference_duration_seconds': 163.92000000000002,
                            'error_anchor_pos': 0.3784729838371277,
                            'error_anchor_rot': 0.06328197568655014,
                            'error_body_pos': 0.04064076021313667},
 'fallAndGetUp3_subject1': {'normalized_return': 0.870256245136261,
                            'steps': 5109,
                            'reference_duration_seconds': 102.18,
                            'error_anchor_pos': 0.6186871528625488,
                            'error_anchor_rot': 0.047115083783864975,
                            'error_body_pos': 0.030110031366348267},
 'fight1_subject2': {'normalized_return': 0.8262494802474976,
                     'steps': 12244,
                     'reference_duration_seconds': 244.88,
                     'error_anchor_pos': 3.7437639236450195,
                     'error_anchor_rot': 0.060948584228754044,
                     'error_body_pos': 0.030517203733325005},
 'fight1_subject3': {'normalized_return': 0.8551599383354187,
                     'steps': 12244,
                     'reference_duration_seconds': 244.88,
                     'error_anchor_pos': 0.549526035785675,
                     'error_anchor_rot': 0.05098378658294678,
                     'error_body_pos': 0.029412297531962395},
 'fight1_subject5': {'normalized_return': 0.8569278120994568,
                     'steps': 12244,
                     'reference_duration_seconds': 244.88,
                     'error_anchor_pos': 0.7724956274032593,
                     'error_anchor_rot': 0.04695352166891098,
                     'error_body_pos': 0.027479486539959908},
 'fightAndSports1_subject1': {'normalized_return': 0.8284303545951843,
                              'steps': 12257,
                              'reference_duration_seconds': 245.14000000000001,
                              'error_anchor_pos': 1.0774229764938354,
                              'error_anchor_rot': 0.061663273721933365,
                              'error_body_pos': 0.033280547708272934},
 'fightAndSports1_subject4': {'normalized_return': 0.8433150053024292,
                              'steps': 12257,
                              'reference_duration_seconds': 245.14000000000001,
                              'error_anchor_pos': 0.8012568354606628,
                              'error_anchor_rot': 0.0547543503344059,
                              'error_body_pos': 0.031293246895074844},
 'jumps1_subject1': {'normalized_return': 0.8334288597106934,
                     'steps': 12222,
                     'reference_duration_seconds': 244.44,
                     'error_anchor_pos': 2.0831146240234375,
                     'error_anchor_rot': 0.05378897115588188,
                     'error_body_pos': 0.031450577080249786},
 'jumps1_subject2': {'normalized_return': 0.8301534652709961,
                     'steps': 12222,
                     'reference_duration_seconds': 244.44,
                     'error_anchor_pos': 1.054388403892517,
                     'error_anchor_rot': 0.06309143453836441,
                     'error_body_pos': 0.03732212632894516},
 'jumps1_subject5': {'normalized_return': 0.8421498537063599,
                     'steps': 12222,
                     'reference_duration_seconds': 244.44,
                     'error_anchor_pos': 1.2289323806762695,
                     'error_anchor_rot': 0.0596901960670948,
                     'error_body_pos': 0.03238561376929283},
 'run1_subject2': {'normalized_return': 0.867279052734375,
                   'steps': 11891,
                   'reference_duration_seconds': 237.82,
                   'error_anchor_pos': 0.6497855186462402,
                   'error_anchor_rot': 0.0419410839676857,
                   'error_body_pos': 0.027305714786052704},
 'run1_subject5': {'normalized_return': 0.836191713809967,
                   'steps': 11891,
                   'reference_duration_seconds': 237.82,
                   'error_anchor_pos': 2.113063097000122,
                   'error_anchor_rot': 0.05439823120832443,
                   'error_body_pos': 0.02912130020558834},
 'run2_subject1': {'normalized_return': 0.8568575978279114,
                   'steps': 12241,
                   'reference_duration_seconds': 244.82,
                   'error_anchor_pos': 0.396575003862381,
                   'error_anchor_rot': 0.04979735612869263,
                   'error_body_pos': 0.030182819813489914},
 'run2_subject4': {'normalized_return': 0.8263956904411316,
                   'steps': 12241,
                   'reference_duration_seconds': 244.82,
                   'error_anchor_pos': 2.522169351577759,
                   'error_anchor_rot': 0.047776028513908386,
                   'error_body_pos': 0.029582569375634193},
 'sprint1_subject2': {'normalized_return': 0.8559333682060242,
                      'steps': 13656,
                      'reference_duration_seconds': 273.12,
                      'error_anchor_pos': 0.6672327518463135,
                      'error_anchor_rot': 0.03758889064192772,
                      'error_body_pos': 0.0251181498169899},
 'sprint1_subject4': {'normalized_return': 0.8366896510124207,
                      'steps': 13656,
                      'reference_duration_seconds': 273.12,
                      'error_anchor_pos': 0.7444688677787781,
                      'error_anchor_rot': 0.04910761117935181,
                      'error_body_pos': 0.029433611780405045},
 'walk1_subject1': {'normalized_return': 0.919018030166626,
                    'steps': 13066,
                    'reference_duration_seconds': 261.32,
                    'error_anchor_pos': 0.316749632358551,
                    'error_anchor_rot': 0.0357925221323967,
                    'error_body_pos': 0.024777652695775032},
 'walk1_subject2': {'normalized_return': 0.905228853225708,
                    'steps': 13066,
                    'reference_duration_seconds': 261.32,
                    'error_anchor_pos': 0.4004634618759155,
                    'error_anchor_rot': 0.03828797489404678,
                    'error_body_pos': 0.022217700257897377},
 'walk1_subject5': {'normalized_return': 0.8926003575325012,
                    'steps': 13066,
                    'reference_duration_seconds': 261.32,
                    'error_anchor_pos': 0.4766218960285187,
                    'error_anchor_rot': 0.05503290519118309,
                    'error_body_pos': 0.022675644606351852},
 'walk2_subject1': {'normalized_return': 0.8612581491470337,
                    'steps': 11909,
                    'reference_duration_seconds': 238.18,
                    'error_anchor_pos': 0.9349192976951599,
                    'error_anchor_rot': 0.04175595939159393,
                    'error_body_pos': 0.02783658169209957},
 'walk2_subject3': {'normalized_return': 0.887584388256073,
                    'steps': 11909,
                    'reference_duration_seconds': 238.18,
                    'error_anchor_pos': 0.6375759840011597,
                    'error_anchor_rot': 0.036687739193439484,
                    'error_body_pos': 0.024951739236712456},
 'walk2_subject4': {'normalized_return': 0.8827512860298157,
                    'steps': 11909,
                    'reference_duration_seconds': 238.18,
                    'error_anchor_pos': 0.8793198466300964,
                    'error_anchor_rot': 0.0320853628218174,
                    'error_body_pos': 0.02259339578449726},
 'walk3_subject1': {'normalized_return': 0.9024253487586975,
                    'steps': 12331,
                    'reference_duration_seconds': 246.62,
                    'error_anchor_pos': 0.32643070816993713,
                    'error_anchor_rot': 0.038982685655355453,
                    'error_body_pos': 0.02916061319410801},
 'walk3_subject2': {'normalized_return': 0.8958004713058472,
                    'steps': 12331,
                    'reference_duration_seconds': 246.62,
                    'error_anchor_pos': 0.4557677209377289,
                    'error_anchor_rot': 0.031099768355488777,
                    'error_body_pos': 0.02145524136722088},
 'walk3_subject3': {'normalized_return': 0.8708333373069763,
                    'steps': 12331,
                    'reference_duration_seconds': 246.62,
                    'error_anchor_pos': 1.059877872467041,
                    'error_anchor_rot': 0.04765663668513298,
                    'error_body_pos': 0.0462784580886364},
 'walk3_subject4': {'normalized_return': 0.8875111937522888,
                    'steps': 12331,
                    'reference_duration_seconds': 246.62,
                    'error_anchor_pos': 1.044446349143982,
                    'error_anchor_rot': 0.039367664605379105,
                    'error_body_pos': 0.024221302941441536},
 'walk3_subject5': {'normalized_return': 0.8726688027381897,
                    'steps': 12331,
                    'reference_duration_seconds': 246.62,
                    'error_anchor_pos': 1.7502851486206055,
                    'error_anchor_rot': 0.041221000254154205,
                    'error_body_pos': 0.025172438472509384},
 'walk4_subject1': {'normalized_return': 0.9007813930511475,
                    'steps': 8196,
                    'reference_duration_seconds': 163.92000000000002,
                    'error_anchor_pos': 0.5167106986045837,
                    'error_anchor_rot': 0.025892989709973335,
                    'error_body_pos': 0.0212005153298378}}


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
