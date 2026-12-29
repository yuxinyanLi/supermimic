#!/usr/bin/env python3
"""Independent K1 task adapter for the pinned SuperMimic/mjlab workspace.

prepare/check are CPU-only. smoke/train explicitly require an unoccupied GPU.
The bootstrap reference is synthetic standing, not retargeted human motion.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
PROJECT = Path('/mnt/data/code_lyxy2/projects/supermimic_k1')
WORKSPACE = Path('/mnt/data/code_lyxy2/supermimic_ws')
MODEL_HASH = 'ca24d9c2d11ec0c30827eaa7cd2183f60ff83c6aeca94659f7c482588b329303'
TASK = 'SuperMimic-GenCoord-K1'
REVISIONS = {'supermimic': '5fb92297ab4fe3d86629d9f0c635334791bb0d5f',
             'mjlab_research': '379c55e88b1dec73f93943e524a879b2ebbf45c5'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def report(project, label, value):
    folder = project / 'diagnostics'
    folder.mkdir(exist_ok=True)
    path = folder / f'{label}_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
    save_json(path, value)
    print('[REPORT]', path, flush=True)


def settings(project):
    project = project.resolve()
    cfg = json.loads((project / 'k1_sim_config.json').read_text())
    manifest = json.loads((project / 'source_manifest.json').read_text())
    for row in manifest['files']:
        path = (project / row['snapshot']).resolve()
        if not path.is_relative_to(project) or sha(path) != row['sha256']:
            raise RuntimeError(f'Snapshot mismatch: {path}')
    if sha(project / cfg['model']) != MODEL_HASH:
        raise RuntimeError('Unexpected model version.')
    if len(cfg['joint_names']) != 22 or len(set(cfg['joint_names'])) != 22:
        raise RuntimeError('Expected 22 distinct joints.')
    return cfg


def activate_sources(workspace):
    for name, revision in REVISIONS.items():
        root = workspace / name
        current = subprocess.check_output(
            ['git', '--no-optional-locks', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
        if current != revision:
            raise RuntimeError(f'{name} version differs from the audited baseline: {current}')
        sys.path.insert(0, str(root / 'src'))
    import inspect
    import mjlab
    import supermimic
    for name, module in [('supermimic', supermimic), ('mjlab_research', mjlab)]:
        if not Path(inspect.getfile(module)).resolve().is_relative_to((workspace / name / 'src').resolve()):
            raise RuntimeError(f'Imported a different source tree: {module.__name__}')


def xml_tree(project, *, robot_only=False):
    cfg = settings(project)
    source = project / cfg['model']
    tree = ET.parse(source).getroot()
    compiler = tree.find('compiler')
    compiler.set('meshdir', str((source.parent / compiler.get('meshdir', '')).resolve()))
    if robot_only:
        world = tree.find('worldbody')
        for child in list(world):
            if child.tag != 'body':
                world.remove(child)
        for section in ('actuator', 'sensor', 'keyframe'):
            for child in list(tree.findall(section)):
                tree.remove(child)
        # Assign stable geom names for DR and future debugging.
        for i, geom in enumerate(tree.findall('.//worldbody//geom')):
            geom.set('name', f'k1_geom_{i:03d}')
        for side in ('left', 'right'):
            foot = tree.find(f'.//body[@name="{side}_foot_link"]')
            soles = [g for g in foot.findall('geom') if g.get('type') == 'box']
            if len(soles) != 1:
                raise RuntimeError('Expected one box sole per foot.')
            soles[0].set('name', f'{side}_foot_collision')
        sensor = ET.SubElement(tree, 'sensor')
        ET.SubElement(sensor, 'gyro', name='imu_ang_vel', site='imu')
        ET.SubElement(sensor, 'velocimeter', name='imu_lin_vel', site='imu')
        ET.SubElement(sensor, 'accelerometer', name='imu_lin_acc', site='imu')
    return tree


def initial_pose(project):
    import mujoco
    import numpy as np
    cfg = settings(project)
    model = mujoco.MjModel.from_xml_path(str(project / cfg['model']))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if names != cfg['joint_names']:
        raise RuntimeError('Snapshot joint order differs from the saved configuration.')
    home = np.array([cfg['home_joint_pos'][n] for n in names])
    data.qpos[model.jnt_qposadr[1:]] = home
    mujoco.mj_forward(model, data)
    bottoms = []
    for name in cfg['foot_body_names']:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] == bid and model.geom_type[gid] == int(mujoco.mjtGeom.mjGEOM_BOX):
                R = data.geom_xmat[gid].reshape(3, 3)
                bottoms.append(float(data.geom_xpos[gid, 2] - np.abs(R[2]).dot(model.geom_size[gid])))
    if len(bottoms) != 2:
        raise RuntimeError('Could not identify both sole boxes.')
    data.qpos[2] += 0.003 - min(bottoms)
    mujoco.mj_forward(model, data)
    return model, data, home


def fixed_base_check(project):
    import mujoco
    import numpy as np
    cfg = settings(project)
    _, original, home = initial_pose(project)
    tree = xml_tree(project)
    trunk = tree.find('./worldbody/body[@name="Trunk"]')
    free = trunk.find('./joint[@name="world_joint"]')
    if free is None or free.get('type') != 'free':
        raise RuntimeError('Cannot identify the floating-base joint.')
    trunk.remove(free)
    trunk.set('pos', f'0 0 {float(original.qpos[2]) + 0.3}')
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
    model.opt.timestep = 0.002
    if (model.nq, model.nv, model.nu) != (22, 22, 22):
        raise RuntimeError('Fixed-base conversion did not remove the 7/6 floating-base coordinates.')
    if [model.joint(i).name for i in range(22)] != cfg['joint_names']:
        raise RuntimeError('Fixed-base joint order changed.')
    if not np.all(model.actuator_trnid[:, 0] == np.arange(22)):
        raise RuntimeError('Fixed-base actuator mapping differs from joint order.')
    data = mujoco.MjData(model)
    # Start slightly away from the target: a real joint control diagnostic.
    offsets = 0.025 * np.sin(np.arange(22) + 1)
    data.qpos[:] = np.clip(home + offsets, model.jnt_range[:, 0], model.jnt_range[:, 1])
    kp = np.array([cfg['kp'][n] for n in cfg['joint_names']])
    kd = np.array([cfg['kd'][n] for n in cfg['joint_names']])
    lower, upper = model.actuator_forcerange.T
    errors, saturation = [], 0
    for _ in range(1000):
        torque = kp * (home - data.qpos) - kd * data.qvel
        data.ctrl[:] = np.clip(torque, lower, upper)
        saturation += int(np.any(torque < lower) or np.any(torque > upper))
        mujoco.mj_step(model, data)
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            raise RuntimeError('Non-finite state in physical fixed-base diagnostic.')
        for warning in ('mjWARN_BADQPOS', 'mjWARN_BADQVEL', 'mjWARN_BADQACC', 'mjWARN_BADCTRL'):
            if data.warning[int(getattr(mujoco.mjtWarning, warning))].number:
                raise RuntimeError('MuJoCo numerical warning in physical fixed-base diagnostic.')
        errors.append(float(np.mean((home - data.qpos) ** 2)))
    result = {'test': 'physically_fixed_trunk_with_gravity_and_initial_joint_offsets',
              'nq': model.nq, 'nv': model.nv, 'seconds': float(data.time),
              'joint_rmse_last_half_rad': float(np.sqrt(np.mean(errors[500:]))),
              'saturated_step_fraction': saturation / 1000,
              'finite': True, 'gravity': model.opt.gravity.tolist(),
              'supersedes': 'root_reset_each_step_joint_diagnostic',
              'note': 'Nonzero steady error is expected for PD under gravity without gravity feedforward; no balance claim.'}
    report(project, 'fixed_base_v2', result)
    print('[FIXED_BASE_V2]', json.dumps(result), flush=True)


def bootstrap_motion(project):
    import numpy as np
    _, data, home = initial_pose(project)
    cfg = settings(project)
    folder = project / 'data'
    folder.mkdir(exist_ok=True)
    path = folder / 'synthetic_standing_50fps.npz'
    n = 251
    arrays = {'fps': np.array([50.0], dtype=np.float32),
              'joint_names': np.array(cfg['joint_names']),
              'joint_pos': np.tile(home, (n, 1)).astype(np.float32),
              'joint_vel': np.zeros((n, 22), dtype=np.float32),
              'root_pos_w': np.tile(data.qpos[:3], (n, 1)).astype(np.float32),
              'root_quat_w': np.tile(data.qpos[3:7], (n, 1)).astype(np.float32),
              'root_lin_vel_w': np.zeros((n, 3), dtype=np.float32),
              'root_ang_vel_w': np.zeros((n, 3), dtype=np.float32)}
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if set(old.files) != set(arrays) or any(not np.array_equal(old[k], v) for k, v in arrays.items()):
                raise RuntimeError('Existing bootstrap reference differs; nothing overwritten.')
    else:
        with path.open('xb') as f:
            np.savez_compressed(f, **arrays)
    print('[REFERENCE]', path, '| synthetic stationary pose; NOT retargeted human motion', flush=True)
    return path


def k1_spec(project):
    import mujoco
    return mujoco.MjSpec.from_string(ET.tostring(xml_tree(project, robot_only=True), encoding='unicode'))


def robot_cfg(project):
    import mujoco
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityCfg, EntityArticulationInfoCfg
    cfg = settings(project)
    source = mujoco.MjModel.from_xml_path(str(project / cfg['model']))
    _, data, _ = initial_pose(project)
    actuators = tuple(BuiltinPositionActuatorCfg(
        target_names_expr=(re.escape(name),), stiffness=cfg['kp'][name], damping=cfg['kd'][name],
        effort_limit=float(max(abs(source.actuator_forcerange[i]))))
        for i, name in enumerate(cfg['joint_names']))
    return EntityCfg(spec_fn=partial(k1_spec, project),
        init_state=EntityCfg.InitialStateCfg(pos=tuple(float(x) for x in data.qpos[:3]),
            joint_pos=cfg['home_joint_pos'], joint_vel={'.*': 0.0}),
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.9),
        sort_actuators=True)


def env_cfg(project, play=False, motion_file=None):
    import mujoco
    from supermimic.tasks.env_cfgs import gencoord_env_cfg
    cfg = gencoord_env_cfg(play=play)
    cfg.scene.entities = {'robot': robot_cfg(project)}
    cfg.scene.sensors = ()  # G1-only self-collision sensor is unused by this task.
    source = mujoco.MjModel.from_xml_path(str(project / settings(project)['model']))
    saved = settings(project)
    cfg.actions['joint_pos'].scale = {
        re.escape(name): 0.25 * float(max(abs(source.actuator_forcerange[i]))) / saved['kp'][name]
        for i, name in enumerate(saved['joint_names'])}
    motion = cfg.commands['motion']
    motion.motion_file = str(motion_file or project / 'data/synthetic_standing_50fps.npz')
    motion.anchor_body_name = 'Trunk'
    motion.body_names = ('Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link',
        'Right_Hip_Roll', 'Right_Shank', 'right_foot_link',
        'Left_Arm_2', 'Left_Arm_3', 'left_hand_link', 'Right_Arm_2', 'Right_Arm_3', 'right_hand_link')
    motion.debug_vis = False
    # Resolve ReturnSampler's external mode before environment creation.
    motion.sampling_mode = 'start' if play else 'external'
    cfg.events['foot_friction'].params['asset_cfg'].geom_names = ('left_foot_collision', 'right_foot_collision')
    cfg.events['base_com'].params['asset_cfg'].body_names = ('Trunk',)
    cfg.viewer.body_name = 'Trunk'
    cfg.sim.nconmax = max(128, cfg.sim.nconmax or 0)
    cfg.sim.mujoco.timestep = 0.002
    cfg.decimation = 10
    return cfg


def register_task(project):
    import mjlab.tasks
    from mjlab.tasks.registry import list_tasks, register_mjlab_task, load_rl_cfg
    if TASK not in list_tasks():
        register_mjlab_task(task_id=TASK, env_cfg=env_cfg(project), play_env_cfg=env_cfg(project, play=True),
            rl_cfg=load_rl_cfg('Mjlab-Tracking-Flat-Unitree-G1'))


def cpu_task_check(project):
    import numpy as np
    cfg = env_cfg(project)
    entity = cfg.scene.entities['robot'].build()
    model = entity.compile()
    saved = settings(project)
    names = list(entity.joint_names)
    targets = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    if names != saved['joint_names'] or targets != names:
        raise RuntimeError('Position actuator ordering does not match motion/observation joint order.')
    if (model.nq, model.nv, model.nu) != (29, 28, 22):
        raise RuntimeError('Unexpected robot entity dimensions after task compilation.')
    for name in cfg.commands['motion'].body_names:
        if name not in entity.body_names:
            raise RuntimeError(f'Tracked body not found: {name}')
    for name in ('imu_ang_vel', 'imu_lin_vel'):
        if model.sensor(name).dim != 3:
            raise RuntimeError(f'Missing 3D sensor: {name}')
    if not np.allclose(model.actuator_gainprm[:, 0], [saved['kp'][n] for n in names]):
        raise RuntimeError('Position actuator gains do not match the saved PD configuration.')
    with np.load(cfg.commands['motion'].motion_file, allow_pickle=False) as ref:
        if ref['joint_names'].tolist() != names or ref['joint_pos'].shape[1] != 22:
            raise RuntimeError('Reference and robot joint layouts differ.')
    result = {'task': TASK, 'nq': model.nq, 'nv': model.nv, 'nu': model.nu,
              'actor_proprio_dim_expected': 72, 'full_state_dim_expected': 57,
              'control_dt': cfg.sim.mujoco.timestep * cfg.decimation,
              'tracked_bodies': list(cfg.commands['motion'].body_names),
              'sampling_mode': cfg.commands['motion'].sampling_mode,
              'controller': 'MuJoCo built-in position PD; original XML motor elements replaced in memory',
              'configuration_sha256': sha(project / 'k1_sim_config.json'),
              'reference': 'synthetic standing, not human retargeting',
              'gpu_environment_tested': False, 'training_started': False}
    report(project, 'task_cpu_check', result)
    print('[TASK_CPU_PASS]', json.dumps(result), flush=True)


def select_gpu(index):
    raw = subprocess.check_output(['nvidia-smi', f'--id={index}',
        '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True).strip()
    identity, free = [x.strip() for x in raw.split(',')]
    rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                                   '--format=csv,noheader'], text=True)
    busy = [line.split(',')[0].strip() for line in rows.splitlines()
            if len(line.split(',')) == 2 and line.split(',')[1].strip() == identity]
    if busy and not (
        index == 0
        and os.environ.get('K1_GPU0_ALLOW_PID') == '1124112'
        and set(busy) == {'1124112'}
        and Path('/proc/1124112/cmdline').read_bytes().startswith(
            b'/mnt/data/lightnav_yft/envs/lightnav/bin/python' + bytes([0]))
        and b'lightnav.serving.ws_server' in
            Path('/proc/1124112/cmdline').read_bytes().split(bytes([0]))
    ):
        raise RuntimeError(f'GPU {index} occupied by compute PIDs {busy}; no process was changed.')
    if float(free) < 6144:
        raise RuntimeError('Less than 6 GiB free; no GPU test was started.')
    os.environ['CUDA_VISIBLE_DEVICES'] = identity
    print('[GPU]', index, identity, flush=True)


def gpu_run(project, args):
    import numpy as np
    import torch
    import wandb
    from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
    from supermimic.scripts.train_utils import create_env
    from supermimic.runners import supermimic_runner as runner_module
    if args.command == 'train':
        verified = []
        for path in (project / 'runs').glob('smoke_*/smoke.json'):
            item = json.loads(path.read_text())
            if item.get('script_sha256') == sha(__file__) and item.get('return_sampler'):
                verified.append(path)
        if not verified:
            raise RuntimeError('Run a successful smoke test with this adapter before training.')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    cfg = env_cfg(project, motion_file=args.motion_file)
    cfg.seed = args.seed
    runner_cfg = SuperMimicRunnerCfg()
    runner_cfg.actor_obs, runner_cfg.history_length = 'proprio', 10
    runner_cfg.sampling_mode = 'return'
    runner_cfg.wandb_project = 'supermimic_lyxy'
    motion_label = Path(cfg.commands['motion'].motion_file).stem
    runner_cfg.run_name = f'k1_{motion_label}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}'
    runner_cfg.max_iterations = args.raw_steps
    runner_cfg.log_interval, runner_cfg.save_interval = 10, 1000
    # Keep all learner and sampler settings at their pinned official defaults.
    output = project / 'runs' / f'{args.command}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output.mkdir(parents=True, exist_ok=False)
    os.environ['WANDB_MODE'] = 'offline'
    os.environ['WANDB_DIR'] = str(output)
    os.environ['WANDB_ENTITY'] = 'atom01'
    environment = create_env(cfg, args.num_envs, 'cuda:0')
    closed = False
    try:
        motion_path = Path(cfg.commands['motion'].motion_file)
        save_json(output / 'run_config.json', {'robot': 'K1 / GMR serial variant',
            'source_revisions': REVISIONS, 'model_sha256': MODEL_HASH,
            'motion_file': str(motion_path), 'motion_sha256': sha(motion_path),
            'seed': args.seed, 'num_envs': args.num_envs, 'raw_steps_budget': args.raw_steps,
            'actor_obs': 'proprio', 'history_length': 10, 'sampling_mode': 'return',
            'loaded_components': [], 'wandb_mode': 'offline', 'script_sha256': sha(__file__)})
        runner = SuperMimicRunner(environment, runner_cfg, TASK, registry_name=None, device='cuda:0')
        obs, _ = environment.reset()
        if tuple(obs['actor'].shape) != (args.num_envs, 72) or environment.num_actions != 22:
            raise RuntimeError('K1 observation/action dimensions differ from the checked contract.')
        if runner._sampler is None:
            raise RuntimeError('Official ReturnSampler was not initialized.')
        runner._seed_sim_history()
        if args.command == 'smoke':
            for _ in range(args.smoke_steps):
                runner.step()
            torch.cuda.synchronize()
            save_json(output / 'smoke.json', {'steps': args.smoke_steps, 'num_envs': args.num_envs,
                'actor_obs_dim': 72, 'actions': 22, 'return_sampler': True,
                'script_sha256': sha(__file__),
                'optimizer_updates': 0, 'trained_policy': False})
            print('[SMOKE_PASS] official Actor/World Model/Critic construction and collection succeeded; no learning.', flush=True)
        else:
            # Keep the official training loop, with all outputs inside the K1 project.
            runner._create_log_dir = lambda: output
            # The upstream artifact-pruning helper calls the public API even in
            # offline mode. Replace only that logging hook in this process;
            # the official learners, update schedule and sampler are untouched.
            def offline_artifact(files, **kwargs):
                artifact = wandb.Artifact(f'model-{wandb.run.id}', type='model')
                for file in files:
                    artifact.add_file(file)
                wandb.run.log_artifact(artifact)
            original_artifact_hook = runner_module.log_model_artifact
            runner_module.log_model_artifact = offline_artifact
            try:
                runner.run()
            finally:
                runner_module.log_model_artifact = original_artifact_hook
            closed = True
            torch.save(runner.policy_learner.actor.state_dict(), output / 'actor_final.pt')
            torch.save(runner._wm.bundle(), output / 'world_model_final.pt')
            torch.save(runner.policy_learner.critic.state_dict(), output / 'critic_final.pt')
            save_json(output / 'finished.json', {'raw_steps_completed': args.raw_steps,
                'initialized_from_g1_weights': False, 'convergence_verified': False})
            print('[TRAIN_COMPLETE]', output, flush=True)
    except Exception as exc:
        save_json(output / 'failure.json', {'error': str(exc), 'training_complete': False})
        raise
    finally:
        if not closed:
            environment.close()
        if wandb.run is not None:
            wandb.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'check', 'smoke', 'train'])
    p.add_argument('--project', type=Path, default=PROJECT)
    p.add_argument('--workspace', type=Path, default=WORKSPACE)
    p.add_argument('--gpu', type=int)
    p.add_argument('--num-envs', type=int)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--raw-steps', type=int, default=1000)
    p.add_argument('--smoke-steps', type=int, default=16)
    p.add_argument('--motion-file', type=Path)
    args = p.parse_args()
    if args.num_envs is None:
        args.num_envs = 512 if args.command == 'train' else 2
    if args.num_envs < 1 or args.raw_steps < 1 or args.smoke_steps < 1:
        p.error('Environment and step counts must be positive.')
    project = args.project.resolve()
    settings(project)
    if args.command in ('smoke', 'train'):
        if args.gpu is None:
            p.error('--gpu is required for smoke/train.')
        select_gpu(args.gpu)  # Before importing torch, warp or any CUDA module.
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    cache = project / 'cache'
    for variable, folder in [('XDG_CACHE_HOME', 'xdg'), ('WARP_CACHE_PATH', 'warp'),
                             ('TORCHINDUCTOR_CACHE_DIR', 'torchinductor'),
                             ('WANDB_CACHE_DIR', 'wandb'), ('WANDB_CONFIG_DIR', 'wandb_config'),
                             ('WANDB_DATA_DIR', 'wandb_data'), ('TMPDIR', 'tmp')]:
        path = cache / folder; path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ['TMP'] = os.environ['TEMP'] = os.environ['TMPDIR']
    if args.command == 'prepare':
        installed = project / 'tools/k1_port.py'
        if installed.resolve() != Path(__file__).resolve():
            if installed.exists() and sha(installed) != sha(__file__):
                raise RuntimeError('An existing adapter differs; no file was overwritten.')
            if not installed.exists():
                with installed.open('xb') as f:
                    f.write(Path(__file__).read_bytes())
        bootstrap_motion(project)
    activate_sources(args.workspace.resolve())
    register_task(project)
    if args.command in ('prepare', 'check'):
        fixed_base_check(project)
        cpu_task_check(project)
    else:
        gpu_run(project, args)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'[ERROR] {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise
