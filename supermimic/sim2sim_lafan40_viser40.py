"""40 independent native MuJoCo CPU worlds, one shared policy, one Viser page.

Uses the already delivered sim2sim_lafan40_native.py as the pinned bridge.
All worlds advance on one control clock; native physics is scheduled in a CPU
loop, not 40 GPU kernels. No inter-world contacts or automatic failure resets.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time
import traceback

sys.dont_write_bytecode = True
import sim2sim_lafan40_native as native

HELPER_SHA = 'f4dc16fb6f470aeef9ecd248da19c535cce707c011e6692065a0e89aca5a8279'
N = 40
METRICS = ('error_anchor_pos', 'error_anchor_rot', 'error_body_pos')


def preflight():
    if native.digest(Path(native.__file__)) != HELPER_SHA:
        raise RuntimeError('The companion sim2sim_lafan40_native.py differs from the delivered, tested single-world bridge')
    _, versions = native.preflight('walk1_subject1')
    if versions.get('mjviser') != '0.0.17' or not versions.get('viser'):
        raise RuntimeError('This viewer uses the already installed mjviser 0.0.17 and viser; no packages were changed')
    path = native.ROOT / 'data/lafan1_g1_full40/manifest.json'
    rows = sorted(json.loads(path.read_text())['clips'], key=lambda row: row['name'])
    if set(row['name'] for row in rows) != set(native.BASELINE):
        raise RuntimeError('Manifest names differ from the evaluated 40-clip baseline')
    print('[CHECK] 40 distinct worlds; one shared actor; Viser all-world display.', flush=True)
    return rows, versions


def display_offsets(datas, motions, contract, spacing, follow):
    """Presentation-only translations; never used by policy, physics or metrics."""
    import numpy as np
    root = contract['root_id']
    tiles = np.array([[(i % 8)*spacing, (i // 8)*spacing, 0.] for i in range(len(datas))])
    origins = (np.stack([data.xpos[root] for data in datas]) if follow else
               np.stack([motion['root_pos_w'][0] for motion in motions]))
    tiles[:, :2] -= origins[:, :2]
    return tiles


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
        self.sums = np.zeros((self.count, 3), dtype=np.float64)
        self.max_contacts = np.zeros(self.count, dtype=int)
        self.solver_limits = np.zeros(self.count, dtype=int)
        self.substeps = np.zeros(self.count, dtype=int)
        self.history = np.empty((self.count, 10, 93), dtype=np.float32)
        self.last = np.zeros((self.count, 29), dtype=np.float32)
        self.ticks = 0
        self.reward_scorer = None
        for i, (data, motion) in enumerate(zip(self.datas, motions, strict=True)):
            native.set_reference(model, data, contract, motion, 0, clamp_initial=True)
            self.check_physics(i, check_clock=False)
            sensor = native.observe(data, contract, self.last[i])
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
            native.set_reference(self.model, reference, self.contract, motion, frame)
            error = native.errors(data, reference, self.contract)
            self.sums[i] += [error[key] for key in METRICS]
            goals.append(native.make_goal(motion, frame, data.xquat[self.contract['root_id']]))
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
            reasons = native.failure_reasons(data, reference, self.contract, self.cfg)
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
            sensor = native.observe(data, self.contract, action)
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
            error = (self.sums[i]/steps).tolist() if steps else [None]*3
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
                'source_full_clip_baseline': native.BASELINE[row['name']],
            })
            if self.reward_scorer is not None:
                result[-1].update(self.reward_scorer.record(i))
        return result


def batch_contract_check(actor, batch, output):
    import numpy as np
    import torch
    from supermimic.representations import motion_goal_window, assemble_anchor_window
    from types import SimpleNamespace
    max_goal_error = 0.
    for motion in batch.motions:
        loader = SimpleNamespace(**{key: torch.from_numpy(motion[key].astype(np.float32)) for key in
                                   ('joint_pos', 'joint_vel', 'root_pos_w', 'root_quat_w')},
                                 motion_ends=torch.tensor([len(motion['joint_pos'])]))
        for frame in (0, len(motion['joint_pos'])-1):
            quat = motion['root_quat_w'][frame]
            idx = np.minimum(frame+np.arange(10)*5, len(motion['joint_pos'])-1)
            _, ori = assemble_anchor_window(torch.zeros(1, 3), torch.tensor(quat)[None],
                loader.root_pos_w[torch.tensor(idx)][None], loader.root_quat_w[torch.tensor(idx)][None])
            official = torch.cat([motion_goal_window(loader, torch.tensor([frame])), ori], -1).numpy()[0]
            actual = native.make_goal(motion, frame, quat)
            np.testing.assert_allclose(actual, official, atol=3e-5, rtol=2e-5)
            max_goal_error = max(max_goal_error, float(np.abs(actual-official).max()))
    goals = np.stack([native.make_goal(motion, 0, data.xquat[batch.contract['root_id']])
                      for motion, data in zip(batch.motions, batch.datas, strict=True)])
    history = torch.from_numpy(batch.history)
    goals = torch.from_numpy(goals)
    with torch.inference_mode():
        for count in (40, 17, 1):
            batched = actor(history[:count], goals[:count])
            serial = torch.cat([actor(history[i:i+1], goals[i:i+1]) for i in range(count)])
            if batched.shape != (count, 29):
                raise RuntimeError('Exported actor has a fixed incompatible batch dimension')
            torch.testing.assert_close(batched, serial, atol=5e-4, rtol=5e-4)
    native.write_json(output/'batch_contract_checks.json', {
        'goal_checks': 'first and last frame of all 40 clips vs pinned official pure functions',
        'max_abs_goal_error': max_goal_error, 'batch_vs_serial_counts_checked': [40, 17, 1],
        'gpu_cpu_observation_parity_verified': False,
    })
    print('[CONTRACT] All 40 goals checked; shared actor supports batch sizes 40, 17, 1.', flush=True)


class BatchViewer:
    def __init__(self, batch, port, spacing):
        import numpy as np
        import viser
        from mjviser import ViserMujocoScene
        self.batch, self.spacing = batch, spacing
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', port))
        self.server = viser.ViserServer(host='127.0.0.1', port=port, label='SuperMimic Sim2Sim - 40 native CPU worlds')
        try:
            if self.server.get_port() != port:
                raise RuntimeError('Requested Viser port became busy; other processes were not changed')
            self.scene = ViserMujocoScene(self.server, batch.model, N)
            self.scene.show_only_selected = False
            self.scene.camera_tracking_enabled = False
            self.play, self.stop = threading.Event(), threading.Event()
            self.focus = None
            self.follow = True
            self.target_speed = 1.
            self.view_changed = True
            play = self.server.gui.add_button('Play / Pause all 40')
            stop = self.server.gui.add_button('Stop and save')
            choices = ['All 40']+[row['name'] for row in batch.rows]
            focus = self.server.gui.add_dropdown('Display', options=choices, initial_value='All 40')
            follow = self.server.gui.add_checkbox('Keep robots in separate display tiles', initial_value=True)
            speed = self.server.gui.add_dropdown('Target playback speed', options=['0.25x', '0.5x', '1x', '2x'], initial_value='1x')
            self.summary = self.server.gui.add_markdown('40 independent scenes ready. Click Play / Pause all 40.')
            self.server.gui.add_markdown('Each robot follows a different motion using the same policy. Finished/failed worlds freeze. Display-only translations keep robots separate; physics and error metrics use original coordinates. CPU stepping may be slower than the selected target speed.')
            @play.on_click
            def toggle(_):
                self.play.clear() if self.play.is_set() else self.play.set()
            @stop.on_click
            def end(_):
                self.stop.set()
            @focus.on_update
            def choose(event):
                value = event.target.value
                self.focus = None if value == 'All 40' else choices.index(value)-1
                self.view_changed = True
            @follow.on_update
            def track(event):
                self.follow = bool(event.target.value)
                self.view_changed = True
            @speed.on_update
            def pace(event):
                self.target_speed = float(event.target.value.removesuffix('x'))
            self.labels = [self.server.scene.add_label(f'/clip_labels/{i}',
                text=f'{i+1}: {row["name"]}', position=((i%8)*spacing,(i//8)*spacing,1.6))
                for i, row in enumerate(batch.rows)]
            @self.server.on_client_connect
            def connect(client):
                # Viser 1.1.1 passes ClientHandle directly, unlike GUI events.
                self.camera(client)
            self.render()
        except BaseException:
            self.server.stop()
            raise
        print(f'[VIEWER] http://127.0.0.1:{port} ; all 40 visible; initially paused. Click Play / Pause all 40.', flush=True)

    def camera(self, client):
        import numpy as np
        focus = self.focus
        center = np.array([3.5*self.spacing, 2*self.spacing, .7])
        if focus is not None:
            center = np.array([(focus%8)*self.spacing, (focus//8)*self.spacing, .7])
            client.camera.position = center+np.array([2.5,-3.,2.])
        else:
            client.camera.position = center+np.array([14.,-19.,18.])
        client.camera.look_at = center

    def render(self):
        import numpy as np
        batch = self.batch
        focus = self.focus
        offsets = display_offsets(batch.datas, batch.motions, batch.contract, self.spacing, self.follow)
        positions = np.stack([data.xpos for data in batch.datas])+offsets[:,None,:]
        matrices = np.stack([data.xmat for data in batch.datas]).reshape(N, batch.model.nbody, 3, 3)
        self.scene.show_only_selected = focus is not None
        self.scene.env_idx = 0 if focus is None else focus
        self.scene.update_from_arrays(positions, matrices)
        for i, label in enumerate(self.labels):
            label.visible = focus is None or focus == i
            label.position = positions[i,batch.contract['root_id']]+[0,0,1.1]
            label.text = f'{i+1}: {batch.rows[i]["name"]} | {batch.statuses[i]}'
        if self.view_changed:
            for client in self.server.get_clients().values():
                self.camera(client)
            self.view_changed = False

    def progress(self, message=''):
        statuses = self.batch.statuses
        self.summary.content = (
            f'**Active:** {statuses.count("running")} / 40\n\n'
            f'**Full clips completed:** {statuses.count("full_clip_completed")}\n\n'
            f'**Failed:** {statuses.count("failed")}\n\n{message}')

    def close(self):
        self.server.stop()


def run(args, rows, versions, output):
    import numpy as np
    import mujoco
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model, cfg, contract = native.scene_and_contract()
    if args.iterations is not None:
        model.opt.iterations = args.iterations
    dt = float(model.opt.timestep)*cfg.decimation
    if not math.isclose(dt,.02,abs_tol=1e-10) or cfg.decimation != 4:
        raise RuntimeError('Control timing differs from the evaluated source')
    motions = [native.load_motion(output/'motions'/f'{row["name"]}.npz',row,contract['joint_names'],dt) for row in rows]
    batch = NativeBatch(model,cfg,contract,motions,rows,args.seconds,args.full)
    mujoco.mj_saveModel(model,str(output/'scene.mjb'),None)
    with torch.inference_mode():
        actor = native.export_actor(output/'actor.pt',output,motions[0],batch.datas[0].xquat[contract['root_id']])
        batch_contract_check(actor,batch,output)
    if getattr(args, 'score_return', False):
        from sim2sim_lafan40_reward import NativeRewardScorer
        batch.reward_scorer = NativeRewardScorer(batch, output)
    native.write_json(output/'contract.json', {
        **{key: val.tolist() if isinstance(val,np.ndarray) else val for key,val in contract.items()},
        'clip_order':[row['name'] for row in rows], 'control_dt':dt, 'physics_dt':float(model.opt.timestep),
        'decimation':cfg.decimation,'history_length':10,'obs_dim':93,'goal_dim':640,
        'iterations':int(model.opt.iterations),'ls_iterations':int(model.opt.ls_iterations),
        'inference_threads':2, 'physics_scheduling':'one independent MjData per clip, sequential native CPU substeps per control tick',
        'display_offsets':'rendering only; each tile follows root XY by default; no effect on physics/metrics',
        'helper_sha256':HELPER_SHA,
    })
    def policy(history,goals):
        with torch.inference_mode():
            return actor(torch.from_numpy(history),torch.from_numpy(goals)).numpy().copy()
    viewer = None
    error = None
    interrupted = False
    started = time.monotonic()
    active_wall = 0.
    last_render = 0.
    traces = []
    try:
        if not args.headless:
            viewer = BatchViewer(batch,args.port,args.spacing)
        print('[RUN] All 40 initialized, one motion per world, shared policy; no automatic reset.',flush=True)
        while batch.active():
            if viewer:
                while not viewer.play.is_set() and not viewer.stop.is_set():
                    if viewer.view_changed:
                        viewer.render()
                    time.sleep(.05)
                if viewer.stop.is_set():
                    batch.stop_active('user_stopped')
                    break
            tick_started = time.monotonic()
            finished = batch.tick(policy)
            if args.save_trajectories:
                traces.append(np.stack([data.qpos for data in batch.datas]).astype(np.float32))
            for i in finished:
                record = batch.records()[i]
                native.write_json(output/'clips'/f'{rows[i]["name"]}.json',record)
                print(f'[CLIP] {record["name"]}: {record["status"]}; steps={record["steps"]}/{record["full_clip_steps"]}; reasons={record["termination_reasons"]}',flush=True)
            now = time.monotonic()
            if viewer and (now-last_render >= .1 or viewer.view_changed or not batch.active()):
                viewer.render()
                viewer.progress()
                last_render = now
            active_wall += time.monotonic()-tick_started
            if batch.ticks == 1 or batch.ticks%100 == 0 or not batch.active():
                rate = batch.ticks*dt/active_wall if active_wall else 0.
                print(f'[STEP] common_clock={batch.ticks*dt:.2f}s; active={len(batch.active())}/40; full={batch.statuses.count("full_clip_completed")}; failed={batch.statuses.count("failed")}; compute_speed={rate:.2f}x',flush=True)
            if viewer:
                time.sleep(max(0.,dt/viewer.target_speed-(time.monotonic()-tick_started)))
    except KeyboardInterrupt:
        interrupted = True
        batch.stop_active('interrupted')
    except BaseException as exc:
        error = {'error':repr(exc),'traceback':traceback.format_exc()}
        batch.stop_active('aborted_due_to_error')
        native.write_json(output/'error.json',error)
    finally:
        records = batch.records()
        summary = {
            'mode':'full40_native_cpu_sim2sim','run_valid':error is None,
            'source_backend':'MuJoCo Warp 4.0.1 GPU','target_backend':'native MuJoCo 4.0.1 CPU mj_step',
            'clip_count':N,'checkpoint_sha256':native.ACTOR_SHA,'dataset_manifest_sha256':native.MANIFEST_SHA,
            'revisions':native.REVISIONS,'packages':versions,'clips':records,
            'completed_without_failure':sum(row['completed_without_failure'] for row in records),
            'failed_clips':batch.statuses.count('failed'),'segments_completed':batch.statuses.count('segment_completed'),
            'unfinished_clips':sum(row['status'] not in ('full_clip_completed','failed','segment_completed') for row in records),
            'all40_full_clips_completed':error is None and all(row['completed_without_failure'] for row in records),
            'mean_errors_equal_clip':({key:float(np.mean([row[key] for row in records])) for key in METRICS}
                if error is None and all(row['steps'] for row in records) else None),
            'normalized_return':None,'reward_note':'The standalone native runner does not implement the training reward scorer.',
            'requested_mode':'full' if args.full else f'first {args.seconds} seconds per clip',
            'physics_scheduling':'40 independent worlds, one shared control clock; native physics loop scheduled sequentially on CPU; shared batched policy',
            'display_layout':'8 by 5 tiles; optional render-only XY recentering; simulation coordinates unchanged',
            'no_auto_reset':True,'physics_error':error,'wall_seconds_including_pauses':time.monotonic()-started,
            'active_compute_seconds':active_wall,
            'remaining_validation':'identical-state GPU/CPU observation/action parity; perturbation robustness; exact reward scorer',
        }
        if batch.reward_scorer is not None:
            summary.update(batch.reward_scorer.summary(records, error is None))
            summary['remaining_validation'] = 'identical-state GPU/CPU observation/action and reward-adapter parity; perturbation robustness; authors original scorer agreement'
        native.write_json(output/'report.json',summary)
        if batch.reward_scorer is not None:
            batch.reward_scorer.save_comparison(summary, records)
        np.savez_compressed(output/'final_states.npz',qpos=np.stack([d.qpos for d in batch.datas]),
                            qvel=np.stack([d.qvel for d in batch.datas]),steps=batch.steps,
                            clip_names=np.array([row['name'] for row in rows]))
        if traces:
            np.savez_compressed(output/'trajectory.npz',qpos=np.stack(traces),control_dt=np.array(dt),
                                clip_names=np.array([row['name'] for row in rows]))
        print(f'[RESULT] valid={summary["run_valid"]}; full_completed={summary["completed_without_failure"]}/40; failed={summary["failed_clips"]}; segments={summary["segments_completed"]}; unfinished={summary["unfinished_clips"]}',flush=True)
        print(f'[REPORT] {output/"report.json"}',flush=True)
    try:
        if viewer and error is None and not interrupted and not viewer.stop.is_set() and not args.exit_on_finish:
            viewer.progress('Run finished and report saved. Finished worlds are frozen. Use Display to inspect them; click Stop and save to close.')
            print('[VIEWER] Results saved; view stays open for inspection. Stop and save closes it.',flush=True)
            while not viewer.stop.is_set():
                if viewer.view_changed:
                    viewer.render()
                time.sleep(.1)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer:
            viewer.close()
    if error:
        raise RuntimeError(error['error'])
    if interrupted or summary['unfinished_clips']:
        return 130
    return 2 if summary['failed_clips'] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--full',action='store_true',help='Run every clip to its own end or first failure')
    mode.add_argument('--seconds',type=float,default=None,help='Test a bounded initial segment of every clip')
    parser.add_argument('--port',type=int,default=18084)
    parser.add_argument('--spacing',type=float,default=3.)
    parser.add_argument('--iterations',type=int)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--score-return',action='store_true',help='Score the full clips with the pinned official reward functions and export comparison tables')
    parser.add_argument('--save-trajectories',action='store_true',help='Optional full grid qpos trace, beyond per-clip reports and final states')
    parser.add_argument('--exit-on-finish',action='store_true')
    args = parser.parse_args()
    if args.seconds is None:
        args.full = True
        args.seconds = 20.
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be finite and positive')
    if not math.isfinite(args.spacing) or args.spacing <= 0 or not 1024<=args.port<=65535:
        parser.error('Invalid spacing or port')
    if args.iterations is not None and args.iterations<1:
        parser.error('--iterations must be positive')
    rows,versions = preflight()
    if args.score_return:
        if not args.full:
            parser.error('--score-return requires --full; do not publish short-segment full-clip scores')
        import sim2sim_lafan40_reward as reward_module
        if Path(reward_module.__file__).resolve().parent != Path(__file__).resolve().parent:
            raise RuntimeError('Place sim2sim_lafan40_reward.py alongside this script')
    if args.check:
        print('[CHECK] PASS; no output directory, simulation, or Viser server created.',flush=True)
        return 0
    output = native.ROOT/'logs/lafan40_sim2sim'/f'all40_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output.mkdir(parents=True,exist_ok=False)
    native.configure_cpu(output)
    (output/'motions').mkdir()
    (output/'clips').mkdir()
    print(f'[OUTPUT] {output}',flush=True)
    try:
        native.snapshot(native.RUN/'actor.pt',output/'actor.pt',native.ACTOR_SHA)
        for row in rows:
            native.snapshot(native.ROOT/'data/lafan1_g1_full40'/row['npz'],
                            output/'motions'/f'{row["name"]}.npz',row['npz_sha256'])
        return run(args,rows,versions,output)
    except BaseException as exc:
        if not (output/'error.json').exists():
            native.write_json(output/'error.json',{'error':repr(exc),'traceback':traceback.format_exc()})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
