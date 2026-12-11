"""CPU reward adapter for the pinned SuperMimic LAFAN1-40 native runner.

Calls the official reward functions, MotionCommand alignment functions and FK.
Reads snapshots only; never writes a model, state, action or policy parameter.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace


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
                'normalization': 'sum of dt-scaled rewards up to first termination / (full NPZ frames * control_dt * sum of positive reward weights); 40 clips equally weighted',
                'reward_positive_weight_sum': self.positive_weight_sum,
                'reward_protocol_valid': eligible}

    def _write_protocol(self):
        import sim2sim_lafan40_native as native
        native.write_json(self.output/'reward_protocol.json', {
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
            import sim2sim_lafan40_native as native
            native.set_reference(b.model,native_ref,b.contract,b.motions[i],0)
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
        native.write_json(self.output/'reward_adapter_checks.json', {
            'native_body_velocity_convention_checked': True,
            'initial_reference_FK_checked_clips':b.count,'max_abs_reference_position_error':max_fk_error,
            'perfect_tracking_reward_ceiling_checked': True,'raw_action_change_penalty_checked': True,
            'full_gpu_reward_adapter_parity_verified':False,
        })
        print('[REWARD] Official term functions, native velocity convention, reference FK and reward ceiling checks passed.',flush=True)

    def save_comparison(self, summary, records):
        import sim2sim_lafan40_native as native
        np = self.np
        np.savez_compressed(self.output/'reward_trace.npz',
            dt_scaled_weighted_rewards=self.trace[:self.batch.ticks],
            channels=np.array(['total']+[name for name,_ in self.terms]),
            clip_names=np.array([row['name'] for row in self.batch.rows]),
            steps=self.batch.steps,control_dt=np.array(self.batch.dt))
        if not summary['reward_protocol_valid']:
            return
        source_mean = sum(row['source_full_clip_baseline']['normalized_return'] for row in records)/len(records)
        fields=['name','sim2sim_status','source_steps','sim2sim_steps','source_completion_fraction',
                'sim2sim_completion_fraction','source_return','sim2sim_return','return_delta']
        for key in ('error_anchor_pos','error_anchor_rot','error_body_pos'):
            fields += ['source_'+key,'sim2sim_'+key,key+'_delta']
        csv_rows=[]
        for row in records:
            old=row['source_full_clip_baseline']
            entry={'name':row['name'], 'sim2sim_status':row.get('status',''),
                   'source_steps':old['steps'], 'sim2sim_steps':row.get('steps',''),
                   'source_completion_fraction':1.0,'sim2sim_completion_fraction':row.get('completion_fraction',''),
                   'source_return':old['normalized_return'],
                   'sim2sim_return':row['normalized_return'],
                   'return_delta':row['normalized_return']-old['normalized_return']}
            for key in ('error_anchor_pos','error_anchor_rot','error_body_pos'):
                entry.update({'source_'+key:old[key],'sim2sim_'+key:row[key],key+'_delta':row[key]-old[key]})
            csv_rows.append(entry)
        mean={'name':'MEAN_EQUAL_CLIP','source_return':source_mean,
              'sim2sim_return':summary['mean_normalized_return'],
              'return_delta':summary['mean_normalized_return']-source_mean}
        for key in ('error_anchor_pos','error_anchor_rot','error_body_pos'):
            old=sum(row['source_full_clip_baseline'][key] for row in records)/len(records)
            new=summary['mean_errors_equal_clip'][key]
            mean.update({'source_'+key:old,'sim2sim_'+key:new,key+'_delta':new-old})
        with (self.output/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields)
            writer.writeheader();writer.writerows(csv_rows+[mean])
        native.write_json(self.output/'comparison.json',{'mean_equal_clip':mean,'clips':csv_rows,
            'completion':{'source_full_completed':40,'sim2sim_full_completed':summary['completed_without_failure'],
                          'sim2sim_failed':summary['failed_clips'],'run_valid':summary['run_valid']},
            'note':'Sim2Sim return and errors are from this newly scored run; source values are the embedded actual original 40-clip evaluation.'})
        lines=['# G1 LAFAN1-40：训练环境评估与 Sim2Sim 对比','',
            '| 指标 | 训练环境评估 | 原生 MuJoCo CPU Sim2Sim |','|---|---:|---:|',
            f'| 完整完成动作 | 40/40 | {summary["completed_without_failure"]}/40 |',
            f'| 失败动作 | 0 | {summary["failed_clips"]} |',
            f'| 平均标准化回报 | {source_mean:.6f} | {summary["mean_normalized_return"]:.6f} |']
        for key,label,scale,unit in [('error_anchor_pos','平均骨盆全局位置误差',1.,'米'),
                                    ('error_anchor_rot','平均骨盆姿态误差',180/math.pi,'度'),
                                    ('error_body_pos','对齐后的平均身体位置误差',100.,'厘米')]:
            lines.append(f'| {label} | {mean["source_"+key]*scale:.6f}{unit} | {mean["sim2sim_"+key]*scale:.6f}{unit} |')
        lines += ['', '相同权重、数据、奖励项、权重和本地归一化口径；目标端采用CPU float32计分。',
                  '表中 Sim2Sim 所有数值来自本轮重新评估，未与旧轮次拼接；该口径不是作者未发布的原始图4评分器。',
                  '全部40条逐动作对比见 comparison.csv。','']
        (self.output/'comparison.md').write_text('\n'.join(lines),encoding='utf-8')
        print(f'[SCORE] source mean normalized return={source_mean:.6f}; Sim2Sim={summary["mean_normalized_return"]:.6f}',flush=True)
        print('\n'.join(lines[2:11]),flush=True)
        print(f'[COMPARISON] {self.output/"comparison.md"}',flush=True)
