"""Sync completed E3/E4 offline histories to atom01/supermimic_lyxy.
Run in the original project using .venv/bin/python -B.
--check-only validates sources and cloud histories without uploading.
"""
from __future__ import annotations
import argparse
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

ROOT=Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic')
PAIR=ROOT/'logs/backflip_ablation/20261215_193442_166435'
ENTITY,PROJECT='atom01','supermimic_lyxy'
PREFIX=f'{ENTITY}/{PROJECT}'
HOST='https://api.forge.coreweave.com'
PROXY='http://127.0.0.1:17897'
EXPECTED=set(range(5000))
EXPECTED_REWARDS=EXPECTED-{0}
ARMS={'E3':['actor'],'E4':['world_model']}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def source(arm):
    folder=PAIR/arm
    finished=read(folder/'finished.json')
    init=read(folder/'initialization.json')
    wanted=dict(completed_budget=True,status='budget_complete',raw_steps_completed=50000,
                policy_update_calls=39995,world_model_update_calls=39995,log_blocks_written=5000)
    if any(finished.get(k)!=v for k,v in wanted.items()) or (folder/'failure.json').exists():
        raise RuntimeError(f'{arm} 完成记录异常，请先检查训练状态')
    if init['loaded_components']!=ARMS[arm]:
        raise RuntimeError(f'{arm} 初始化记录不匹配')
    files=list((folder/'wandb').glob('offline-run-*/*.wandb'))
    if len(files)!=1:
        raise RuntimeError(f'{arm} 需要唯一离线数据文件，实际找到 {len(files)} 个')
    path=files[0].resolve()
    match=re.fullmatch(r'run-('+arm.lower()+r'-[0-9a-f]{12})\.wandb',path.name)
    if (not match or not path.is_relative_to(folder.resolve()) or path.stat().st_size==0
        or not path.parent.name.endswith('-'+match[1])):
        raise RuntimeError(f'{arm} 离线文件名称、路径或大小异常')
    rid=match[1]
    print(f'[{arm}] {rid} | {path.stat().st_size/2**20:.2f} MiB',flush=True)
    print('[TARGET]',PREFIX+'/'+rid,flush=True)
    return rid,path


def busy(path):
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():continue
            args=[os.fsdecode(x) for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
        except OSError:
            continue
        if 'sync' in args and any('wandb' in x for x in args[:3]) and any(path.stem[4:] in x for x in args):
            return proc.name
    return None


def cloud(wandb,arm,rid):
    api=wandb.Api(timeout=60)
    try:
        run=api.run(PREFIX+'/'+rid)
    except Exception as exc:
        if 'could not find run' in str(exc).lower():
            print(f'[{arm}] 云端尚无此实验',flush=True)
            return 'absent'
        raise
    if run.id!=rid or run.entity!=ENTITY or run.project!=PROJECT:
        raise RuntimeError('云端实验路径与指定路径不一致')
    saved_arm=run.config.get('backflip_comparison',{}).get('experiment')
    if saved_arm is not None and saved_arm!=arm:
        raise RuntimeError('云端同 ID 的实验配置不匹配')
    steps,rewards=set(),set()
    count=0
    for row in run.scan_history(page_size=500):
        count+=1
        step=row.get('_step')
        if isinstance(step,(int,float)) and step in EXPECTED:
            steps.add(step)
            if row.get('Train/mean_reward') is not None:
                rewards.add(step)
    print(f'[{arm}] 云端 {len(steps)}/5000 个日志步 | {len(rewards)}/4999 个预期奖励点 '
          f'| 历史行数 {count} | {run.state}',flush=True)
    print('[URL]',run.url,flush=True)
    if steps==EXPECTED and EXPECTED_REWARDS.issubset(rewards) and count==5000 and run.state=='finished':
        return 'verified'
    print('[MISSING]',sorted(EXPECTED-steps)[:10],flush=True)
    return 'partial'


def sync_one(wandb,arm,rid,path,check_only):
    before=cloud(wandb,arm,rid)
    if before=='verified' or check_only:
        return before
    other=busy(path)
    if other:
        raise RuntimeError(f'已有本组同步进程 PID {other}，请先查看该任务的日志')
    print(f'[{arm}] 开始同步，沿用原实验 ID {rid}',flush=True)
    command=[str(ROOT/'.venv/bin/wandb'),'beta','sync','--no-skip-synced','--verbose',
             '--entity',ENTITY,'--project',PROJECT,'--id',rid,str(path)]
    code=subprocess.run(command,cwd=ROOT).returncode
    print(f'[{arm}] 上传命令退出码 {code}，开始独立核对云端',flush=True)
    for delay in (3,10,20):
        time.sleep(delay)
        state=cloud(wandb,arm,rid)
        if state=='verified':
            return state
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    if Path.cwd().resolve()!=ROOT.resolve() or Path(sys.prefix).resolve()!=(ROOT/'.venv').resolve():
        raise RuntimeError('请在 supermimic 根目录使用 .venv/bin/python -B')
    lock=os.open(PAIR,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sources={arm:source(arm) for arm in ARMS}
        try:
            with socket.create_connection(('127.0.0.1',17897),timeout=5):pass
        except OSError as exc:
            raise RuntimeError('服务器 127.0.0.1:17897 不可连接，请先恢复此前的反向 SSH 代理通道') from exc
        for name in ('HTTP_PROXY','HTTPS_PROXY','http_proxy','https_proxy'):
            os.environ[name]=PROXY
        os.environ.update(WANDB_BASE_URL=HOST,WANDB_MODE='online',CUDA_VISIBLE_DEVICES='',
                          NO_PROXY='localhost,127.0.0.1,::1',no_proxy='localhost,127.0.0.1,::1')
        key=os.environ.get('WANDB_API_KEY','').strip()
        if not key:key=getpass.getpass('请输入 W&B API Key（不回显）: ').strip()
        if not key:raise RuntimeError('未输入密钥')
        os.environ['WANDB_API_KEY']=key
        import wandb
        try:
            api=wandb.Api(timeout=60)
            viewer=api.viewer
            print('[ACCOUNT]',viewer.username,flush=True)
            print('[HOST]',HOST,flush=True)
            if not any(project.name==PROJECT for project in api.projects(entity=ENTITY)):
                raise RuntimeError('当前账号无法访问 '+PREFIX)
            results={}
            for arm,(rid,path) in sources.items():
                try:
                    results[arm]=sync_one(wandb,arm,rid,path,args.check_only)
                except Exception as exc:
                    print(f'[{arm}] ERROR',str(exc).replace(key,'***')[:700],flush=True)
                    results[arm]='error'
            print('[RESULT]',json.dumps(results,ensure_ascii=False),flush=True)
            if all(value=='verified' for value in results.values()):
                print('[DONE] E3、E4 云端历史、奖励点和完成状态均已验证',flush=True)
                return 0
            print('[UNCONFIRMED] 尚有实验未通过云端完整性核对，请提供最后输出继续排查',flush=True)
            return 1
        except Exception as exc:
            raise RuntimeError(str(exc).replace(key,'***')) from None
    finally:
        os.close(lock)


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print('[ERROR]',exc,file=sys.stderr,flush=True)
        raise SystemExit(1)
