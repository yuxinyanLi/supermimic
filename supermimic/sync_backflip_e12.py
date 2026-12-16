"""Upload two completed SuperMimic offline runs and check remote history.
Run from the original SuperMimic root with .venv/bin/python -B. Linux only.
--check-only checks paths, authenticated project and cloud runs without writes.
"""
import argparse
import fcntl
import getpass
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

ROOT = Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic')
PAIR = ROOT / 'logs/backflip_compare/20261214_215611_621259'
ENTITY, PROJECT = 'atom01', 'supermimic_lyxy'
PREFIX = f'{ENTITY}/{PROJECT}'
HOST = 'https://api.forge.coreweave.com'
PROXY = 'http://127.0.0.1:17897'
OLD_PID = 1416747
RUNS = {
    'E1': ('20261214_215626', 'e1-6e6f55f7efd9'),
    'E2': ('20261215_044944', 'e2-8203a70c1b63'),
}
EXPECTED = set(range(5000))


def source(arm):
    timestamp, rid = RUNS[arm]
    folder = PAIR / arm
    info = json.loads((folder/'finished.json').read_text())
    if not (info.get('completed_budget') is True and info.get('status') == 'budget_complete'
            and info.get('raw_steps_completed') == 50000 and info.get('log_blocks_written') == 5000):
        raise RuntimeError(f'{arm} 完成记录与预期不一致')
    path = folder/'wandb'/f'offline-run-{timestamp}-{rid}'/f'run-{rid}.wandb'
    if not path.is_file() or not path.stat().st_size or not path.resolve().is_relative_to(folder.resolve()):
        raise RuntimeError(f'离线文件异常 {path}')
    print(f'[{arm}] {path.name}  {path.stat().st_size / 2**20:.2f} MiB')
    return path


def args_for(proc):
    return [os.fsdecode(s) for s in (proc/'cmdline').read_bytes().split(b'\0') if s]


def matches_old(args, source_path, cwd):
    if cwd != ROOT.resolve() or len(args) < 6:
        return False
    expected = ['beta','sync','--live','--no-skip-synced','--entity',ENTITY,'--project',PROJECT]
    return (args[2:-1] == expected and args[0] == str(ROOT/'.venv/bin/python')
            and (cwd/args[1]).resolve() == (ROOT/'.venv/bin/wandb').resolve()
            and (cwd/args[-1]).resolve() == source_path.parent.resolve())


def stop_old(path):
    proc = Path('/proc')/str(OLD_PID)
    try:
        fd = os.pidfd_open(OLD_PID)
    except ProcessLookupError:
        return
    try:
        try:
            args = args_for(proc)
            if not matches_old(args,path,(proc/'cwd').resolve(strict=True)):
                return
            if not (proc/'fd/1').samefile(PAIR/'E1/wandb_live_sync.log'):
                raise RuntimeError('旧进程日志不匹配，已保留该进程')
            print('[E1] 已确认旧实时同步任务，正在正常终止 PID',OLD_PID)
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        except (FileNotFoundError,ProcessLookupError):
            return
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        if not poll.poll(15000):
            raise RuntimeError('旧同步任务尚未退出，暂不启动第二个上传任务')
    finally:
        os.close(fd)


def busy(rid):
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = args_for(proc)
        except OSError:
            continue
        if 'sync' in args and any('wandb' in x for x in args[:3]) and any(rid in x for x in args):
            return proc.name
    return None


def cloud(wandb, rid):
    api = wandb.Api(timeout=60)
    try:
        run = api.run(f'{PREFIX}/{rid}')
    except Exception as exc:
        if 'could not find run' in str(exc).lower():
            return 'absent'
        raise
    if run.id != rid or run.entity != ENTITY or run.project != PROJECT:
        raise RuntimeError('返回的实验路径与指定路径不一致')
    print('[RUN]',run.url,run.state)
    steps, rewards = set(),set()
    for row in run.scan_history(page_size=500):
        step = row.get('_step')
        if step in EXPECTED:
            steps.add(step)
            if row.get('Train/mean_reward') is not None:
                rewards.add(step)
    print(f'[VERIFY] 唯一步数 {len(steps)}/5000，含奖励 {len(rewards)}，缺失步数示例 {sorted(EXPECTED-steps)[:5]}')
    if steps == EXPECTED and rewards and run.state == 'finished':
        return 'verified'
    return 'partial'


def sync_one(wandb,arm,path,check_only):
    rid = RUNS[arm][1]
    status = cloud(wandb,rid)
    print(f'[{arm}] {status}')
    if status == 'verified' or check_only:
        return status
    if arm=='E1':
        stop_old(path)
    other = busy(rid)
    if other:
        raise RuntimeError(f'还有同步任务 PID {other}，跳过本组以避免并发写入')
    if status != 'absent':
        print('已有部分云端数据，保留原记录，未自动重放。')
        return status
    cli = ROOT/'.venv/bin/wandb'
    print(f'[{arm}] 上传到 {PREFIX}/{rid}')
    rc = subprocess.run([str(cli),'beta','sync','--no-skip-synced','--verbose',
                         '--entity',ENTITY,'--project',PROJECT,'--id',rid,str(path)],
                        cwd=ROOT).returncode
    print(f'[{arm}] CLI 退出码 {rc}，开始独立查询云端')
    for delay in (3,10,20):
        time.sleep(delay)
        status = cloud(wandb,rid)
        if status == 'verified':
            break
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if Path.cwd().resolve()!=ROOT.resolve() or Path(sys.prefix).resolve()!=(ROOT/'.venv').resolve():
        raise RuntimeError('请在 supermimic 根目录使用 .venv/bin/python -B')
    lock=os.open(PAIR,os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    paths={arm:source(arm) for arm in RUNS}
    for k in ('HTTP_PROXY','HTTPS_PROXY','http_proxy','https_proxy'):
        os.environ[k]=PROXY
    os.environ.update(WANDB_BASE_URL=HOST,WANDB_MODE='online',CUDA_VISIBLE_DEVICES='',
                      NO_PROXY='localhost,127.0.0.1,::1',no_proxy='localhost,127.0.0.1,::1')
    key=getpass.getpass('输入 W&B API Key（不回显）: ').strip()
    if not key:
        raise RuntimeError('未输入密钥')
    os.environ['WANDB_API_KEY']=key
    import wandb
    api=wandb.Api(timeout=60)
    if api.viewer.username!='tatakai_0911':
        raise RuntimeError('当前密钥不属于已确认的账号 tatakai_0911')
    if not any(p.name==PROJECT for p in api.projects(entity=ENTITY)):
        raise RuntimeError(f'当前账号无法访问 {PREFIX}')
    print('[CHECK] 账号与目标项目匹配',PREFIX)
    results={}
    for arm in ('E2','E1'):
        try:
            results[arm]=sync_one(wandb,arm,paths[arm],args.check_only)
        except Exception as exc:
            print(f'[{arm}]',str(exc).replace(key,'***')[:400])
            results[arm]='error'
    print('[RESULT]',results)
    return 0 if all(x=='verified' for x in results.values()) else 1


if __name__=='__main__':
    raise SystemExit(main())
