"""Follow new scalar history in the existing W&B 0.24.2 offline run.

Uses the public online Run API to append ONLY source steps not yet on server.
The original offline journal is opened read-only. Training is never signaled.
No torch import, model loading, optimizer/config edits, or artifact uploads.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic')
EXPECTED_NAME = 'lafan40_g1_proprio10_return_public_code'
SOURCE_ID = 'mwaq9zbc'
SOURCE_DIR = 'offline-run-20261209_130759-mwaq9zbc'
DESTINATION_PROJECT = 'supermimic_lyxy'


class JournalFollower:
    """Restore the start of an incomplete physical/logical LevelDB record.

    Version-pinned to wandb 0.24.2's DataStore interface. A fragmented record
    may span multiple blocks; rewinding only the final fragment loses data.
    """

    def __init__(self, path, store_type):
        self.path = Path(path)
        self.store = store_type()
        initial = self.path.stat()
        self.identity = (initial.st_dev, initial.st_ino)
        # Equivalent to DataStore.open_for_scan, except rb instead of r+b.
        self.store._fname = str(self.path)
        self.store._fp = self.path.open('rb', buffering=0)
        self.store._index = 0
        self.store._size_bytes = initial.st_size
        self.store._opened_for_scan = True
        self.store._read_header()

    def read(self):
        current = self.path.stat()
        if (current.st_dev, current.st_ino) != self.identity:
            raise RuntimeError('Original journal was replaced; refusing to follow another file')
        offset = self.store.get_offset()
        if current.st_size < offset:
            raise RuntimeError('Original journal was truncated')
        self.store._size_bytes = current.st_size
        try:
            data = self.store.scan_data()
        except AssertionError:
            at_tail = self.store.in_last_block()
            self.store.seek(offset)
            if not at_tail:
                raise RuntimeError('Journal checksum/format error before its tail')
            return None
        if data is None:
            self.store.seek(offset)
        return data

    def close(self):
        self.store._fp.close()


def history_row(history):
    values = {}
    for item in history.item:
        # The native logger uses flat scalar names, including slash names.
        if item.nested_key:
            name = '/'.join(item.nested_key)
        else:
            name = item.key
        values[name] = json.loads(item.value_json)
    if '_step' not in values:
        raise RuntimeError('Source history has no original _step; cannot safely deduplicate')
    step = values.pop('_step')
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or int(step) != step:
        raise RuntimeError(f'Invalid source history step: {step!r}')
    row = {name: value for name, value in values.items()
           if not name.startswith('_') and isinstance(value, (int, float, bool))}
    if '_runtime' in values:
        row['Source/elapsed_seconds'] = values['_runtime']
    row['Source/log_iteration'] = int(step)
    row['Monitor/nonfinite_metrics'] = sum(
        isinstance(value, float) and not math.isfinite(value) for value in row.values()
    )
    return int(step), row


def source_configuration(config_record):
    result = {}
    for item in config_record.update:
        keys = list(item.nested_key) if item.nested_key else [item.key]
        if not keys or keys[0].startswith('_'):
            continue
        target = result
        for key in keys[:-1]:
            target = target.setdefault(key, {})
        target[keys[-1]] = json.loads(item.value_json)
    return result


def training_identity(pid):
    """Read-only liveness tracking; no signals or process changes."""
    proc = Path('/proc') / str(pid)
    try:
        command = (proc / 'cmdline').read_bytes().split(b'\0')
        if (b'SuperMimic-GenCoord-G1' not in command
                or EXPECTED_NAME.encode() not in command
                or (proc / 'cwd').resolve() != ROOT.resolve()):
            return None
        # Split after the comm field, which itself may contain spaces.
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def configure_environment():
    cache = ROOT / 'runtime_cache'
    for variable, folder in {
        'TMPDIR': 'tmp', 'XDG_CACHE_HOME': 'xdg',
        'WANDB_CACHE_DIR': 'wandb_cache', 'WANDB_DATA_DIR': 'wandb_data',
    }.items():
        destination = cache / folder
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(destination)
    os.environ['TEMP'] = os.environ['TMP'] = os.environ['TMPDIR']
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['WANDB_MODE'] = 'online'
    os.environ['WANDB_CONSOLE'] = 'off'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--training-pid', type=int,
                      help='Follow this live training process')
    mode.add_argument('--backfill-only', action='store_true',
                      help='Upload remaining complete offline records, then exit; no training PID required')
    parser.add_argument('--project', default=DESTINATION_PROJECT,
                        help='Separate team project for this user; the shared supermimic project is prohibited')
    args = parser.parse_args()
    if args.project == 'supermimic' or '/' in args.project or not args.project:
        parser.error('Use a separately named project, e.g. supermimic_lyxy, inside team atom01')
    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError(f'Run from {ROOT}')
    if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != (ROOT / '.venv').resolve():
        raise RuntimeError('Use the project .venv/bin/python')
    source = ROOT / 'wandb' / SOURCE_DIR / f'run-{SOURCE_ID}.wandb'
    if not source.is_file():
        raise RuntimeError(f'Original offline journal is missing: {source}')
    source_process = training_identity(args.training_pid) if args.training_pid else None
    if not args.backfill_only and source_process is None:
        raise RuntimeError('Training PID does not match this project/run. Refresh its PID before monitoring.')
    source_stat = source.stat()
    source_snapshot = (source_stat.st_dev, source_stat.st_ino,
                       source_stat.st_size, source_stat.st_mtime_ns)
    configure_environment()
    import wandb
    if wandb.__version__ != '0.24.2':
        raise RuntimeError(f'Journal reader was checked for wandb 0.24.2; installed version is {wandb.__version__}')
    from wandb.sdk.internal.datastore import DataStore
    from wandb.proto.wandb_internal_pb2 import Record

    lock = (ROOT / f'runtime_cache/live_metrics_{SOURCE_ID}.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('A live monitor for this run is already running')
    follower = JournalFollower(source, DataStore)
    run = None
    stopped = False
    complete = False
    handlers = {}
    def request_stop(_signal, _frame):
        nonlocal stopped
        stopped = True
    try:
        # Validate source header before any network writes.
        for _ in range(100):
            data = follower.read()
            if data is None:
                raise RuntimeError('No complete source RunRecord found')
            record = Record()
            record.ParseFromString(data)
            if record.WhichOneof('record_type') == 'run':
                if record.run.run_id != SOURCE_ID or record.run.display_name != EXPECTED_NAME:
                    raise RuntimeError('Journal does not belong to the expected LAFAN1-40 experiment')
                original_config = source_configuration(record.run.config)
                break
        else:
            raise RuntimeError('No source RunRecord in the journal header')
        settings = wandb.Settings(
            console='off', x_disable_stats=True, x_disable_meta=True,
            symlink=False, init_timeout=60,
        )
        # Use a separately named destination project, retaining the source ID.
        # New destination: backfill from step zero. Existing destination run:
        # resume and skip its already uploaded prefix. The old shared project's
        # record is not modified or deleted.
        run = wandb.init(entity='atom01', project=args.project, id=SOURCE_ID,
                         name=EXPECTED_NAME, config=original_config,
                         resume='allow', mode='online', dir=str(ROOT), settings=settings)
        next_step = int(run.step)
        run.config.update({'live_metrics_bridge': {
            'source_journal': str(source), 'scalar_metrics_only': True,
            'source_pid': args.training_pid,
            'note': 'Training remains offline; this observer appends new source steps. It does not change training parameters.',
        }}, allow_val_change=True)
        run.summary['Monitor/status'] = 'backfilling' if args.backfill_only else 'following'
        # The user confirmed this frontend prefix. Older SDKs may print an
        # app.forge.coreweave.com URL that does not open in their browser.
        display_url = f'https://forge.coreweave.com/wandb/atom01/{args.project}/runs/{SOURCE_ID}'
        print(f'[ONLINE] {display_url}', flush=True)
        print(f'[FOLLOW] {source}', flush=True)
        print(f'[RESUME] Online next step is {next_step}; older source rows will be skipped.', flush=True)
        print('[INFO] This process does not signal or modify training. Ctrl+C stops only this monitor.', flush=True)
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, request_stop)
        rows_sent = 0
        latest = next_step - 1
        last_display = time.monotonic()
        process_ended = None
        last_row = {}
        source_rows = 0
        source_last_step = -1
        source_gaps = 0
        def check_backfill_snapshot():
            current = source.stat()
            if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) != source_snapshot:
                raise RuntimeError('Source changed during backfill. Retry after its writer has stopped.')
        while not stopped:
            data = follower.read()
            if data is None:
                if args.backfill_only:
                    check_backfill_snapshot()
                    print('[END] Reached the end of the available complete offline records.', flush=True)
                    break
                if training_identity(args.training_pid) != source_process:
                    if process_ended is None:
                        process_ended = time.monotonic()
                    if time.monotonic() - process_ended >= 30:
                        print('[END] Source training process ended; final complete records have been read.', flush=True)
                        break
                if time.monotonic() - last_display >= 60:
                    print(f'[LIVE] latest source log iteration={latest}; newly queued rows={rows_sent}; waiting for complete new records.', flush=True)
                    last_display = time.monotonic()
                time.sleep(2)
                continue
            record = Record()
            record.ParseFromString(data)
            kind = record.WhichOneof('record_type')
            if kind == 'history':
                step, row = history_row(record.history)
                if step < source_last_step:
                    raise RuntimeError('Source steps move backwards; refusing an ambiguous replay')
                if step > source_last_step:
                    source_gaps += step - source_last_step - 1
                source_rows += 1
                source_last_step = step
                last_row = row
                if step < next_step:
                    continue
                # commit=True preserves the original step and flushes one row.
                run.log(row, step=step, commit=True)
                latest, next_step = step, step + 1
                rows_sent += 1
                last_row = row
                if rows_sent == 1 or time.monotonic() - last_display >= 30:
                    print(f'[LIVE] source log iteration={step}; queued={rows_sent}; mean_reward={row.get("Train/mean_reward", "not yet available")}', flush=True)
                    last_display = time.monotonic()
            elif kind == 'final':
                complete = True
                print('[END] Original W&B journal reached its final record.', flush=True)
                break
            # Config, console, system stats, artifacts and media are not relayed.
        if args.backfill_only:
            check_backfill_snapshot()
            if source_rows == 0:
                raise RuntimeError('No complete metric history rows were found in the source')
        run.summary['Monitor/status'] = ('detached' if stopped else 'offline_backfill_complete') if args.backfill_only else ('source_finished' if complete else ('detached' if stopped else 'source_process_ended'))
        run.summary['Monitor/source_last_log_iteration'] = source_last_step
        run.summary['Monitor/rows_queued_this_session'] = rows_sent
        run.summary['Monitor/source_history_rows_read'] = source_rows
        run.summary['Monitor/source_missing_step_count'] = source_gaps
        run.summary['Monitor/source_final_record_present'] = complete
        if args.backfill_only:
            run.summary['Monitor/training_completion_verified'] = False
            print(f'[BACKFILL] source rows={source_rows}; last source step={source_last_step}; newly queued rows={rows_sent}; missing source steps={source_gaps}.', flush=True)
            print('[INFO] This completes available metric uploads, not the training budget. Missing terminal output cannot be reconstructed.', flush=True)
        if last_row:
            print(f'[LAST] log iteration={source_last_step}; mean_reward={last_row.get("Train/mean_reward", "not yet available")}', flush=True)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        follower.close()
        if run is not None:
            # W&B persists its online queue locally too. Network delivery may lag.
            run.finish()
        lock.close()


if __name__ == '__main__':
    main()
