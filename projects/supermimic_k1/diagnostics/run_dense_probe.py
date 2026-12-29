#!/usr/bin/env python3
"""Run the existing frozen-model reward-signal audit at extra sample times on GPU 1.

This is inference only: no optimizer is created, no weights are changed.
Wraps Audit_K1_Reward_Signal.py with donated_buffer=False (required by its
retained-graph multi-objective gradients) and writes one log per group.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path("/mnt/data/code_lyxy2/projects/supermimic_k1")
TIMES = [
    "9.0", "9.5", "9.8", "10.2", "10.4", "10.6", "10.62", "10.64", "10.66",
    "10.68", "10.70", "10.72", "10.74", "10.76", "10.8", "10.85", "10.9", "11.2",
]

PROGRAM = """
import torch._functorch.config as config
config.donated_buffer = False
print('[AUTOGRAD_CONFIG] donated_buffer=False', flush=True)
import runpy
runpy.run_path('tools/Audit_K1_Reward_Signal.py', run_name='__main__')
"""


def main():
    sys.stdout.reconfigure(line_buffering=True)
    for group in ("partial", "scratch"):
        log = PROJECT / "diagnostics" / f"dense_reward_{group}.log"
        with log.open("w", encoding="utf-8") as stream:
            print(f"[START_GROUP] {group} times={','.join(TIMES)} log={log}", flush=True)
            env = dict(os.environ, PYTHONFAULTHANDLER="1")
            proc = subprocess.Popen(
                [sys.executable, "-u", "-c", PROGRAM, "--group", group, "--gpu", "1",
                 "--times", *TIMES],
                cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT, env=env,
            )
            print(f"[PID] {proc.pid}", flush=True)
            code = proc.wait()
        print(f"[END_GROUP] {group} code={code}", flush=True)
        if code != 0:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
