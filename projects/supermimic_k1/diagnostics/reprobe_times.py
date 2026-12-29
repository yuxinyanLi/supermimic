#!/usr/bin/env python3
"""Small reproducibility re-probe at three times that were present in the first audit."""
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path("/mnt/data/code_lyxy2/projects/supermimic_k1")
TIMES = ["10.0", "10.5", "11.0"]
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
        log = PROJECT / "diagnostics" / f"reprobe_{group}.log"
        with log.open("w", encoding="utf-8") as stream:
            print(f"[START_GROUP] {group} times={','.join(TIMES)} log={log}", flush=True)
            env = dict(os.environ, PYTHONFAULTHANDLER="1")
            proc = subprocess.Popen(
                [sys.executable, "-u", "-c", PROGRAM, "--group", group, "--gpu", "1",
                 "--times", *TIMES], cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT, env=env)
            print(f"[PID] {proc.pid}", flush=True)
            code = proc.wait()
        print(f"[END_GROUP] {group} code={code}", flush=True)
        if code != 0:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
