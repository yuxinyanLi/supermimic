#!/usr/bin/env python3
"""Sequential two-arm pilot on GPU 1: modified rescue reward, then near-zero-rescue restart control."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("/mnt/data/code_lyxy2/projects/supermimic_k1")
PY = "/mnt/data/code_lyxy2/supermimic_ws/supermimic/.venv/bin/python"
INIT = "runs/backflip_train_20261222_191529_647391/checkpoints/raw_000048000"
DIAG = ROOT / "diagnostics"


def main():
    sys.stdout.reconfigure(line_buffering=True)
    base = [PY, "-u", "tools/k1_backflip_rescue_trial1.py", "train",
            "--gpu", "1", "--init-checkpoint", INIT,
            "--rescue-sigma", "1.6", "--raw-steps", "2000"]
    history = []
    for name, alpha in (("rescue16", "16.0"), ("restart_control", "1e-30")):
        cmd = base + ["--rescue-alpha", alpha]
        log = DIAG / f"pilot_{name}.log"
        print("[PILOT_START]", name, "alpha", alpha, flush=True)
        start = time.time()
        with log.open("w", encoding="utf-8") as out:
            code = subprocess.call(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PYTHONFAULTHANDLER="1"))
        item = {"name": name, "alpha": float(alpha), "returncode": code,
                "started_unix": start, "finished_unix": time.time(),
                "wall_seconds": time.time() - start, "log": str(log), "cmd": cmd}
        history.append(item)
        (DIAG / f"pilot_{name}.exit.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
        print("[PILOT_EXIT]", json.dumps(item), flush=True)
    (DIAG / "pilot_two_arms_status.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("[PILOT_ALL_DONE]", flush=True)


if __name__ == "__main__":
    main()
