#!/usr/bin/env python3
"""Read-only validation of source paths, checkpoint hashes and motion file presence."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT.parent.parent

def resolve(value):
    if not value: return None
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--paths",default="configs/local_paths.json")
    args=ap.parse_args()
    failures=[]
    print("READ-ONLY PRE-FLIGHT — no training")
    print("workspace:", WS)
    for part in ("supermimic","mjlab_research"):
        p=WS / part
        print("PASS" if p.is_dir() else "BLOCK",part,p)
        if not p.is_dir(): failures.append(part)
    config=resolve(args.paths)
    if config is None or not config.is_file():
        print("BLOCK local_paths configuration missing; copy example and fill true paths")
        return 2
    try: d=json.loads(config.read_text(encoding="utf-8"))
    except (ValueError,OSError) as exc:
        print("BLOCK invalid configuration:",exc)
        return 2
    baseline=resolve(d.get("baseline_run_dir"))
    if not baseline or not baseline.is_dir():
        print("BLOCK best8192 baseline run directory not found")
        failures.append("baseline")
    else:
        for name,key in (("actor.pt","expected_actor_sha256"),("world_model.pt","expected_world_model_sha256")):
            p=baseline / name
            if not p.is_file() or p.stat().st_size==0:
                print("BLOCK missing model",p)
                failures.append(name)
                continue
            checksum=sha256(p)
            print("PASS",name,"bytes",p.stat().st_size,"sha256",checksum)
            expected=d.get(key)
            if expected and expected.lower()!=checksum:
                print("BLOCK hash mismatch",name)
                failures.append(key)
            if not expected:
                print("VERIFY confirm this checkpoint belongs to same best8192 run")
    for label in ("gmr_motion_a_npz","gmr_motion_b_npz"):
        p=resolve(d.get(label))
        if not p or not p.is_file() or p.suffix.lower()!=".npz":
            print("BLOCK motion path missing",label,p)
            failures.append(label)
        else:
            print("PASS",label,"bytes",p.stat().st_size,"sha256",sha256(p))
    print("NOT READY" if failures else "PREFLIGHT PATH CHECK PASSED — still needs NPZ and physics validation")
    print("No training started")
    return 2 if failures else 0

if __name__=="__main__":
    raise SystemExit(main())
