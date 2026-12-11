"""Prepare the 40 G1 LAFAN1 clips with the pinned, installed mjlab converter.

Uses CPU only. Creates data/lafan1_g1_full40/{csv,npz,manifest.json}.
Does not edit repository source, call wandb, install packages, or start training.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

SM_REV = "5fb92297ab4fe3d86629d9f0c635334791bb0d5f"
MJ_REV = "379c55e88b1dec73f93943e524a879b2ebbf45c5"
DATA_REV = "07ff8845a94d59d4195a8ac04fe918d4e6338239"
EXPECTED_ROOT = Path("/mnt/data/code_lyxy2/supermimic_ws/supermimic")
# The pinned Git-blob index is embedded below by the packaging step.
SOURCE_INDEX = {'dance1_subject1.csv': {'git_blob': '39fa52d7a5e4629ce619088d42ffa29c797136ff', 'size': 1348661}, 'dance1_subject2.csv': {'git_blob': 'c3be5fdfc1b07040a724897941a4f2637f01e8c6', 'size': 1352694}, 'dance1_subject3.csv': {'git_blob': 'd6e640f963b4b05dbd6693e29d19cf744befe230', 'size': 1349707}, 'dance2_subject1.csv': {'git_blob': '80b357da3e4c7bdd05028f83f42fee7e7d0dabcf', 'size': 2313604}, 'dance2_subject2.csv': {'git_blob': '631e3023dbf75b62b0d22284b3f1fccc693cca40', 'size': 2321777}, 'dance2_subject3.csv': {'git_blob': 'debed6a386d55114a3e3ab0cb64c3609144eb9c4', 'size': 2313921}, 'dance2_subject4.csv': {'git_blob': '53fc58e32dbe273cd6cd89024af648ba907bfefe', 'size': 2315855}, 'dance2_subject5.csv': {'git_blob': 'be760ccb0f34130e9d5ffd24c9bd4ca28fbeb8f8', 'size': 2314214}, 'fallAndGetUp1_subject1.csv': {'git_blob': '8dbdc1ea04fb913b56812bb652ce43126cce0492', 'size': 1725253}, 'fallAndGetUp1_subject4.csv': {'git_blob': '4ad003c4801ce369c08caee0ad6e7ec637838c5a', 'size': 1723485}, 'fallAndGetUp1_subject5.csv': {'git_blob': 'c980412c22b65b841b4f4276b1b1d498c25db24f', 'size': 1725138}, 'fallAndGetUp2_subject2.csv': {'git_blob': 'b05c5c6acaef13614a760a0256e4ec0c733aaaf4', 'size': 1677557}, 'fallAndGetUp2_subject3.csv': {'git_blob': '5ec93f48d53c4f3d3e1e6a977f667d0dc4f5d094', 'size': 1678683}, 'fallAndGetUp3_subject1.csv': {'git_blob': 'fdf044cc66175af754aefa79419cb78499a2ec46', 'size': 1043143}, 'fight1_subject2.csv': {'git_blob': '86a45177fe39e00fba491cfe3572ac3bdfdaa805', 'size': 2524033}, 'fight1_subject3.csv': {'git_blob': 'dac8b818829a45ab33afd74069e96f0bc78b91a2', 'size': 2512647}, 'fight1_subject5.csv': {'git_blob': '28a00f033ba3b75d1bf980ee4e2979febd089cce', 'size': 2531701}, 'fightAndSports1_subject1.csv': {'git_blob': '6df4e0cedf4fa2c88780ea4e12cc3b31c7dcd31a', 'size': 2521797}, 'fightAndSports1_subject4.csv': {'git_blob': '1335d45a7e5ed60600a58a986d8bbaadd89f0d34', 'size': 2516936}, 'jumps1_subject1.csv': {'git_blob': '7c4db6f73342d7abc85a4a2dcdd2cb64a5568a16', 'size': 2502300}, 'jumps1_subject2.csv': {'git_blob': 'ea3ec9e05cfb7b51a0f5c924f583f12b6e99adf5', 'size': 2501224}, 'jumps1_subject5.csv': {'git_blob': 'e452813679c567445c1fd07b97075f4d876d9e7e', 'size': 2509391}, 'run1_subject2.csv': {'git_blob': '3423047cc2556bef5670e3e328fc1be5912b1db2', 'size': 2445458}, 'run1_subject5.csv': {'git_blob': '666cd6f5fcbfba80bc35b16ffcb7fecaa9187349', 'size': 2439981}, 'run2_subject1.csv': {'git_blob': '3b0a36091f3a365666ef5260de8b5e5c8d7fa757', 'size': 2509227}, 'run2_subject4.csv': {'git_blob': '444f97fe610be4df188213be2b5b4f96ac01ef97', 'size': 2510023}, 'sprint1_subject2.csv': {'git_blob': '7891cacd29e90586a243d1bfa82ccee2343076da', 'size': 2803922}, 'sprint1_subject4.csv': {'git_blob': 'c2d9d0e8f43e6faed64577bc5e33caa2b22ae96d', 'size': 2790147}, 'walk1_subject1.csv': {'git_blob': '92aeee0db917618f3075fad348473217b9675f4e', 'size': 2670866}, 'walk1_subject2.csv': {'git_blob': 'd6c1d4f2b2efb2b61904f8dcde442e4f1b79cf9c', 'size': 2679529}, 'walk1_subject5.csv': {'git_blob': '72172bbe357667b944f0dd7797521b0e7eb3b77e', 'size': 2666583}, 'walk2_subject1.csv': {'git_blob': '236ac2566f57c3baa613a1447030b7f65fed826a', 'size': 2435737}, 'walk2_subject3.csv': {'git_blob': 'f2b4426033d4905caa543982f0b4c9d0336019ae', 'size': 2434750}, 'walk2_subject4.csv': {'git_blob': 'cd64ab686f4948276d870ec2064affda182ac6af', 'size': 2437156}, 'walk3_subject1.csv': {'git_blob': '9349cdacb752f3adfa1307ad59275a62124863c9', 'size': 2516748}, 'walk3_subject2.csv': {'git_blob': 'c9f80b0e833f7955c13d15e0b0575f70f191936b', 'size': 2534462}, 'walk3_subject3.csv': {'git_blob': '52b97ab8cec8d51251de79b864ecb3fa29b256f6', 'size': 2524188}, 'walk3_subject4.csv': {'git_blob': '3b12c4732683406f132d698479c17d2bea4b3bbd', 'size': 2519731}, 'walk3_subject5.csv': {'git_blob': '6a96d7817d28ce4afe1eb633a5f9c7da1fa860a7', 'size': 2557372}, 'walk4_subject1.csv': {'git_blob': 'adaa10ba74402bfafaf9395a0a9b7d6226b1ecce', 'size': 1687675}}
FIELDS = {
    "joint_pos": "motion_dof_poss",
    "joint_vel": "motion_dof_vels",
    "root_pos_w": "motion_base_poss",
    "root_quat_w": "motion_base_rots",
    "root_lin_vel_w": "motion_base_lin_vels",
    "root_ang_vel_w": "motion_base_ang_vels",
}


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True
    ).strip()


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def git_blob(blob: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()


def create_atomic(path: Path, blob: bytes) -> None:
    """Publish a complete file exclusively; never replace an existing path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".prepare-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)  # Atomic, fails if the destination exists.
    finally:
        os.unlink(temporary)


def converter_joint_names(source: str) -> list[str]:
    calls = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "MotionLoader"
    ]
    if len(calls) != 1:
        raise RuntimeError("Expected exactly one official MotionLoader call.")
    values = [kw.value for kw in calls[0].keywords if kw.arg == "joint_names"]
    if len(values) != 1:
        raise RuntimeError("Cannot resolve the official joint order.")
    names = ast.literal_eval(values[0])
    if not isinstance(names, list) or len(names) != 29 or len(set(names)) != 29:
        raise RuntimeError("Expected 29 unique G1 joints.")
    return names


def validate_csv(np, blob: bytes, expected: dict):
    if len(blob) != expected["size"] or git_blob(blob) != expected["git_blob"]:
        raise ValueError("CSV content does not match the pinned public dataset.")
    raw = np.loadtxt(io.BytesIO(blob), delimiter=",", ndmin=2)
    if raw.shape[0] < 2 or raw.shape[1] != 36 or not np.isfinite(raw).all():
        raise ValueError("Expected a finite, headerless G1 CSV with 36 columns.")
    if not np.allclose(np.linalg.norm(raw[:, 3:7], axis=1), 1.0, atol=0.01):
        raise ValueError("CSV root quaternion norms are invalid; no automatic repair.")
    return raw


def validate_npz(np, data: dict, names: list[str], frames: int) -> None:
    if set(data) != set(FIELDS) | {"fps", "joint_names"}:
        raise ValueError("Unexpected NPZ schema.")
    if float(data["fps"].item()) != 50.0 or data["joint_names"].tolist() != names:
        raise ValueError("Wrong sample rate or joint order.")
    widths = {"joint_pos": 29, "joint_vel": 29, "root_quat_w": 4}
    for key in FIELDS:
        values = data[key]
        if values.shape != (frames, widths.get(key, 3)) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key}: {values.shape}")
    if not np.allclose(np.linalg.norm(data["root_quat_w"], axis=1), 1.0, atol=0.01):
        raise ValueError("Converted root quaternion norms are invalid.")


def main() -> None:
    if len(sys.argv) != 1:
        raise SystemExit("Run this script without arguments from the SuperMimic root.")
    root = Path.cwd().resolve()
    if root != EXPECTED_ROOT.resolve():
        raise SystemExit(f"Run from {EXPECTED_ROOT}; current directory is {root}")
    if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != (root / ".venv").resolve():
        raise SystemExit("Use this project's .venv/bin/python.")
    for repo, revision in ((root, SM_REV), (root.parent / "mjlab_research", MJ_REV)):
        if git(repo, "rev-parse", "HEAD") != revision:
            raise SystemExit(f"Unexpected repository revision: {repo}")
        if git(repo, "diff", "HEAD", "--name-only"):
            raise SystemExit(f"Tracked source has changes: {repo}; review before converting.")
    if not isinstance(SOURCE_INDEX, dict) or len(SOURCE_INDEX) != 40:
        raise SystemExit("The script is missing its pinned 40-clip source index.")

    # Process-local resource limits; no environment or dependency installation.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    import requests
    import torch
    from mjlab.scripts import csv_to_npz as converter

    torch.set_num_threads(2)
    actual_converter = Path(inspect.getfile(converter)).resolve()
    expected_converter = (
        root.parent / "mjlab_research/src/mjlab/scripts/csv_to_npz.py"
    ).resolve()
    if actual_converter != expected_converter:
        raise SystemExit(f"Unexpected imported converter: {actual_converter}")
    names = converter_joint_names(inspect.getsource(converter.main))
    dest = root / "data/lafan1_g1_full40"
    manifest_path = dest / "manifest.json"
    records = []
    print("Preparing all 40 clips on CPU; no training or W&B upload.", flush=True)

    with requests.Session() as session:
        for number, (filename, expected) in enumerate(sorted(SOURCE_INDEX.items()), 1):
            csv_path = dest / "csv" / filename
            npz_path = dest / "npz" / (Path(filename).stem + ".npz")
            previous = root / "data/lafan1_g1" / filename
            print(f"[{number:02d}/40] {filename}", flush=True)
            if csv_path.exists():
                blob = csv_path.read_bytes()
            elif previous.is_file():
                blob = previous.read_bytes()
            else:
                url = (
                    "https://huggingface.co/datasets/"
                    "lvhaidong/LAFAN1_Retargeting_Dataset/resolve/"
                    f"{DATA_REV}/g1/{filename}"
                )
                for attempt in range(3):
                    try:
                        response = session.get(url, timeout=(20, 120))
                        response.raise_for_status()
                        blob = response.content
                        break
                    except requests.RequestException:
                        if attempt == 2:
                            raise
                        time.sleep(2 * (attempt + 1))
            raw = validate_csv(np, blob, expected)
            if not csv_path.exists():
                create_atomic(csv_path, blob)
            motion = converter.MotionLoader(
                motion_file=str(csv_path), joint_names=names,
                input_fps=30.0, output_fps=50.0, device="cpu",
            )
            data = {key: getattr(motion, attr).cpu().numpy() for key, attr in FIELDS.items()}
            data.update(fps=np.array([50.0]), joint_names=np.array(names))
            frames = math.floor((len(raw) - 1) * 50 / 30 + 1e-6) + 1
            validate_npz(np, data, names, frames)
            if npz_path.exists():
                with np.load(npz_path, allow_pickle=False) as saved:
                    old = {key: saved[key] for key in saved.files}
                validate_npz(np, old, names, frames)
                if any(not np.array_equal(old[key], data[key]) for key in data):
                    raise ValueError(f"Existing NPZ differs from current official conversion: {npz_path}")
                print("  Existing NPZ verified; left unchanged.", flush=True)
            else:
                buffer = io.BytesIO()
                np.savez(buffer, **data)
                create_atomic(npz_path, buffer.getvalue())
            records.append({
                "name": Path(filename).stem,
                "csv": str(csv_path.relative_to(dest)),
                "npz": str(npz_path.relative_to(dest)),
                "csv_sha256": sha256(blob),
                "csv_git_blob": git_blob(blob),
                "npz_sha256": sha256(npz_path.read_bytes()),
                "input_frames": len(raw), "output_frames": frames,
            })
            print(f"  OK: {len(raw)} frames at 30 Hz -> {frames} frames at 50 Hz", flush=True)

    actual = {p.name for p in (dest / "npz").glob("*.npz")}
    expected_names = {Path(p).stem + ".npz" for p in SOURCE_INDEX}
    if actual != expected_names:
        raise ValueError(f"Unexpected NPZ inventory: extra={actual - expected_names}, missing={expected_names - actual}")
    manifest = {
        "dataset": "lvhaidong/LAFAN1_Retargeting_Dataset", "dataset_revision": DATA_REV,
        "robot": "G1", "input_fps": 30, "output_fps": 50,
        "supermimic_revision": SM_REV, "mjlab_revision": MJ_REV,
        "converter_sha256": sha256(actual_converter.read_bytes()),
        "joint_names": names, "clip_count": len(records), "clips": records,
        "validation_scope": "format, provenance, numeric validity; not dynamic tracking performance",
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Existing manifest differs; it has not been overwritten.")
    else:
        create_atomic(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode())
    hours = sum(row["input_frames"] - 1 for row in records) / 30 / 3600
    print(f"\nSUCCESS: 40/40 clips; source duration {hours:.4f} hours", flush=True)
    print(f"Motion files: {dest / 'npz'}")
    print(f"Manifest: {manifest_path}")
    print("No training was started. No source files or existing data were overwritten.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
