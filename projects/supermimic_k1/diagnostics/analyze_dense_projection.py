#!/usr/bin/env python3
"""Analyze the newest completed dense reward-signal probe for each group."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path("/mnt/data/code_lyxy2/projects/supermimic_k1")
GROUPS = ("partial", "scratch")


def find_latest(group):
    candidates = []
    for path in (ROOT / "diagnostics").glob(f"reward_signal_{group}_85_14_v11_*"):
        result = path / "gradient_results.json"
        if not result.is_file():
            continue
        try:
            data = json.loads(result.read_text())
        except Exception:
            continue
        if data.get("completed") and len(data.get("samples", [])) >= 15:
            candidates.append((result.stat().st_mtime, path, data))
    if not candidates:
        raise FileNotFoundError(f"No completed dense probe for {group}")
    return max(candidates, key=lambda item: item[0])[1:]


def metrics_for(sample):
    m = sample["metrics"]
    total, critic = m["total"], m["critic_bootstrap"]
    nt, nc = total["gradient_norm"], critic["gradient_norm"]
    ct = total["cosine_to_root_correction"]
    cc = critic["cosine_to_root_correction"]
    if ct is None or (nc > 0 and cc is None):
        return None
    cc = cc or 0.0
    between = critic["cosine_to_total"] or 0.0
    rest_sq = max(0.0, nt * nt + nc * nc - 2 * nt * nc * between)
    rest_norm = rest_sq ** 0.5
    proj_c = nc * cc
    proj_rest = nt * ct - proj_c
    without = proj_rest / rest_norm if rest_norm > 1e-12 else None
    return {
        "time_s": sample["reference_time_s"],
        "pose_err_deg": sample["native_root_orientation_deg"],
        "total_norm": nt, "critic_norm": nc,
        "critic_to_correction": cc, "critic_to_total": critic.get("cosine_to_total"),
        "with_critic": ct, "without_critic": without,
        "critic_projection": proj_c,
        "critic_projection_negative": proj_c < 0,
        "orientation_norm": m["orientation_combined"]["gradient_norm"],
        "root_orientation_norm": m["root_orientation"]["gradient_norm"],
    }


out = {}
for group in GROUPS:
    path, data = find_latest(group)
    rows = []
    for sample in data["samples"]:
        row = metrics_for(sample)
        if row is not None:
            rows.append(row)
    rows.sort(key=lambda r: r["time_s"])
    out[group] = {"path": str(path), "rows": rows}
    print(f"\n=== {group}: {path.name} ({len(rows)} samples)")
    print(" time   pose   ct(with)  w/o     delta   c_proj   c_cos   c_to_total  totalN critN orientN")
    for r in rows:
        delta = None if r["without_critic"] is None else r["without_critic"] - r["with_critic"]
        print(f"{r['time_s']:5.2f} {r['pose_err_deg']:7.2f} {r['with_critic']:+8.4f} "
              f"{r['without_critic']:+7.4f} {delta:+7.4f} {r['critic_projection']:+8.3f} "
              f"{r['critic_to_correction']:+7.3f} {r['critic_to_total'] or 0:+.3f} "
              f"{r['total_norm']:7.2f} {r['critic_norm']:6.2f} {r['orientation_norm']:6.3f}")

target = ROOT / "diagnostics" / "dense_critic_projection_summary.json"
target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n[SAVED]", target)
