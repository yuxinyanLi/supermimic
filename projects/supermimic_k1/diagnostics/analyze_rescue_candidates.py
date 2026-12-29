#!/usr/bin/env python3
"""Summarize additive wide-kernel rescue counterfactual gradients."""
from __future__ import annotations
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("/mnt/data/code_lyxy2/projects/supermimic_k1")
GROUPS = ("partial", "scratch")


def newest(group):
    out = []
    for path in (ROOT / "diagnostics").glob(f"reward_rescue_{group}_85_14_v11_*"):
        p = path / "gradient_results.json"
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        if data.get("completed"):
            out.append((p.stat().st_mtime, path, data))
    if not out:
        raise FileNotFoundError(group)
    return max(out, key=lambda x: x[0])[1:]


all_rows = []
for group in GROUPS:
    path, data = newest(group)
    print(f"\n=== {group}: {path.name}, {len(data['samples'])} samples")
    for sample in data["samples"]:
        m = sample["metrics"]
        base_cos = m["total"]["cosine_to_root_correction"]
        base_norm = m["total"]["gradient_norm"]
        for c in m["rescue_candidates"]:
            all_rows.append({
                "group": group, "time_s": sample["reference_time_s"],
                "pose_err_deg": sample["native_root_orientation_deg"],
                "sigma": c["sigma"], "alpha": c["alpha"],
                "baseline_cos": base_cos, "candidate_cos": c["candidate_cosine_to_correction"],
                "delta_cos": c["candidate_cosine_to_correction"] - base_cos,
                "baseline_norm": base_norm, "candidate_norm": c["candidate_total_norm"],
                "norm_ratio": c["candidate_total_norm"] / base_norm,
                "extra_norm": c["extra_gradient_norm"],
                "extra_cos": c["extra_cosine_to_correction"],
            })
    keys = sorted({(r["sigma"], r["alpha"]) for r in all_rows if r["group"] == group})
    print(" sigma alpha | meanBaseCos meanCandCos meanDelta  #imp>0.02 #hurt<-0.02 worstDelta meanNormRatio")
    for sig, alpha in keys:
        rr = [r for r in all_rows if r["group"] == group and r["sigma"] == sig and r["alpha"] == alpha]
        mean = lambda xs: sum(xs) / len(xs)
        print(f" {sig:4.1f} {alpha:5.2f} | {mean([r['baseline_cos'] for r in rr]):+10.3f} "
              f"{mean([r['candidate_cos'] for r in rr]):+10.3f} {mean([r['delta_cos'] for r in rr]):+9.3f} "
              f"{sum(r['delta_cos'] > .02 for r in rr):9d} {sum(r['delta_cos'] < -.02 for r in rr):11d} "
              f"{min(r['delta_cos'] for r in rr):+10.3f} {mean([r['norm_ratio'] for r in rr]):12.2f}")

print("\n=== pooled ranking by mean delta cosine across both groups")
keys = sorted({(r["sigma"], r["alpha"]) for r in all_rows})
ranking = []
for sig, alpha in keys:
    rr = [r for r in all_rows if r["sigma"] == sig and r["alpha"] == alpha]
    mean = lambda xs: sum(xs) / len(xs)
    ranking.append((mean([r["delta_cos"] for r in rr]), sig, alpha, rr))
for score, sig, alpha, rr in sorted(ranking, reverse=True):
    mean = lambda xs: sum(xs) / len(xs)
    print(f"sigma={sig} alpha={alpha}: meanDelta={score:+.3f} "
          f"meanCand={mean([r['candidate_cos'] for r in rr]):+.3f} "
          f"improved>0.02={sum(r['delta_cos']>.02 for r in rr)}/{len(rr)} "
          f"hurt<-0.02={sum(r['delta_cos']<-.02 for r in rr)} "
          f"normRatio={mean([r['norm_ratio'] for r in rr]):.2f} "
          f"extraCos={mean([r['extra_cos'] for r in rr]):+.3f}")

out_json = ROOT / "diagnostics" / "rescue_candidate_summary.json"
out_json.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")
out_csv = ROOT / "diagnostics" / "rescue_candidate_summary.csv"
with out_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
    writer.writeheader()
    writer.writerows(all_rows)
print("\n[SAVED]", out_json, out_csv)
