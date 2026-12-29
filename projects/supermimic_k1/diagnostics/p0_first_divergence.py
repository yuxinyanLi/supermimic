#!/usr/bin/env python3
"""P0：只读分析已有逐帧跟踪曲线与 32 步想象轨迹。

在服务器项目根目录运行：
    python3 diagnostics/p0_first_divergence.py
可选 --write 把机器可读结果写到 diagnostics/p0_first_divergence_summary.json。

不加载模型、不运行 MuJoCo、不更新任何权重。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RUNS = {
    "transfer(partial)": "reward_signal_partial_85_14_v11_20261223_202708_842235",
    "scratch": "reward_signal_scratch_85_14_v11_20261223_202955_243370",
}
EARLIER_NO_GRADIENT = {
    "transfer(partial)": "reward_signal_partial_85_14_v11_20261223_201550_887140",
    "scratch": "reward_signal_scratch_85_14_v11_20261223_201655_924533",
}


def load_curve(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    times = [float(r["reference_time_s"]) for r in rows]
    errs = [float(r["root_orientation_deg"]) for r in rows]
    return times, errs


def value_at(times, errs, t):
    """Nearest 50 Hz frame (ties arbitrary)."""
    i = min(range(len(times)), key=lambda k: abs(times[k] - t))
    return errs[i]


def first_sustained(times, errs, thr, start_t, frames=5):
    """First frame with err>=thr for `frames` consecutive frames (0.02s each)."""
    for i in range(len(times)):
        if times[i] < start_t:
            continue
        if i + frames <= len(times) and all(e >= thr for e in errs[i : i + frames]):
            return i
    return None


def extract_curve_stats(times, errs):
    out = {"n_frames": len(times), "last_time_s": times[-1]}
    out["max_before_9s"] = {"deg": max(errs[i] for i, t in enumerate(times) if t < 9.0)}
    out["max_before_9s"]["time_s"] = times[max((i for i, t in enumerate(times) if t < 9.0), key=lambda i: errs[i])]
    for thr in (10, 15, 20, 30, 45, 60, 90, 120, 150):
        first_any = next((i for i, e in enumerate(errs) if e >= thr), None)
        first_after9 = next((i for i in range(len(times)) if times[i] >= 9.0 and errs[i] >= thr), None)
        sustained = first_sustained(times, errs, thr, 9.0, 5)
        out[f"thr_{thr}"] = {
            "first_any_s": None if first_any is None else times[first_any],
            "first_any_deg": None if first_any is None else errs[first_any],
            "first_after_9s": None if first_after9 is None else (times[first_after9], errs[first_after9]),
            "first_sustained_after_9s": None
            if sustained is None
            else (times[sustained], errs[sustained]),
        }
    # sampling every 0.1 s around the onset
    out["around_onset"] = {
        f"{t:.1f}": round(value_at(times, errs, t), 3)
        for t in [9.0 + 0.1 * k for k in range(31)]
    }
    # largest 0.1s, 0.2s, 0.5s increase (after 9.0 s)
    for win in (0.1, 0.2, 0.5):
        k = int(round(win / 0.02))
        pairs = [
            ((errs[i + k] - errs[i]) / (times[i + k] - times[i]), times[i], errs[i], times[i + k], errs[i + k])
            for i in range(len(times) - k)
            if times[i] >= 9.0
        ]
        speed, t0, e0, t1, e1 = max(pairs)
        out[f"max_rise_per_s_win_{win}s"] = {"speed_deg_per_s": speed, "from": (t0, e0), "to": (t1, e1)}
    return out


def extract_imagined_stats(g):
    out = []
    for s in g["samples"]:
        steps = s["imagined_steps"]
        by_step = {int(d["imagined_step"]): d for d in steps}
        def at(step, key):
            return by_step[step][key]
        m = s["metrics"]
        out.append(
            {
                "time_s": s["reference_time_s"],
                "native_root_ori_deg": s["native_root_orientation_deg"],
                "ori_deg_at_step": [round(at(k, "root_orientation_deg"), 3) for k in (1, 4, 8, 16, 24, 32)],
                "root_kernel_at_step": [float(f"{at(k, 'root_kernel'):.4g}") for k in (1, 8, 16, 24, 32)],
                "survival_at_step": [round(at(k, "survival_before"), 4) for k in (1, 8, 16, 24, 32)],
                "max_termination_probability": max(at(k, "termination_probability") for k in range(1, 33)),
                "root_ori_gradient_norm": m["root_orientation"]["gradient_norm"],
                "orientation_combined_gradient_norm": m["orientation_combined"]["gradient_norm"],
                "critic_gradient_norm": m["critic_bootstrap"]["gradient_norm"],
                "total_gradient_norm": m["total"]["gradient_norm"],
                "root_ori_reward_value": m["root_orientation"]["value"],
            }
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    root = Path("/mnt/data/code_lyxy2/projects/supermimic_k1")
    summary = {"curve": {}, "imagined": {}, "earlier_run_consistency": {}}
    for label, name in RUNS.items():
        times, errs = load_curve(root / "diagnostics" / name / "native_tracking.csv")
        summary["curve"][label] = extract_curve_stats(times, errs)
        g = json.loads((root / "diagnostics" / name / "gradient_results.json").read_text())
        summary["imagined"][label] = extract_imagined_stats(g)
        other_name = EARLIER_NO_GRADIENT[label]
        t2, e2 = load_curve(root / "diagnostics" / other_name / "native_tracking.csv")
        n = min(len(times), len(t2))
        summary["earlier_run_consistency"][label] = {
            "n": len(times),
            "n2": len(t2),
            "max_abs_diff": max(abs(errs[i] - e2[i]) for i in range(n)) if len(times) == len(t2) else None,
            "same_len": len(times) == len(t2),
        }
    for label, c in summary["curve"].items():
        print("=" * 100)
        print(label, "| frames", c["n_frames"], "| max_before9", c["max_before_9s"])
        for thr in (10, 15, 20, 30, 45, 60, 90, 120, 150):
            d = c[f"thr_{thr}"]
            print(f" thr {thr:>3}: first_any={d['first_any_s']} deg={d['first_any_deg']} | after9={d['first_after_9s']} | sustained5={d['first_sustained_after_9s']}")
        for win in (0.1, 0.2, 0.5):
            print(f" max_rise_{win}s:", c[f"max_rise_per_s_win_{win}s"])
        print(" values 9.0->12.0 every .1 s:")
        print("  " + " ".join(f"{k}:{v}" for k, v in c["around_onset"].items()))
    for label, rows in summary["imagined"].items():
        print("=" * 100)
        print(label, "| imagined 32-step diagnostics")
        print(" time startErr | ori_deg @1,4,8,16,24,32 | root_kernel @1,8,16,24,32 | surv @1,8,16,24,32 | maxTerm | gRoot gOrient gCritic gTotal")
        for r in rows:
            print(f" {r['time_s']:>5} {r['native_root_ori_deg']:>7.2f} | {r['ori_deg_at_step']} | {r['root_kernel_at_step']} | {r['survival_at_step']} | {r['max_termination_probability']:.2e} | {r['root_ori_gradient_norm']:.3f} {r['orientation_combined_gradient_norm']:.3f} {r['critic_gradient_norm']:.3f} {r['total_gradient_norm']:.3f}")
    print("=" * 100)
    print("earlier_run_consistency", summary["earlier_run_consistency"])
    if args.write:
        path = root / "diagnostics" / "p0_first_divergence_summary.json"
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[WROTE]", path)


if __name__ == "__main__":
    main()
