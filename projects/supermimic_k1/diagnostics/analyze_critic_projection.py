#!/usr/bin/env python3
"""只读分析 K1 奖励/梯度诊断：Critic 末端价值项的梯度投影。

在训练服务器上，从项目根目录运行：
    python3 analysis/analyze_critic_projection.py
或把本文件放到服务器任意位置并传 --root。

不训练、不改权重、不运行 MuJoCo。只读 diagnostics/*/gradient_results.json。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

GROUPS = {
    "迁移组 partial": "reward_signal_partial_85_14_v11_20261223_202708_842235",
    "从零组 scratch": "reward_signal_scratch_85_14_v11_20261223_202955_243370",
}

HEADLINE_TIMES = (10.5, 11.0, 15.0, 21.0)


def analyze(root: Path) -> dict:
    out = {}
    for label, folder in GROUPS.items():
        path = root / "diagnostics" / folder / "gradient_results.json"
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not data.get("completed"):
            raise RuntimeError(f"{label} 的诊断未完成：{path}")
        rows = []
        for sample in data["samples"]:
            m = sample["metrics"]
            total, critic = m["total"], m["critic_bootstrap"]
            nt, nc = total["gradient_norm"], critic["gradient_norm"]
            ct = total["cosine_to_root_correction"]
            cc = critic["cosine_to_root_correction"]
            if ct is None or (nc > 0 and cc is None):
                rows.append({"time_s": sample["reference_time_s"], "defined": False})
                continue
            cc = 0.0 if cc is None else cc
            between = critic["cosine_to_total"] or 0.0
            # total = rest + critic，所以 rest = total - critic。
            rest_norm_sq = max(0.0, nt * nt + nc * nc - 2.0 * nt * nc * between)
            rest_norm = math.sqrt(rest_norm_sq)
            projection_total = nt * ct
            projection_critic = nc * cc
            projection_rest = projection_total - projection_critic
            without = projection_rest / rest_norm if rest_norm > 1e-12 else None
            rows.append(
                {
                    "time_s": sample["reference_time_s"],
                    "defined": True,
                    "native_root_orientation_deg": sample.get("native_root_orientation_deg"),
                    "total_norm": nt,
                    "critic_norm": nc,
                    "total_to_correction": ct,
                    "critic_to_correction": cc,
                    "critic_to_total": critic.get("cosine_to_total"),
                    "critic_projection_on_correction": projection_critic,
                    "total_projection_on_correction": projection_total,
                    "rest_projection_on_correction": projection_rest,
                    "rest_norm": rest_norm,
                    "without_critic_to_correction": without,
                    "delta_cosine_when_removing_critic": (
                        None if without is None else without - ct
                    ),
                    "clipped_total_to_correction": m.get("clipped_total", {}).get(
                        "cosine_to_root_correction"
                    ),
                }
            )
        rows.sort(key=lambda r: (r["time_s"] is None, r["time_s"]))
        out[label] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        default="/mnt/data/code_lyxy2/projects/supermimic_k1",
        help="项目根目录（包含 diagnostics 和 runs）",
    )
    ap.add_argument("--all", action="store_true", help="打印所有样点，而不只是重点时刻")
    ap.add_argument("--save", action="store_true", help="另存 critic_projection_summary.json 到项目根目录")
    args = ap.parse_args()
    root = Path(args.root)
    result = analyze(root)
    for label, rows in result.items():
        print(f"\n【{label}】{len(rows)} 个样点")
        print("time_s  pose_err_deg  with_critic  without_critic  critic_proj  critic_to_total  rest_norm")
        for r in rows:
            if not args.all and r["time_s"] not in HEADLINE_TIMES:
                continue
            if not r.get("defined"):
                print(f"{r['time_s']:>6}  纠正方向无法定义")
                continue
            print(
                f"{r['time_s']:>6}  {r['native_root_orientation_deg']:>12.2f}"
                f"  {r['total_to_correction']:>10.4f}  {r['without_critic_to_correction']:>13.4f}"
                f"  {r['critic_projection_on_correction']:>11.4f}"
                f"  {r['critic_to_total'] or 0.0:>15.4f}"
                f"  {r['rest_norm']:>9.4f}"
            )
        defined = [r for r in rows if r.get("defined")]
        if defined:
            neg = [r["time_s"] for r in defined if r["critic_projection_on_correction"] < 0]
            improved = [
                r["time_s"]
                for r in defined
                if r["without_critic_to_correction"] is not None
                and r["without_critic_to_correction"] > r["total_to_correction"] + 1e-4
            ]
            print(f"  负投影样点({len(neg)}): {neg}")
            print(f"  去掉后一致度提高的样点({len(improved)}): {improved}")
    if args.save:
        path = root / "diagnostics" / "critic_projection_summary.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[SAVED] {path}")


if __name__ == "__main__":
    main()
