#!/usr/bin/env python3
"""Read only: display E0/E1/E2 experimental plan."""
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
p = json.loads((root / "configs/experiment_plan.json").read_text(encoding="utf-8"))
print("研究问题:", p["question"])
print("训练任务:", p["task_id"])
print("候选并行环境:", p["training"]["candidate_num_envs"], "（必须核对）")
print("预算:", p["training"]["max_env_transitions"], "（未锁定不得训练）")
for e in p["experiments"]:
    print(e["id"],e["name"],"train=",e["train"],"actor=",e["actor_init"],"WM=",e["world_model_init"],"critic=",e["critic_init"])
print("仅展示配置：未启动训练")
