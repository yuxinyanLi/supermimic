# SuperMimic K1 后空翻项目代码快照

本目录是 2026-12-30 从服务器 `cx@192.168.9.120` 导出的
`/mnt/data/projects_lyxy/code_lyxy2/projects/supermimic_k1` 代码快照。

## 包含内容

- `tools/`：K1 迁移/从零训练入口、独立 MuJoCo sim2sim 评估、原生 Play、
  奖励/控制诊断和实验工具（不含 `*.bak*`、`__pycache__`）。
- `configs/`：K1 retargeting / GMR 配置。
- `k1_sim_config.json`、`source_manifest.json`：K1 模型来源与运行配置。
- `diagnostics/`：P0 定位、Critic 梯度投影、CPU 控制审计、奖励救援诊断的
  脚本、报告和结果数据（遵循仓库 `.gitignore`，不含 `*.log` 和 `*.pid`）。
- `runs/*/` 下的 `run_config.json`、`experiment.json`、`finished.json`、
  `failure.json`、`progress.json`、`initialization.json` 运行元数据。
- `SNAPSHOT_MANIFEST.json`：快照内每个文件的 SHA-256 与字节数。

## 未包含内容

未包含 `cache/`、`data/`、`logs/`、`models/`、训练检查点（`*.pt`）、视频和
其他大型运行产物。这些内容仍保存在服务器原目录。本快照不是可直接训练的
完整环境包；复现训练需要服务器上的原始数据、模型、虚拟环境和依赖。

源代码文件内容按服务器原样保存，未修改实现。`SNAPSHOT_MANIFEST.json` 和本说明
是导出时生成的辅助文件。
