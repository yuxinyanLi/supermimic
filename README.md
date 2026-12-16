# SuperMimic 复现与训练工作区

这是服务器 `supermimic_ws` 的代码快照，包含实际训练工程和本地准备数据、评估、Play、Sim2Sim、重训与指标查看脚本。

| 路径 | 内容 |
|---|---|
| [`supermimic/`](supermimic/) | SuperMimic 源码、依赖锁定文件，以及 LAFAN40 和后空翻训练、评估、Play、Sim2Sim、W&B 同步脚本 |
| [`mjlab_research/`](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5) | 配套 mjlab；作为 Git 子模块固定在与服务器代码包完全一致的版本 |
| [`supermimic/retrain_lafan40_fresh_README.md`](supermimic/retrain_lafan40_fresh_README.md) | 从头重训、准确计数、检查点和警告显示设置 |
| [`supermimic/evaluate_lafan40_local_README.md`](supermimic/evaluate_lafan40_local_README.md) | 本地评估说明 |
| [`supermimic/sim2sim_lafan40_viser40_README.md`](supermimic/sim2sim_lafan40_viser40_README.md) | Sim2Sim 可视化说明 |
| [`BACKUP_MANIFEST.json`](BACKUP_MANIFEST.json) | 2026-12-16 服务器代码快照的 79 个文件及逐文件 SHA-256、两个上游版本 |
| [`UPLOAD_MANIFEST.json`](UPLOAD_MANIFEST.json) | 首次导入时的历史清单，保留原始上传包和配套依赖的核验记录 |

## 当前代码备份（2026-12-16）

本次更新来自服务器导出的 `supermimic_code_20261216_191038_632463.tar.gz`，源包 SHA-256 为 `9f7dad6ed9a00f218c5e4ef8482907662fb65107b62b4e486fbd07b36c53fbc8`。包内 79 个代码和说明文件均已按清单核对。此处为代码备份，不包含训练结果、模型权重或动作数据。

| 脚本 | 用途 |
|---|---|
| [train_backflip_compare.py](supermimic/train_backflip_compare.py) | E1 从头训练、E2 继承 Actor 和世界模型的两动作对比 |
| [train_backflip_e34.py](supermimic/train_backflip_e34.py) | E3 仅继承 Actor、E4 仅继承世界模型的消融训练及评估 |
| [eval_backflip_e012.py](supermimic/eval_backflip_e012.py) | E0—E2 的完整动作评估 |
| [play_backflip_e012.py](supermimic/play_backflip_e012.py)、[play_backflip_all.py](supermimic/play_backflip_all.py) | E0—E2 或 E0—E4 的 Play 与可视化 |
| [sim2sim_backflip_all.py](supermimic/sim2sim_backflip_all.py)、[export_backflip_mp4.py](supermimic/export_backflip_mp4.py) | 原生 MuJoCo 验证与视频导出相关工具 |
| [sync_backflip_e12.py](supermimic/sync_backflip_e12.py)、[sync_backflip_e34.py](supermimic/sync_backflip_e34.py) | 已完成实验的 W&B 离线数据同步 |

`train_backflip_compare_gpu0.py` 保留了当时实际使用的共享 GPU 启动版本，其中包含固定 PID 放行条件。它是历史实验代码，不能当作通用 GPU 调度器直接运行。所有脚本运行前都需要核对数据、权重路径和实际 GPU 占用。

本次保留 `projects/gmr_transfer_study/` 及 `mjlab_research` 子模块，不覆盖原有研究目录，也不将 K1 接入描述为已经完成。

## 在新目录下载完整工程

```bash
git clone --recurse-submodules https://github.com/yuxinyanLi/supermimic.git supermimic_ws_copy
cd supermimic_ws_copy
```

如果之前没有拉取子模块，在这份新副本根目录执行：

```bash
git submodule update --init --recursive
```

`supermimic` 与 `mjlab_research` 必须保持并列；`supermimic/pyproject.toml` 使用 `../mjlab_research` 作为本地依赖。GitHub 的普通 ZIP 下载不会带入子模块内容，因此请使用上面的递归克隆命令获取完整工程。

## 与服务器快照的对应关系

- SuperMimic 上游版本：`5fb92297ab4fe3d86629d9f0c635334791bb0d5f`；本次服务器快照仍使用该固定版本，本地辅助脚本以 `BACKUP_MANIFEST.json` 为准。
- mjlab_research 版本：`379c55e88b1dec73f93943e524a879b2ebbf45c5`；本次子模块版本保持不变。首次导入已核对该版本的 632 个文件，包括机器人网格和文档资源。
- 上传包未包含虚拟环境、动作数据、训练日志、运行缓存或模型权重；另排除了 `supermimic/install.log`。
- 原始源码和许可证保持不变。代码导入不包含两个原仓库的 Git 历史，也没有操作实验室服务器上的原仓库。

## 运行与训练记录

本地脚本为服务器路径 `/mnt/data/code_lyxy2/supermimic_ws/supermimic` 定制；在新位置使用前，先检查脚本内的路径、现有环境、动作数据和 GPU 占用，再按各自说明执行。此仓库更新只验证代码快照与提交内容，不代替训练、仿真或真机验证。

后续实验记录应写明代码提交、数据版本、启动命令、参数、GPU、实际采样步与更新次数、停止原因、检查点位置及评估结果；训练曲线和大型输出保存在对应实验记录位置。
