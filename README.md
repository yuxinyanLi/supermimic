# SuperMimic 复现与训练工作区

这是服务器 `supermimic_ws` 的代码快照，包含实际训练工程和本地准备数据、评估、Play、Sim2Sim、重训与指标查看脚本。

| 路径 | 内容 |
|---|---|
| [`supermimic/`](supermimic/) | SuperMimic 源码、依赖锁定文件和 11 个本地脚本/说明 |
| [`mjlab_research/`](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5) | 配套 mjlab；作为 Git 子模块固定在与服务器代码包完全一致的版本 |
| [`supermimic/retrain_lafan40_fresh_README.md`](supermimic/retrain_lafan40_fresh_README.md) | 从头重训、准确计数、检查点和警告显示设置 |
| [`supermimic/evaluate_lafan40_local_README.md`](supermimic/evaluate_lafan40_local_README.md) | 本地评估说明 |
| [`supermimic/sim2sim_lafan40_viser40_README.md`](supermimic/sim2sim_lafan40_viser40_README.md) | Sim2Sim 可视化说明 |
| [`UPLOAD_MANIFEST.json`](UPLOAD_MANIFEST.json) | 上传包 SHA-256、完整文件清单、源码版本及逐文件哈希 |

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

- SuperMimic 上游版本：`5fb92297ab4fe3d86629d9f0c635334791bb0d5f`；上游文件与上传包逐个哈希一致，另有 11 个本地脚本/说明。
- mjlab_research 版本：`379c55e88b1dec73f93943e524a879b2ebbf45c5`；632 个文件的路径、模式和 Git blob 哈希全部与上传包一致，包括机器人网格和文档资源。使用固定版本子模块保留这项完整依赖。
- 上传包未包含虚拟环境、动作数据、训练日志、运行缓存或模型权重；另排除了 `supermimic/install.log`。
- 原始源码和许可证保持不变。代码导入不包含两个原仓库的 Git 历史，也没有操作实验室服务器上的原仓库。

## 运行与训练记录

本地脚本为服务器路径 `/mnt/data/code_lyxy2/supermimic_ws/supermimic` 定制；在新位置使用前，先检查脚本内的路径、现有环境、动作数据和 GPU 占用，再按各自说明执行。上传代码不代表训练已经启动、收敛或完成。

后续实验记录应写明代码提交、数据版本、启动命令、参数、GPU、实际采样步与更新次数、停止原因、检查点位置及评估结果；训练曲线和大型输出保存在对应实验记录位置。

