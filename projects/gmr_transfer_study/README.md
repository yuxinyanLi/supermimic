# GMR × SuperMimic 新动作迁移对照实验

**状态：实验框架 v0.1，尚未启动训练。**

## 研究问题
已用8192个并行环境训练出的40动作最佳SuperMimic模型，能否提高学习另外两套自行获取、经GMR重定向的新动作的效率？

## 实验分组
- **E0 Zero-shot**：加载旧40动作Actor，直接评估两套新动作，不更新参数。
- **E1 Scratch**：Actor、World Model、Critic全部随机初始化，用两套新动作训练。
- **E2 Transfer**：从**同一轮8192环境最佳训练**加载Actor与World Model，Critic随机初始化；优化器、Replay Buffer及ReturnSampler都新初始化，使用同两套新动作训练。Actor和World Model继续更新而不是冻结。

E1与E2保持相同算法、机器人、数据、奖励、Adaptive Sampling、超参数、实际环境交互预算和评估协议，仅比较预训练参数初始化。E0不产生额外训练成本。

## 建议放置位置

```text
/mnt/data/code_lyxy2/supermimic_ws/
├── supermimic/                   # 旧工程和环境：不修改
├── mjlab_research/               # 配套环境：不修改
└── projects/gmr_transfer_study/  # 本研究项目
```

## 安全的准备步骤
1. 把 `configs/local_paths.example.json` 复制为 **仅存放本机** 的 `configs/local_paths.json`，填写原8192最佳权重同一run目录以及两套GMR NPZ文件路径。这个私有配置已被.gitignore排除。
2. 在本项目根目录运行 `python3 -B scripts/describe_experiment.py`。
3. 运行 `python3 -B scripts/preflight.py --paths configs/local_paths.json`。只读检查路径、哈希及基本文件存在性，不训练、不修改旧工程。
4. 用已有supermimic虚拟环境的Python运行 `scripts/inspect_npz.py <动作路径.npz>`，检查字段、关节数量、帧率和数值连续性。
5. 再进行参考动作回放、关节极限及动力学可行性检查。

**目前尚未实现E0实际评估和E1/E2训练执行入口。不得将本框架当作已经可以正式训练的程序。**
必须在核对真实8192最佳run、动作数据、统一评价门槛和共享服务器权限后，再增加可验证的E0/E1/E2入口。不要修改原40动作源码或权重。

主指标：达到预先定义的动作质量门槛所需**新增真实环境交互量**；次指标：GPU耗时、Normalized Return、Body/Root误差、完成率、CPU MuJoCo Sim2Sim结果、旧40动作能力保持。新动作需逐条报告。不同动作的Return不能直接当作动作难度的公平排名。
