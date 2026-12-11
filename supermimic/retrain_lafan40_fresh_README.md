# G1 LAFAN1-40：从头重新训练

按本次明确要求重新初始化模型，不加载旧的 actor、世界模型或 critic。旧训练、评估、Sim2Sim权重及报告均保留。默认使用原项目已有Python环境和GPU 2；如GPU已有计算任务，入口直接拒绝启动，不结束或暂停任何其他任务。

## 本轮配置

| 项目 | 设置 |
|---|---|
| 项目 | `/mnt/data/code_lyxy2/supermimic_ws/supermimic` |
| 机器人与任务 | G1；SuperMimic-GenCoord-G1 |
| 数据 | 同一批40条完整LAFAN1动作；沿用已验证的manifest和CSV/NPZ哈希 |
| 起点 | 随机初始化，seed=0，不读取旧权重 |
| 并行训练环境 | 4096 |
| 策略观测 | proprio，10帧历史 |
| 自适应采样 | 官方ReturnSampler；motion command设为external |
| 学习率、优化器、精度 | 保留当前固定官方默认路径；无额外学习率调度 |
| 训练预算 | **320000个底层仿真采样循环步** |
| 控制频率 | 固定任务配置中的50Hz |
| 停止条件 | 跑满预算；收到用户停止请求；或发生错误/非有限模型参数 |
| 评分提前停止 | **没有**，不会达到0.82就提前结束 |
| W&B | 新run ID，离线记录，项目标签supermimic_lyxy |

训练算法调用固定官方 `runner.step()`、世界模型/策略 `update()`、`Ratio` 和 ReturnSampler。不修改官方仓库、安装包、奖励、策略输入或物理配置。外层入口只管理新的训练生命周期、计数、日志与检查点，不混用之前另一实验入口的Adam/FP32/余弦学习率覆盖。

320000是本轮明确选择的底层采样步预算；没有声称该单位已被独立证明等同于论文中的iteration。

## 关闭上次反复刷屏的警告

新入口默认关闭MuJoCo Warp中 `ITERATIONS`、`LS_ITERATIONS` 两类求解器迭代上限警告的重复打印。只调整本次进程的警告显示位，并重新捕获仿真CUDA图使设置生效；不改求解器迭代数、物理步长、训练参数或溢出状态。

其他警告仍沿用原来的显示设置。容量溢出、OOM、数值异常和训练失败不被统一屏蔽；未使用全局stderr丢弃或全局警告过滤。显示设置记录在 `warning_display.json`，终端只输出一次 `[DISPLAY]` 摘要。若现有版本缺少对应API，会提示一次并保留警告显示。仿真对象创建时、设置生效之前仍可能有初始化输出。

启动前请使用更新版脚本；替换磁盘文件不会改变已经运行的训练进程。

## 第一步：放置脚本

将 `retrain_lafan40_fresh.py` 放到服务器上述项目根目录。它独立使用现有官方包，不依赖其他新工具脚本。

## 第二步：只读检查

```bash
cd /mnt/data/code_lyxy2/supermimic_ws/supermimic
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u retrain_lafan40_fresh.py check --gpu 2
```

检查：项目路径和Python版本、两个官方源码版本与tracked文件、现有依赖版本、40个CSV及NPZ哈希、数据盘空间、GPU 2占用与显存余量。

检查不创建目录、不初始化仿真或模型、不启动训练、不发送进程信号、不安装依赖。检测到其他计算任务或显存不足时拒绝启动。GPU检查不等于预留设备，后续其他人仍可能启动任务。

依赖锁定为本次已实际运行的版本：torch 2.15.0、numpy 2.4.2、mujoco-core/mujoco-warp 4.0.1、warp-lang 1.19.0、wandb 0.24.2。

## 第三步：启动独立新训练

检查PASS、GPU可用后，在项目根目录执行：

```bash
retrain_launch_log="logs/retrain_fresh_launch_$(date +%Y%m%d_%H%M%S_%N).log"
PYTHONDONTWRITEBYTECODE=1 nohup .venv/bin/python -u retrain_lafan40_fresh.py train \
  --gpu 2 --raw-steps 320000 --seed 0 > "$retrain_launch_log" 2>&1 &
echo "训练PID=$!"
echo "启动日志=$retrain_launch_log"
```

`nohup`用于让任务在终端/SSH断开后继续运行，后台运行不表示预检一定通过。必须查看日志，确认已出现 `[ADAPTIVE]`、`[BUDGET]` 和持续增长的 `[PROGRESS]`。不要重复启动同一条训练命令。

在同一终端查看启动日志：

```bash
tail -n 80 "$retrain_launch_log"
```

`[RUN]`会给出本轮唯一目录，形如：

```
logs/lafan40_retrains/20261210_具体时间/
```

以实际打印路径为准。该目录单独保存 `console.log`，即使换了终端也可以用这个已知路径查看。

## 如何读进度

```
[PROGRESS] raw=实际底层采样步/320000; policy_update_calls=策略更新调用数; log_blocks=已输出日志块数
```

三种计数分别记录，不相互冒充：

- **raw**：一次4096环境采样调用算一个底层循环步，是本轮预算单位。
- **policy_update_calls**：官方策略learner的update完成调用次数。它还不等于每个网络所有底层optimizer.step次数。
- **log_blocks**：显示了多少块统计日志。沿用原官方log_interval=10，日志块数约为raw/10。

例如官方终端显示的Learning iteration约2900，在log_interval=10时对应约29000底层循环步，并非实际只训练几百步。

本配置更新调度比率约为每个raw步0.4次learner update调用；初始回放数据预热会跳过部分调用。实际次数以新日志为准，不反推出未记录的旧训练次数。

## 检查点与完成标志

写入限定在新训练目录及它自己的缓存中，旧实验文件不修改。每4000个raw步保留一份actor，并在正常完成或用户停止时保存末尾尚未保存的状态。

| 文件 | 内容 |
|---|---|
| `experiment.json` | 完整配置、源码/数据哈希、版本、GPU、预算、fresh标志 |
| `process.json` | 本轮PID、项目路径、GPU和预算 |
| `console.log` | 训练终端输出 |
| `warning_display.json` | 两类求解器警告的显示设置；其他警告位保留 |
| `progress.json` / `progress.jsonl` | 最新和历史准确计数 |
| `checkpoints/raw_数字/actor.pt` | 保留的各阶段策略，便于比较训练是否改善 |
| 同目录 `checkpoint.json` | 该策略的采样步、更新次数、保存原因和哈希 |
| 根目录 `actor.pt` / `world_model.pt` / `critic.pt` | 本轮最新完整保存的模型 |
| `latest_training_state.pt` | 最新模型、优化器、采样器和随机数状态 |
| `latest_checkpoint.json` | 最后完整保存点 |
| `finished.json` | 正常跑满预算或用户请求停止的结果 |
| `failure.json` | 异常、计数和最后完整保存点；异常不冒充训练完成 |
| `wandb/`、`cache/` | 本轮离线指标和临时/编译缓存 |

最新文件采用临时文件写完后替换；各阶段actor不覆盖。入口要求数据盘至少剩余10GiB，保存时也检查余量。数据盘空间会与实验室其他任务共同变化，该检查不构成空间预留。

`latest_training_state.pt`未包含完整回放池、仿真状态和CUDA图运行时，不能据此声称可逐位精确续训；本入口没有resume选项。本轮目标是从头重训，保存这些额外状态用于后续有依据的恢复设计。

正常跑满时：

```
[DONE] budget_complete; raw=320000/320000; ...
```

并且 `finished.json` 中应为 `completed_budget: true`。达到预算仍需要独立40动作评估，并不自动等同于训练收敛或论文全部复现完成。

## 停止与异常

前台运行时Ctrl+C、后台运行时向**经确认的本轮PID**发送普通SIGTERM，会请求完成当前采样/更新周期再保存。不要用Ctrl+Z作为结束方式；不要对其他任务发送信号。SIGKILL、断电、GPU/系统故障无法保证末尾保存，应保留最后完整检查点。

W&B离线记录不依赖实时认证或网络，不调用旧账号的在线模型上传或清理操作。之后需要在线同步时再单独处理，不能把同步状态作为训练完成证明。

旧评估和Sim2Sim工具绑定了旧检查点路径或哈希。新策略应按新目录和配置重新接入评估，不要修改旧工具的哈希来假装它仍是旧权重。

## 验证状态

助手工作区没有可访问的实验室GPU或该项目真实环境；实际新训练必须在服务器执行。已核对固定官方训练循环的采样、更新调度、learner调用、日志计数和ReturnSampler接入。运行前/中会验证环境、数据、GPU、非有限损失与参数，并保留准确的停止原因。

本地替代测试已检查只读预检、拒绝占用GPU、固定官方Ratio的320000步调度计数，以及外层训练流程跑满预算、用户请求停止后的末尾保存、异常保留最后完整检查点和清理路径。替代测试没有执行真实神经网络、GPU物理或W&B服务，不能当成服务器新训练已经启动或成功的证据。
