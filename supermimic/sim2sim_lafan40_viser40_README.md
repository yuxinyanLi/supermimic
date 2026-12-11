# 40条动作同时仿真：原生 MuJoCo CPU + Viser

这个入口对应“40条动作一起仿真”的使用方式：**40个独立机器人状态，每个绑定一条动作；同一份策略进行批量推理；同一 Viser 页面显示全部40个机器人。** 不是一个机器人依次播放40条，也不是40个机器人重复同一条。

Play 使用训练环境的 MuJoCo Warp GPU；这个 Sim2Sim 使用原生 MuJoCo CPU `mj_step`。两个流程均可由 Viser 显示。这是 MuJoCo 家族内的仿真后端迁移。

## 文件放置

将新增文件 `sim2sim_lafan40_viser40.py` 放到服务器已有项目根目录：

```
/mnt/data/code_lyxy2/supermimic_ws/supermimic/
```

与已验证过的 `sim2sim_lafan40_native.py` 放在同一层。保留原脚本；新入口复用它的模型构建、输入、执行器、终止条件和导出检查。会核对该辅助脚本的内容哈希，避免混用版本。

## 只读检查

```bash
cd /mnt/data/code_lyxy2/supermimic_ws/supermimic
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u sim2sim_lafan40_viser40.py --check
```

检查两个源码版本、原评估权重、manifest、40个动作文件、辅助脚本版本及现有显示依赖。不创建仿真环境或输出目录；不安装软件。

## 启动40条完整动作及 Viser

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u sim2sim_lafan40_viser40.py \
  --full --port 18084
```

Viser 默认启用，不需要再加 `--viewer`。这是新入口，与旧单动作入口的参数不同。

看到 `[VIEWER]` 后，在服务器桌面的浏览器打开 `http://127.0.0.1:18084`；如果用自己电脑的浏览器，则通过已配置的 VS Code/SSH 端口转发访问该端口。

初始暂停，点击 **Play / Pause all 40** 开始。默认以8列×5行一起显示40个机器人，各自执行不同参考动作。每个场景独立，没有跨场景物理碰撞；完整结束或触发失败判据的场景会冻结，其余继续运行，不自动重置。

CPU在每个控制周期中轮流计算各独立场景，策略使用共享批量推理。“40个场景一起推进”并不表示硬件上40路同时计算。计算线程设为2，不使用训练GPU；画面可能慢于实时，控制台会报告计算速度。改变目标显示速度不会丢弃物理步，也不会改变0.005秒物理步长和50Hz控制频率。

## 界面操作

| 控件 | 作用 |
|---|---|
| Play / Pause all 40 | 同步开始或暂停所有尚未结束的场景 |
| Display → All 40 | 同屏显示全部40个机器人 |
| Display → 某个动作名 | 只看选中的机器人，其余仍继续仿真 |
| Keep robots in separate display tiles | 默认开启：每格跟随该机器人的水平位置，方便同时看40个动作；关闭可观察参考起点对齐后的水平移动 |
| Target playback speed | 目标播放速度；实际速度仍受CPU计算能力限制 |
| Stop and save | 停止仍在运行的场景并保存结果，关闭页面服务 |

显示格子的平移只用于画面；物理状态、策略输入和跟踪误差始终使用原始仿真坐标。默认跟随位置不会修正机器人实际的全局漂移。

当前版本没有参考幽灵机器人。动作名称与状态直接标注在画面中。单独查看某条动作时，只改变展示范围，不改变其他场景的执行。

## 结果

新增输出限定在本项目：

```
logs/lafan40_sim2sim/all40_<时间>/
```

包含：

- `actor.pt`、`motions/`：这次使用的权重和40个动作的固定副本。
- `policy_cpu.ts`、`scene.mjb`：共享CPU推理策略和仿真模型。
- `contract.json`、`contract_checks.json`、`batch_contract_checks.json`：参数与输入/导出/批量检查结果。
- `clips/<动作名>.json`：动作到达终点或首次失败时写入的单独报告。
- `report.json`：全部40个场景的汇总报告，包含中止和未完成项。
- `final_states.npz`：每个机器人的终止关节状态及已执行步数。
- `cache/`：本次运行缓存。

整轮计算结束时先保存报告，随后保留 Viser 供观察。此时点击 Stop and save 关闭即可；不会重新运行。若希望完成后自动退出，加 `--exit-on-finish`。

默认不保存40个场景的全程关节轨迹；需要时显式加 `--save-trajectories`，会额外保存 `trajectory.npz`。该文件中已结束的场景保持最后姿态。

任何场景的原生物理警告或非有限状态会中止整轮，保存错误报告，并将整轮 `run_valid` 标为false。失败判据触发只结束该动作，并继续检查其他动作。不得把用户停止、运行中断或只跑片段计为整段完成。

完整通过需要同时满足：

```
run_valid: true
completed_without_failure: 40
failed_clips: 0
unfinished_clips: 0
all40_full_clips_completed: true
```

还需要检查跟踪误差，而不是只看完成数。独立原生入口仍未实现训练奖励评分器，因此 `normalized_return` 是null，不会输出新的0.859式回报。可比较各动作完整时长下的位置和姿态误差；短片段与整段均值不能直接作优劣比较。

## 可选：40条都先跑20秒

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u sim2sim_lafan40_viser40.py \
  --seconds 20 --port 18084
```

这仍然是40个独立机器人一起运行，但每个最多运行20秒。结果计入 `segments_completed`，不计为40条完整动作通过。

## 验证范围

复用了服务器上已成功运行20秒单动作测试的桥接逻辑。助手工作区检查了语法、40场景调度、独立状态、失败/完成后的冻结、不同动作长度和目标显示平移不改变物理状态；显示接口核对了锁定的 mjviser 0.0.17源代码。

服务器运行时还会用真实权重验证40、17、1这三种批量大小的策略输出与逐样本输出一致，并对40条动作各自的第一帧和最后一帧核对目标输入。

**助手工作区没有 PyTorch/MuJoCo，因此没有实际运行40场景物理仿真或真实 Viser 页面。** 这些需要以服务器的实际启动输出、画面和报告验证。尚未完成源GPU和目标CPU在相同状态下的完整观测/动作对齐、扰动鲁棒性测试或真机验证。
