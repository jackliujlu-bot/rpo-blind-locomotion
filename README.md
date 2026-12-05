# RPO 盲走运动控制（固定头 3 kg，可背 5 kg）

在 [Roboparty/roboparty_train](https://github.com/Roboparty/roboparty_train)（Isaac Lab 3.0 + RSL-RL，MJWarp 物理）上为 **RoboParty RPO / Roboto origin（23 自由度）** 训练的盲走（无视觉、无高度图）行走策略，带完整复现步骤、MuJoCo sim2sim 验收工具和可以直接部署到官方推理节点的 ONNX 模型。

目标：
1. 像人一样前后、左右、转弯，速度跟踪准，直走不跑偏；**零指令时完全静止，不原地踏步**
2. 软垫、硬地、凹凸地、湿滑地面、**盲走楼梯（15–17 cm）** 不摔
3. **背 5 kg** 能走，**被踢**后自己恢复平衡

> 所有验收都在 MuJoCo 仿真中完成。真机上已部署并在吊架/地面上试过 6500 版（站立与行走正常），最终版 8498 尚未在真机上验证。

录像（`videos/`）：17 cm 楼梯、背 5 kg 上 15 cm 楼梯、站立 / 行走被踢、转弯、侧移。

## 目录

| 路径 | 内容 |
|---|---|
| `models/` | 导出的策略和 RSL-RL checkpoint（见下表） |
| `robolab_overlay/robolab/tasks/direct/blind/` | 训练任务代码（放进 robolab 的 `tasks/direct/blind`） |
| `patches/robolab_register_blind.patch` | 在 `robolab/tasks/direct/__init__.py` 中注册 `blind` 包（一行） |
| `tools/add_head.py` | 把 3 kg 固定头合并进 `torso_link`，生成 `rpo_head.urdf` 和 3 个 `*_head.xml` |
| `assets/` | 训练和验收实际使用的带头模型（`add_head.py` 的输出，用于核对） |
| `tools/sim2sim_eval.py` 等 | MuJoCo sim2sim 验收（39 个场景）、零指令静止测试、CPU 导出、评分 |
| `scripts/setup.sh` | 一键把任务装进 roboparty_train 并生成带头模型 |
| `scripts/train_all.sh` | 按阶段重新训练出最终模型 |
| `runs/<stage>/env.yaml, agent.yaml` | 原始每个训练阶段完整解析后的配置（Isaac Lab 自动保存） |
| `deploy/blind.yaml` | 推理节点配置（官方 `robots/rpo/configs/default.yaml` 只改模型名和前进限幅） |
| `deploy/heading_hold.patch` | 推理节点航向保持补丁（可选，解决真机直走跑偏） |
| `eval/` | 验收原始结果；汇总见 [docs/EVAL.md](docs/EVAL.md) |
| `docs/TRAINING_LOG.md` | 训练过程、每一阶段改了什么、为什么、踩过的坑 |
| `videos/` | sim2sim 录像（H.264） |

## 模型

| 文件 | 迭代 | 特点 | 推荐 |
|---|---|---|---|
| `models/policy_blind_still.onnx` | **8498** | 零指令完全静止；原地转向、速度跟踪、抗踢都最好 | **推荐** |
| `models/policy_blind_robust.onnx` | 6500 | 抗重踢；同样指令下走得慢约 20%；零指令偶尔挪脚、漂移 5–13 cm | 已在真机试过 |
| `models/policy_blind.onnx` | 5500 | 速度跟踪最准；**零指令原地踏步** | 不推荐 |
| `models/ckpt_*.pt` | 5500 / 6500 / 8498 | RSL-RL checkpoint（含 critic 和优化器状态，可继续训练） | |
| `models/policy_blind*.pt` | | TorchScript 版本（`tools/sim2sim_eval.py` 默认用它） | |

### 主要验收结果（MuJoCo，每项 4 种子，最终版 8498）

- 零指令站 10 s：**0 次抬脚，漂移 ≤ 1 cm**（5500 版每只脚抬 18 次）
- 前进 0.5 / 1.0 m/s → 实测 0.40 / 1.03；后退 0.4 → 0.36；侧移 ±0.3 不摔；边走边转 0.6 rad/s → 0.57；原地转 0.8 rad/s → 0.61
- 软垫、μ=0.4 湿滑、μ=0.25 冰面转弯、随机凹凸地：0 摔
- 17 cm 楼梯 6 级（12 种子）0 摔；15 cm 楼梯 12 种子 8% 摔（6500 版同样 8%）
- 背 5 kg：直走、转弯、10 cm 楼梯 0 摔；15 cm 楼梯 12 种子 8% 摔
- 踢击（每 3 s 一次、方向随机）：30 / 35 / 40 N·s 站立、行走、负重全部 0 摔；45 N·s 站立 25% 摔
- 额外 20 ms 延迟、kp/kd ±15%：不摔（延迟下 15 cm 楼梯 12 种子 17% 摔）
- 纯开环直走 18 s 偏航 3–5°；开启部署端航向保持后 < 1.5°

完整对比表（5500 / 6500 / 8498，39 个场景）见 [docs/EVAL.md](docs/EVAL.md)。

## 策略接口（与官方 RPO 行走策略完全一致）

- 输入 `obs`：`[1, 780]` = 10 帧 × 78，`frame_major`（旧 → 新）。每帧：
  `ang_vel(3)  gravity_b(3)  cmd_vel(3)  dof_pos − default(23)  dof_vel(23)  last_action(23)`，所有 scale = 1.0
- 输出 `actions`：`[1, 23]`，`target = action × 0.25 + default`，关节顺序为 Isaac 顺序（官方 `usd2urdf` 映射不变）
- 50 Hz 控制（物理 200 Hz，decimation 4），kp/kd 与官方 `default.yaml` 相同
- 归一化已烘焙进网络：`(obs − mean) / (std + 0.01)`
- Actor：MLP 780 → 512 → 256 → 128 → 23（ELU）；Critic：978 维特权观测（3 帧历史 + 高度扫描）→ 512 → 256 → 128 → 1

---

## 复现

### 0. 环境

原始训练使用的环境：

| 项目 | 版本 |
|---|---|
| GPU | RTX 5060 Laptop 8 GB，驱动 590.48 |
| OS | Ubuntu（x86_64） |
| Python | 3.12（roboparty_train 的 uv 环境） |
| Isaac Lab | v3.0.0（源码 checkout，放在 `../IsaacLab-3.0.0`） |
| torch | 2.11.0 + cu128 |
| newton / mujoco-warp / mujoco / warp-lang | 1.6.1 / 3.12.0 / 3.12.0 / 1.17.0 |
| onnx / onnxruntime | 1.22.0 / 1.32.0 |
| roboparty_train | `1d7fa2f` |
| robolab（子模块） | `5be2222` |
| rsl_rl（子模块） | `9fb0cc6` |
| rpo_description（robolab 内子模块） | `8e0f8f7` |

### 1. 安装 roboparty_train

按官方 README 安装（摘要）：

```bash
mkdir -p ~/rp_ws && cd ~/rp_ws
git clone --branch v3.0.0 --recursive https://github.com/isaac-sim/IsaacLab.git IsaacLab-3.0.0
git clone --recursive https://github.com/Roboparty/roboparty_train.git
cd roboparty_train
git checkout 1d7fa2f && git submodule update --init --recursive   # 锁定到训练时的版本
uv sync --locked
source .venv/bin/activate
```

> 网络慢时：大 wheel（torch、isaacsim 相关）可以先手动下载再 `uv pip install --offline`。RTX 50 系显卡若 `uv sync` 装成了与驱动不匹配的 torch，重新装 cu128 版 torch 即可。

### 2. 安装本任务

```bash
git clone https://github.com/jackliujlu-bot/rpo-blind-locomotion.git ~/rp_ws/rpo-blind-locomotion
bash ~/rp_ws/rpo-blind-locomotion/scripts/setup.sh ~/rp_ws/roboparty_train
```

`setup.sh` 会：复制任务代码 → 注册 `blind` 包 → 用 `tools/add_head.py` 生成带头模型 → 和 `assets/` 逐字节比对。最后应看到 4 个 `identical`。

头部参数在 `tools/add_head.py` 开头：质量 `HEAD_M = 3.0` kg，质心 `HEAD_COM = (0, 0, 0.37)` m（torso_link 坐标系），碰撞盒 `0.16 × 0.18 × 0.20` m。合并后整机 36.76 kg。**你的头重量或高度不同就改这里**，再重新跑 `setup.sh` 并从某个 checkpoint 微调。

### 3. 训练

```bash
cd ~/rp_ws/roboparty_train && source .venv/bin/activate
bash ~/rp_ws/rpo-blind-locomotion/scripts/train_all.sh          # 全流程约 8500 迭代，5060 上约 8 小时
```

也可以单独跑某一阶段，例如只复现最后的"静止"微调（从仓库里的 6500 checkpoint 开始，约 2 小时）：

```bash
FROM=5 CKPT=~/rp_ws/rpo-blind-locomotion/models/ckpt_6500.pt bash ~/rp_ws/rpo-blind-locomotion/scripts/train_all.sh
```

各阶段（详细原因见 [docs/TRAINING_LOG.md](docs/TRAINING_LOG.md)）：

| 阶段 | 任务 ID | 迭代 | 内容 | 产出 |
|---|---|---|---|---|
| 1 | `RPO-Blind` | 0 → 3000 | 全向行走；平地、凹凸、波浪、凸块、网格、斜坡、3–17 cm 楼梯；踢击 0.8 m/s；负载 −1~+6.5 kg | |
| 2 | `RPO-Blind-Kick` | 3000 → 5500 | 60% 楼梯 5–20 cm（踏面 0.26 / 0.30 m）；踢击 1.2 m/s、每 2–5 s | `policy_blind`（5500） |
| 3 | `RPO-Blind-Final` | 5500 → 6500 | 踢击 1.4 m/s；零指令 20%；双脚着地奖励只在机身静止时给 | `policy_blind_robust`（6500） |
| （4） | `RPO-Blind-Polish` | 6500 → 7500 | 平地速度跟踪加权。楼梯边缘场景退步，**未采用** | |
| 5 | `RPO-Blind-Still` | 6500 → 7499 | 零指令 30%；新增 `feet_still_without_cmd`（零指令且机身静止时抬脚/滑脚惩罚 −1.0）；`feet_contact_without_cmd` 0.5，`stand_still` −0.5 | 完全静止，但不会原地转 |
| 5b | `RPO-Blind-Still-Spin` | 7499 → 8498 | 同上 + 15% 原地转向指令（平移 0，偏航 ±0.3~1.2 rad/s），零指令 25% | `policy_blind_still`（8498） |

每个迭代 = 3584 环境 × 24 步。`--num_envs=4096` 在 8 GB 显存上 OOM（critic 历史已从 10 帧减到 3 帧）。显存更大可以加环境数，但 PPO batch 变了，结果不会逐位一致。

训练日志：`logs/rsl_rl/rpo_blind/<时间>_<stage>/`，`tensorboard --logdir logs/rsl_rl/rpo_blind` 查看；`python tools/progress.py <训练输出日志> 20` 打印关键指标。

### 4. 导出（纯 CPU，不需要 Isaac）

```bash
python ~/rp_ws/rpo-blind-locomotion/tools/export_cpu.py logs/rsl_rl/rpo_blind/<run>/model_8498.pt out/8498
# 生成 out/8498/policy.pt（TorchScript）和 out/8498/policy.onnx（opset 18，输入 obs [1,780]，输出 actions [1,23]）
```

### 5. sim2sim 验收（MuJoCo，纯 CPU）

```bash
cd ~/rp_ws/rpo-blind-locomotion/tools
export RPO_MJCF_DIR=~/rp_ws/roboparty_train/robolab/data/robots/roboparty/rpo/mjcf   # setup.sh 生成的 *_head.xml 所在目录
JOBS=12 bash par_eval.sh ~/rp_ws/roboparty_train/out/8498 4      # 39 场景 × 4 种子，写 results.json 并打印摘要
python stand_step.py ~/rp_ws/roboparty_train/out/8498/policy.onnx # 零指令是否原地踏步
python score.py ~/rp_ws/roboparty_train/out/8498                  # 核心项 / 加分项摔倒合计
python sim2sim_eval.py ../models/policy_blind_still.pt --only stairs17 --seeds 1 --video stairs17.mp4   # 录像（OpenCV mp4v 编码）
ffmpeg -i stairs17.mp4 -c:v libx264 -pix_fmt yuv420p stairs17_h264.mp4                       # 转成浏览器能播放的 H.264
```

验收里模拟了：观测噪声、0–20 ms 执行延迟、kp/kd ±15%、软垫、低摩擦、楼梯（MjSpec 生成）、5 kg 背包、对躯干的水平冲量（踢击）、部署端航向保持闭环。

---

## 部署到真机（roboparty_inference / roboparty_deploy）

```bash
# 在机器人上（roboparty_deploy 工作区）
cp policy_blind_still.onnx src/inference/robots/rpo/models/
cp blind.yaml               src/inference/robots/rpo/configs/
# 用 colcon --symlink-install 编译过的话，新文件需要编译一次或在 install/ 下建对应软链接
ros2 launch roboparty_inference inference.launch.py robot:=rpo policy:=blind
```

`deploy/blind.yaml` 与官方 `default.yaml` 只差两处：`model_names: ["policy_blind_still.onnx"]`，前进限幅 `clip_cmd` 的 x 上限 0.6 → 0.8。倒地保护 `gravity_z_upper: -0.5` 保持官方默认。

手柄：X 电机上电/断电，A 回默认站姿，B 开始/暂停策略；右摇杆平移，左摇杆左右或 LT/RT 转向。

### 航向保持（可选，强烈建议）

任何开环策略直走都会慢慢偏，真机上 IMU 零偏和左右腿差异会更明显。训练时 40% 的环境用的就是航向指令，策略天然适配。`deploy/heading_hold.patch` 修改 `src/obs_manager.cpp` 的 `get_cmd_vel_obs`：有平移指令、没有转向指令时，用 IMU 偏航角闭环（k = 1.0，限幅 ±0.5 rad/s）；松开或转向时以新朝向为准。

```bash
cd roboparty_inference   # 或 roboparty_deploy/src/inference
patch -p1 < deploy/heading_hold.patch
colcon build --packages-select roboparty_inference
```

> 补丁基于官方 roboparty_inference 源码生成；核心逻辑单独编译通过，但**还没有在机器人上完整编译和测试**。它对所有使用 `cmd_vel` 的策略生效。roboparty_inference 是 GPL-3.0，补丁随之适用 GPL-3.0。

### 上真机步骤（每步都过了再进行下一步）

1. **吊架悬空**：B 启动，零指令。腿部平稳、对称，无高频抖动或啸叫；手臂姿态正常。
2. **吊架落地站立**（保护绳不受力）：零指令站 1 分钟（应完全不动），再从前 / 后 / 侧方轻推。
3. **平地低速**：保持限幅，依次测前进、后退、侧移、边走边转、原地转。
4. **航向保持**后直走 5–10 m 看是否走直。
5. **地垫 / 凹凸地**，再**楼梯**（先 10 cm 再 15 cm），全程保护绳，≤ 0.4 m/s 正对楼梯。
6. **背 5 kg**（贴背绑紧）：重复 2–5。
7. **踢击**：从轻推逐步加大，正面、侧面、背面。
8. 全部稳定后再放宽限幅（训练覆盖 x −0.6~1.0、y ±0.5、yaw ±1.2）。

出现高频抖动先查 kp/kd、电机零位、IMU 安装方向（`extrinsic_R`）和 `robot.yaml` 的 `motor_sign`，不要先怀疑策略。

## 已知限制

- 只做过 sim2sim 验收；8498 版还没上真机。
- 15 cm 楼梯在仿真中约 8% 摔倒率（12 种子），被踢时更高。真机测楼梯必须挂保护绳。
- 45 N·s 以上的站立重踢不能保证站住。
- 头部质量 / 质心是估计值（3 kg，torso 原点上方 0.37 m）；实际差别大时应修改 `add_head.py` 后微调约 500 迭代。

## 许可

- 本仓库自己的代码（`robolab_overlay/`、`tools/`、`scripts/`）：BSD-3-Clause，与 robolab 一致，见 `LICENSE`。
- `assets/` 由 [rpo_description](https://github.com/Roboparty/rpo_description) 派生（加了头部质量和碰撞盒），遵循 CERN-OHL-W-2.0，见 `assets/LICENSE_rpo_description`。网格文件（STL）不在本仓库，来自 rpo_description。
- `deploy/heading_hold.patch` 修改 GPL-3.0 的 roboparty_inference，适用 GPL-3.0。
