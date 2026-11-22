# sim_bridge —— 把 SmolVLA 接进 MuJoCo 仿真

## 为什么要有这一层

两个 Python 环境**互不污染**：

| 环境 | 有什么 | 没什么 |
|---|---|---|
| `D:\mujoco-env` | mujoco / cv2 / numpy | torch（装它会动到真机环境） |
| `D:\smolvla-env` | torch 2.7 + lerobot + 检查点 | mujoco |

所以策略跑在独立进程里，仿真进程通过一条本地 TCP（127.0.0.1）发「图像 + 6 个关节角」，
收「动作块」。这样真机那套 torch/lerobot 环境一个字节都不用改。

检查点：`D:/smolvla-ckpt/pretrained_model`（SmolVLA，450M，chunk=50，冻结 VLM 只训动作专家）。

## 三个脚本怎么分工

| 脚本 | 作用 | 用哪个 python |
|---|---|---|
| `policy_server.py` | 加载模型，监听 5555，收到请求就推理返回动作块 | `smolvla-env` |
| `policy_client.py` | 客户端类 `PolicyClient.act(img, state)` → `(n,6)` 度 | 任意（只需 numpy） |
| `smoke_test.py` | 单进程验证核心逻辑：加载→预处理→推理 | `smolvla-env` |
| `e2e_test.py` | 自动拉起 server，验证 client→server 完整链路 | `mujoco-env` |
| `rollout_smolvla.py` | **闭环示例**：仿真画面→策略→驱动机械臂 | `mujoco-env` |

## 怎么跑

### 一键闭环（推荐，自动拉起/清理 server）
```bat
cd /d C:\Users\86188\WorkBuddy\2026-11-05-15-07-48\mujoco-sim
D:\mujoco-env\Scripts\python.exe sim_bridge\rollout_smolvla.py --steps 200
```
加 `--video out\smolvla.mp4` 录像；加 `--no-render` 则不渲染（更快）。

### 手动起服务（想让多个仿真/真机脚本共用）
```bat
:: 终端 1：起策略服务
D:\smolvla-env\Scripts\python.exe sim_bridge\policy_server.py --port 5555 --device cuda

:: 终端 2：跑仿真，指定外部 server
D:\mujoco-env\Scripts\python.exe sim_bridge\rollout_smolvla.py --port 5555 --external-server
```

### 先验证再跑
```bat
D:\smolvla-env\Scripts\python.exe sim_bridge\smoke_test.py
D:\mujoco-env\Scripts\python.exe sim_bridge\e2e_test.py
```

## 已验证结果（2026-11-16，RTX 3050 Laptop 4GB）

- 模型加载 ~11s（906MB safetensors）；`empty_cameras=0`，**单相机即可**，不用凑齐 3 个相机。
- 推理：首步含预热 ~1.3s，之后稳态 ~330-360ms/次（chunk=50，num_steps=10，执行 20 步再重规划）。
- 返回 `(20,6)`，数值有限，首步动作与输入关节角同量级（反归一化正常）。
- 闭环 60 步跑通，server 干净退出，无残留进程。

## 重要认知（别踩坑）

1. **这接的是"部署链路"，不是"仿真里复现抓取"**。检查点是在真机图像上训练的，
   仿真渲染的画面分布完全不同 → 方块基本不动（实测 60 步 cube 位置没变）。这不代表 bridge 坏了：
   client 发图、server 推理、动作回传、驱动仿真，每一步都验证过是通的。要仿真正抓起来，
   用示教轨迹 `auto_grasp_flat.py`，或者对仿真做域随机化 / 在仿真数据上微调 SmolVLA。
2. **动作单位**：client 收的是**度**，关节顺序 `shoulder_pan, shoulder_lift, elbow_flex,
   wrist_flex, wrist_roll, gripper`，和 `sim_env.py` 完全一致。`set_action_deg` 内部按 10° 限幅。
3. **端口**：e2e 用 5557、rollout 用 5558，避开可能残留的 5555。多开注意别撞端口。
4. **离线开关**：server 里写死 `HF_HUB_OFFLINE=1`，避免缺 `chat_template.jinja` 时空等 30s。

## 架构一句话

SmolVLA 出动作 → 世界模型预演结果（见 `world_model/`）→ MuJoCo 当裁判算真值（见 `sort_env.py`）。
