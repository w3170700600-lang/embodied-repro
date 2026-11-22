# -*- coding: utf-8 -*-
"""世界模型执行监控器（推理时在线使用）。

原理：世界模型只被信任 25 步（100ms）——实测这个尺度上误差 0.8mm，
再长就被累积误差吞掉。所以不做"预测整段轨迹"，而是**滚动预测 + 与实际比对**：
预测偏了，说明发生了模型没见过的事（方块被推走、抓空、卡住），此时报警。

为什么这比"等提起后看方块跟没跟着起来"有价值：后者要等 1.5 秒才知道失败，
而监控在**合爪阶段**（约 0.9 秒）就能给出信号。

实测（60 集，36 成功 / 24 失败，候选偏移 ±11mm 制造失败）：
  成功组 合爪段 p90 误差 中位 2.1mm
  失败组 合爪段 p90 误差 中位 4.7mm
  判据「合爪段 p90 > 3.0mm」→ 准确率 87%、召回 92%、误报 17%

真机使用前提：抓取过程中要能持续拿到方块位置（每帧视觉跟踪），
因为比对需要"实际状态"。只有关节编码器是不够的。

⚠ 实测能力边界（务必先读，别重复踩）：
  端到端 10 集（感知注入 σ=8mm 误差）准确率只有 60%：
      「方块被推走」类失败 → 能抓到（离线 60 集：成功率 87%、召回 92%）
      「抓空」类失败 → **完全抓不到**（召回 50%，且漏掉的全是抓空）
  原因是原理性的：抓空时爪指根本没碰到方块，方块一动不动，
  而 WM 预测"方块不动"是完全正确的——监控看到"预测与实际一致"，自然不报警。
  WM 检测的是「模型没见过的事」，而抓空属于「什么都没发生」。

  结论：这套状态空间 WM 适合做**接触异常检测**（推飞、卡住、滑落），
  不适合做**抓空检测**。而抓空恰恰是感知偏差造成失败的主要形态。
  要检测抓空只有两条路：
    (a) 等提起后看方块跟没跟着起来（确定性判据，但晚 ~1.5s）
    (b) 换能"看到"爪指与方块相对几何的图像/视频世界模型（RynnVLA-002 那种，
        代价是 7B 级模型）
"""
from collections import deque

import numpy as np

from world_model.wm18 import CUBE_P, WorldModel18

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def state18(r, d, qadr, dj):
    """从 mjData 抽 18 维状态（与 collect_grasp_wm.py / collect_explore.py 一致）。"""
    q = np.rad2deg([d.qpos[r.qa[n]] for n in ARM])
    dq = np.rad2deg([d.qvel[r.qa[n]] for n in ARM])
    return np.concatenate([q, dq,
                           [np.rad2deg(d.qpos[r.qa["gripper"]]),
                            np.rad2deg(d.qvel[r.qa["gripper"]])],
                           d.qpos[qadr:qadr + 3],
                           d.qvel[dj:dj + 3]]).astype(np.float32)


class WMMonitor:
    """流式监控：每步 push(状态, 动作)，到期自动结算预测误差。

    用法（在每个控制步调用）：
        mon = WMMonitor(wm)
        ...
        mon.push(state18, action6)      # action 是这一步下发的目标
        if mon.score() > THRESH:        # 合爪阶段才看这个
            # 提前中止 / 标记可疑
    """

    def __init__(self, wm=None, horizon=25, every=4, thresh_mm=4.0, warmup=30):
        self.wm = wm or WorldModel18("world_model/model_hinge2.npz")
        self.h = horizon
        self.every = every      # 每多少次 push 发起一次预测（push 是每 2 个仿真步一次）
        self.thresh = thresh_mm
        self.warmup = warmup
        self.reset()

    def reset(self):
        self.buf = deque(maxlen=self.h + 1)      # [(state, action)]
        self.pending = []                        # [(settle_index, pred_state)]
        self.errs = deque(maxlen=200)
        self.n = 0

    def push(self, s, a):
        """喂一个 (状态, 动作) 对。动作是"这一步下发的目标角"，与训练一致。"""
        self.buf.append((np.asarray(s, np.float32), np.asarray(a, np.float32)))

        # 结算到期的预测
        still = []
        for settle, pred in self.pending:
            if settle <= self.n:
                cur = self.buf[-1][0]
                self.errs.append(float(np.linalg.norm(pred[CUBE_P] - cur[CUBE_P]) * 1000))
            else:
                still.append((settle, pred))
        self.pending = still

        # 每隔 every 步发起一次预测：用当前状态 + 过去 horizon 步的动作外推
        if self.n > self.warmup and self.n % self.every == 0 and len(self.buf) > 1:
            s0, _ = self.buf[-1]
            acts = [a for _, a in list(self.buf)[-self.h:]]
            while len(acts) < self.h:              # 缓冲不够就重复最后一个动作
                acts.append(acts[-1])
            pred = self.wm.rollout(s0, np.array(acts, np.float32))[-1]
            self.pending.append((self.n + self.h, pred))
        self.n += 1

    def score(self):
        """当前累计的预测误差 p90（mm）。没有样本时返回 0。"""
        if len(self.errs) < 5:
            return 0.0
        return float(np.percentile(np.array(self.errs), 90))

    def alarm(self):
        return self.score() > self.thresh
