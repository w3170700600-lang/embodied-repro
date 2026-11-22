# -*- coding: utf-8 -*-
"""世界模型的纯 numpy 推理（采集/推理环境没有 torch，权重是导出的 npz）。

状态定义（19 维，和 collect.py 一致）：
    [arm q(5) 度, arm dq(5) 度/秒, slide(1) 米, slide_dq(1) 米/秒,
     cube pos(3) 米, cube quat(4)]
动作（6 维）：[arm 目标角(5) 度, slide 目标(1) 米]
模型只预测**增量**，所以前向一次就是 s' = s + f(s, a)。
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model.npz")

ARM_Q = slice(0, 5)
ARM_DQ = slice(5, 10)
SLIDE = 10
SLIDE_DQ = 11
CUBE_P = slice(12, 15)
CUBE_Q = slice(15, 19)


class WorldModel:
    def __init__(self, path=MODEL):
        z = np.load(path)
        self.w0, self.b0 = z["w0"], z["b0"]
        self.w1, self.b1 = z["w1"], z["b1"]
        self.w2, self.b2 = z["w2"], z["b2"]
        self.x_mean, self.x_std = z["x_mean"], z["x_std"]
        self.y_std = z["y_std"]

    def delta(self, s, a):
        """单个 (状态, 动作) → 状态增量。s:(19,)  a:(6,)"""
        x = np.concatenate([s, a]).astype(np.float32)
        h = (x - self.x_mean) / self.x_std
        h = np.maximum(h @ self.w0 + self.b0, 0.0)
        h = np.maximum(h @ self.w1 + self.b1, 0.0)
        d = (h @ self.w2 + self.b2) * self.y_std
        return d

    def step(self, s, a):
        """推进一步，返回新状态（四元数归一化，避免长 rollout 漂出单位长度）。"""
        s2 = np.asarray(s, np.float64) + self.delta(s, a)
        q = s2[CUBE_Q]
        n = np.linalg.norm(q)
        if n > 1e-6:
            s2[CUBE_Q] = q / n
        return s2

    def rollout(self, s0, actions):
        """开环 rollout：把自己的预测当输入喂回去。actions:(T,6)"""
        out = [np.asarray(s0, np.float64).copy()]
        s = out[0]
        for a in actions:
            s = self.step(s, a)
            out.append(s)
        return np.asarray(out)


if __name__ == "__main__":
    m = WorldModel()
    print("权重形状:", m.w0.shape, m.w1.shape, m.w2.shape)
    s = np.zeros(19, np.float32)
    s[3] = 79.0
    print("空输入增量（应接近 0）:", np.round(m.delta(s, np.zeros(6, np.float32)), 3))
