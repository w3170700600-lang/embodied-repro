# -*- coding: utf-8 -*-
"""18 维世界模型的纯 numpy 前向（推理环境没有 torch 也能用）。

状态 18 维：[arm q(5) deg, arm dq(5) deg/s, gripper(deg), gripper_dq(deg/s),
            cube xyz(3) m, cube v(3) m/s]
动作 6 维：[arm5 目标角(deg), gripper 目标(deg)]
输出 = 状态增量，所以 s' = s + f(s, a)。

与 world_model/wm_model.py（19 维、slide 时代）的区别：换成官方 hinge 爪的
状态定义，去掉了 slide/slide_dq 和四元数，换成 gripper 角 + 方块线速度。
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model_hinge.npz")

ARM_Q = slice(0, 5)
ARM_DQ = slice(5, 10)
GRIP = 10
GRIP_DQ = 11
CUBE_P = slice(12, 15)
CUBE_V = slice(15, 18)
DIM = 18
NA = 6


class WorldModel18:
    def __init__(self, path=MODEL):
        z = np.load(path)
        self.w0, self.b0 = z["w0"], z["b0"]
        self.w1, self.b1 = z["w1"], z["b1"]
        self.w2, self.b2 = z["w2"], z["b2"]
        self.x_mean, self.x_std = z["x_mean"], z["x_std"]
        self.y_std = z["y_std"]

    def delta(self, s, a):
        x = np.concatenate([np.asarray(s, np.float32), np.asarray(a, np.float32)])
        h = (x - self.x_mean) / self.x_std
        h = np.maximum(h @ self.w0 + self.b0, 0.0)
        h = np.maximum(h @ self.w1 + self.b1, 0.0)
        return (h @ self.w2 + self.b2) * self.y_std

    def step(self, s, a):
        """推进一步。

        加"静止死区"：MLP 在方块已停的状态下仍会输出约 0.1mm/步 的位移增量，
        开环 160 步就漂 16mm（实测 150 步 1.9mm → 250 步 16~44mm）。
        方块静止时物理上就是"位移增量为零"，所以这里直接钳掉——
        这不是拟合技巧，是把一个已知的物理约束加回去。
        """
        s = np.asarray(s, np.float64)
        d = self.delta(s, a)
        v_new = s[15:18] + d[15:18]
        if np.linalg.norm(v_new) < 0.006:      # 6mm/s 以下视为静止
            d[12:18] = 0.0
        return s + d

    def rollout(self, s0, actions):
        """开环 rollout：把自己的预测当输入喂回去。actions: (T,6)"""
        out = [np.asarray(s0, np.float64).copy()]
        s = out[0]
        for a in actions:
            s = self.step(s, a)
            out.append(s)
        return np.asarray(out)

    def cube_xy(self, s):
        return np.asarray(s)[CUBE_P][:2]
