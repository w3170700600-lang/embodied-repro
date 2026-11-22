# -*- coding: utf-8 -*-
"""分类搬取环境：3 个彩色物块 + 3 个同色分类盒。

任务定义（和师兄说的"分类搬取物块"一致）：
    把红块放进红盒、绿块放进绿盒、蓝块放进蓝盒。
    判定：物块中心落在对应盒子的内壁范围内，且低于盒沿 → 该块正确。

接口仍然是 6 关节 / 度 / 30Hz，和真机、和 sim_env.SO101Sim 一致，
所以策略以后可以直接换进来。

用法：
    from sort_env import SortEnv
    env = SortEnv()
    obs = env.reset(seed=0)          # 随机撒 3 个物块
    ...
    env.check()                      # 返回 (每块落到哪, 混淆矩阵, 是否全对)
"""
import os

import mujoco
import numpy as np

from sim_env import SO101Sim

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE_SORT = os.path.join(HERE, "so101", "scene_sort.xml")

COLORS = ["red", "green", "blue"]
BIN_X = {"red": 0.150, "green": 0.225, "blue": 0.300}
BIN_Y = -0.235
BIN_INNER = 0.060
BIN_HALF = BIN_INNER / 2          # 0.030
BIN_H = 0.025                     # 盒沿高度
BLOCK_HALF = 0.015

PICK_X = (0.130, 0.310)
PICK_Y = (-0.140, -0.060)
MIN_BLOCK_GAP = 0.055             # 物块之间至少隔这么远，避免一碰就撞到


class SortEnv(SO101Sim):
    def __init__(self, scene=SCENE_SORT, **kw):
        super().__init__(scene=scene, **kw)
        self.qadr = {c: self.free_qadr(f"block_{c}_free") for c in COLORS}

    # ---------- 场景 ----------
    def reset(self, seed=None, q_deg=None, jitter=0.0):
        """随机撒物块。jitter>0 时在基准位周围加扰动（给策略泛化测试用）。"""
        rng = np.random.default_rng(seed)
        q0 = super().reset(q_deg=q_deg)
        self.spawn = {}
        placed = []
        for c in COLORS:
            for _ in range(200):
                x = rng.uniform(*PICK_X)
                y = rng.uniform(*PICK_Y)
                if all((x - px) ** 2 + (y - py) ** 2 > MIN_BLOCK_GAP ** 2 for px, py in placed):
                    break
            placed.append((x, y))
            self.spawn[c] = (x, y)
            self.data.qpos[self.qadr[c]:self.qadr[c] + 3] = [x, y, BLOCK_HALF + 0.002]
            self.data.qpos[self.qadr[c] + 3:self.qadr[c] + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(30):          # 让物块落地稳定
            self.set_action_deg(q0)
            self.step()
        return self.observe()

    def observe(self):
        return {"image": self.render(), "qpos_deg": self.get_q_deg()}

    def block_pos(self, color):
        a = self.qadr[color]
        return self.data.qpos[a:a + 3].copy()

    # ---------- 判定 ----------
    def where(self, color):
        """这个物块最终落在哪：'red'/'green'/'blue'/'table'/'jaws'。"""
        p = self.block_pos(color)
        tip = self.tip_pos()
        if np.linalg.norm(p - tip) < 0.035 and p[2] > BIN_H:
            return "jaws"
        for c in COLORS:
            if (abs(p[0] - BIN_X[c]) < BIN_HALF and abs(p[1] - BIN_Y) < BIN_HALF
                    and p[2] < BIN_H + 0.01):
                return c
        return "table"

    def check(self):
        dest = {c: self.where(c) for c in COLORS}
        correct = {c: dest[c] == c for c in COLORS}
        return dest, correct, all(correct.values())

    def confusion(self):
        """4x4 混淆矩阵：行=物块真实类别，列=落到哪（red/green/blue/table）。"""
        cols = COLORS + ["table"]
        m = np.zeros((3, 4), int)
        dest, _, _ = self.check()
        for i, c in enumerate(COLORS):
            d = dest[c] if dest[c] in cols else "table"
            m[i, cols.index(d)] += 1
        return m, cols


if __name__ == "__main__":
    import cv2

    env = SortEnv()
    env.reset(seed=0)
    print("nq", env.model.nq, "nu", env.model.nu)
    for c in COLORS:
        print(f"  {c:6s} 出生点 {np.round(env.spawn[c],3)}  当前 {np.round(env.block_pos(c),3)}")
    dest, correct, ok = env.check()
    print("初始判定:", dest, "全对?", ok)
    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "sort_init.png"), env.render()[:, :, ::-1])
    print("已存 out/sort_init.png")
