# -*- coding: utf-8 -*-
"""定位"感知很准但抓不起来"的真因。

已知事实：
  - 方块位移 0.0mm、yaw 0.0°、感知误差 0.6~1.7mm，仍然失败
  - 但同样的 y 位置，**单块在场 + 从 HOME 起抓**是 3/3 成功

所以嫌疑集中在两个变量：
  C. 三块同场（爪指 ±41mm 的开口可能扫到旁边的方块）
  D. 从"观察位"起抓（lift_to_observe 之后的姿态与 HOME 起抓不同）

本脚本用 eval 的真实布局，分别跑 C/D 四种组合，精确 target 排除感知变量。
"""
import random

import mujoco
import numpy as np

import demo_multi as DM
from demo_multi import COLORS, CUBE_HALF, sample_layout
from demo_smooth import Robot
from eval_hybrid import lift_to_observe, grasp_once, OPEN, HOME

PARK = {c: (0.55, 0.10 + 0.06 * i) for i, c in enumerate(COLORS)}


def setup(r, qj, lay, rest_arm=True):
    m, d = r.m, r.d
    mujoco.mj_resetData(m, d)
    for c in COLORS:
        d.qpos[qj[c]:qj[c] + 3] = [lay[c][0], lay[c][1], CUBE_HALF]
        d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
    r.set_arm(np.zeros(5) if rest_arm else HOME)
    d.qpos[r.qa["gripper"]] = OPEN
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]

    res = {k: [] for k in ("single_home", "tri_home", "tri_obs", "single_obs")}
    for i in range(10):
        rng = random.Random(7000 + i)
        tgt = COLORS[i % 3]
        assign = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))
        tx, ty = assign[tgt]

        for mode in res:
            lay = dict(assign) if mode.startswith("tri") else {**PARK, tgt: (tx, ty)}
            setup(r, qj, lay)
            if mode.endswith("obs"):
                lift_to_observe(r, d, m, cj, (tx, ty))
            p0 = d.qpos[qj[tgt]:qj[tgt] + 3].copy()
            grasp_once(r, d, m, cj, np.array([tx, ty]))
            p1 = d.qpos[qj[tgt]:qj[tgt] + 3].copy()
            ok = p1[2] > CUBE_HALF + 0.02
            res[mode].append((ok, np.hypot(*(p1[:2] - p0[:2])) * 1000, p1[2] * 1000))
            if not ok:
                print("  ep%2d %-5s %-10s 失败 方块位移%5.1fmm z=%.3f 目标(%.3f,%.3f)"
                      % (i + 1, tgt, mode, np.hypot(*(p1[:2] - p0[:2])) * 1000, p1[2], tx, ty))

    print("\n=== 精确 target 下的抓取成功率（排除感知变量）===")
    for k, v in res.items():
        n = sum(1 for a in v if a[0])
        print("  %-11s %d/10   平均方块位移 %.1fmm" % (k, n, np.mean([a[1] for a in v])))


if __name__ == "__main__":
    main()
