# -*- coding: utf-8 -*-
"""数值对齐：把移动爪沿"世界 z"抬高，使两块指板等高等。

不是手调局部 z —— moving_jaw 的 body quat 是斜的，局部 +1mm 在世界里会被放大。
正确做法：Δp_local = R_gripper^T · [0, 0, Δz_world]。
"""
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from grasp_slide import SlideSim, TRAJ

SRC = "so101/scene_task_grip2.xml"
DST = "so101/scene_task_grip5.xml"
HEAD = '<body name="moving_jaw_so101_v1" pos='


def measure(scene):
    """纯几何测量：直接摆到抓取姿态，不跑物理（否则改几何会改变受力，测不准）。"""
    sim = SlideSim(scene)
    traj = np.load(TRAJ).astype(float)
    sim.reset(traj[232][:5], 0.060, [0.251, -0.201, 0.017])
    sim.data.qpos[sim.qid[5]] = 0.060
    mujoco.mj_forward(sim.model, sim.data)
    m, d = sim.model, sim.data
    gp = d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate_gripper")].copy()
    gm = d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate_moving_jaw_so101_v1")].copy()
    gj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    R = d.xmat[gj].reshape(3, 3).copy()
    return gp, gm, R


def main():
    gp, gm, R = measure(SRC)
    dz = gp[2] - gm[2]                      # 需要抬高的世界 z
    print("对齐前：固定板 z=%.1fmm  移动板 z=%.1fmm  差 %.1fmm" %
          (gp[2] * 1000, gm[2] * 1000, dz * 1000))

    dp = R.T @ np.array([0.0, 0.0, dz])     # 世界 z → 局部偏移
    print("需要的局部偏移 Δp = %s (m)  |Δp|=%.1fmm" %
          (np.round(dp, 5), np.linalg.norm(dp) * 1000))

    old = np.array([0.0202, 0.0188, -0.0234])
    new = old + dp
    print("旧 body pos = %s\n新 body pos = %s" % (np.round(old, 5), np.round(new, 5)))

    s = open(os.path.join("so101", os.path.basename(SRC)), encoding="utf-8").read()
    o = '<body name="moving_jaw_so101_v1" pos="0.0202 0.0188 -0.0234"'
    n = '<body name="moving_jaw_so101_v1" pos="%.6f %.6f %.6f"' % tuple(new)
    if o not in s:
        print("!! 未找到 body 定义")
        return
    s = s.replace(o, n)
    open(os.path.join("so101", os.path.basename(DST)), "w", encoding="utf-8", newline="\n").write(s)
    print("生成 %s" % DST)

    gp2, gm2, _ = measure(DST)
    print("\n对齐后：固定板 z=%.1fmm  移动板 z=%.1fmm  差 %.2fmm" %
          (gp2[2] * 1000, gm2[2] * 1000, (gp2[2] - gm2[2]) * 1000))
    print("两板中心高度 %.1fmm（方块 0~30mm，理想 15mm）" % ((gp2[2] + gm2[2]) / 2 * 1000))


if __name__ == "__main__":
    main()
