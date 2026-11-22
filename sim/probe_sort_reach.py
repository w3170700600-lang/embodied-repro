# -*- coding: utf-8 -*-
"""测 sort_grip 场景里 IK 对三个方块位置的可达性（含夹持点偏移补偿）。"""
import sys
import os

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import auto_grasp_flat as A
from grasp_slide import SlideSim
from ik_tool import ToolIK

SCENE = "so101/scene_sort_grip.xml"
POS = [("red", 0.20, -0.10), ("green", 0.24, -0.10), ("blue", 0.28, -0.10)]


def main():
    sim = SlideSim(SCENE)
    sim.reset(A.ARM0, 0.060)
    m, d = sim.model, sim.data
    for c, x, y in POS:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)
        a = m.jnt_qposadr[jid]
        d.qpos[a:a + 3] = [x, y, 0.017]
        d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    for _ in range(30):
        sim.cmd(A.ARM0, 0.060)
        sim.step()

    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    ik = ToolIK(sim)
    R = d.site_xmat[sid].reshape(3, 3).copy()
    print("初始 site %s" % np.round(d.site_xpos[sid], 3))

    for c, x, y in POS:
        # 板面中点相对 site 的偏移（在抓取姿态下量）
        f = A.pad_faces(sim)
        mid = 0.5 * (f["plate_gripper"] + f["plate_moving_jaw_so101_v1"])
        off = mid - d.site_xpos[sid]
        tgt = np.array([x, y, 0.05]) - off
        arm, err = ik.move(sim, tgt, R, 0.060, ticks=10, rounds=2)
        print("  %-6s 方块(%.2f,%.2f)  目标site %s  残差 %.1f mm" %
              (c, x, y, np.round(tgt, 3), err * 1000), flush=True)


if __name__ == "__main__":
    main()
