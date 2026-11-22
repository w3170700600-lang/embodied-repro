# -*- coding: utf-8 -*-
"""探针：sort_slide_flat 场景里，IK 能否把末端移到随机方块上方。"""
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for d in (ROOT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

import auto_grasp_flat as A
from grasp_slide import SlideSim
from ik_tool import ToolIK

SCENE = "so101/scene_sort_slide_flat.xml"


def main():
    sim = SlideSim(SCENE)
    sim.reset(A.ARM0, A.OPEN_MM / 1000.0)
    jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")
    qadr = sim.model.jnt_qposadr[jid]
    sim.data.qpos[qadr:qadr + 3] = [0.22, -0.10, 0.017]
    sim.data.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(sim.model, sim.data)
    print("红块", np.round(sim.data.qpos[qadr:qadr + 3], 4), flush=True)

    sid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    print("初始 site", np.round(sim.data.site_xpos[sid], 4), flush=True)

    ik = ToolIK(sim)
    R = sim.data.site_xmat[sid].reshape(3, 3).copy()
    base = np.array([0.22, -0.10, 0.017])
    for dz in (0.06, 0.02):
        target = base + np.array([0.0, 0.0, dz])
        arm, err = ik.move(sim, target, R, A.OPEN_MM / 1000.0, ticks=20, rounds=3)
        got = sim.data.site_xpos[sid].copy()
        print("dz=%.2f  目标 %s  到达 %s  残差 %.1f mm" %
              (dz, np.round(target, 4), np.round(got, 4), err * 1000), flush=True)

    # 板面中点相对 site 的偏移
    f = A.pad_faces(sim)
    mid = 0.5 * (f["plate_gripper"] + f["plate_moving_jaw_so101_v1"])
    site = sim.data.site_xpos[sid]
    print("\n板面中点 %s   site %s   偏移 %s (m)" %
          (np.round(mid, 4), np.round(site, 4), np.round(mid - site, 4)), flush=True)


if __name__ == "__main__":
    main()
