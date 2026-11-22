# -*- coding: utf-8 -*-
"""完整搬运：抓起方块 → 抬升 → 平移到盒子 → 松爪 → 落盒判据。

跑法：
    D:/mujoco-env/Scripts/python.exe grip_transport.py
    D:/mujoco-env/Scripts/python.exe grip_transport.py --video out/transport.mp4
"""
import argparse
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from grasp_slide import SlideSim, TRAJ
from ik_tool import ToolIK

SCENE = "so101/scene_task_bin.xml"
BIN = (0.150, -0.235)
BIN_HALF = 0.029
BIN_H = 0.025
CUBE0 = (0.251, -0.201, 0.017)
LIFT_Z = 0.13          # 搬运时的抬升高度


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--hold-s", type=float, default=2.0)
    a = ap.parse_args()

    traj = np.load(TRAJ).astype(float)
    sim = SlideSim(SCENE)
    sim.reset(traj[0][:5], 0.060, list(CUBE0))
    m, d = sim.model, sim.data
    ca = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

    writer = None
    if a.video:
        import cv2
        ren = mujoco.Renderer(m, 480, 640)
        writer = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))

    def frame(arm, slide):
        sim.cmd(arm, slide)
        sim.step()
        if writer is not None:
            ren.update_scene(d, camera="front")
            writer.write(ren.render()[:, :, ::-1])

    # ---- 1. 接近 + 合爪 + 抬升（示教轨迹）----
    for i in range(274):
        s = (0.060 if i < 232 else
             (0.060 + (0.018 - 0.060) * (i - 232) / 24.0 if i < 256 else 0.018))
        frame(traj[i][:5], s)
    z_grab = d.qpos[ca + 2]
    print("1) 抓取后 方块 z = %.3f m  %s" % (z_grab, "✓" if z_grab > 0.05 else "✗ 没抓起来"))
    if z_grab < 0.05:
        print("   抓取失败，终止")
        return 1

    # ---- 2. IK 平移到盒子上方（补偿夹持点与站点的偏移）----
    ik = ToolIK(sim)
    R = d.site_xmat[sid].reshape(3, 3).copy()
    arm = np.rad2deg(d.qpos[sim.qid[:5]]).copy()
    cube = d.qpos[ca:ca + 3].copy()
    site = d.site_xpos[sid].copy()
    offset = cube - site                      # 方块相对站点的偏移
    target = np.array([BIN[0], BIN[1], LIFT_Z + 0.015]) - offset

    # 分 4 段靠近，每段只走 1/4，避免一次大范围 IK 跳到别的构型分支
    site0 = d.site_xpos[sid].copy()
    arm2, err = np.rad2deg(d.qpos[sim.qid[:5]]).copy(), 0.0
    for k in range(4):
        way = site0 + (target - site0) * (k + 1) / 4.0
        arm2, err = ik.move(sim, way, R, 0.018, ticks=8, rounds=2)
        print("   第 %d 段 残差 %.1f mm  方块 (%.3f, %.3f)" %
              (k + 1, err * 1000, d.qpos[ca], d.qpos[ca + 1]))
    for _ in range(15):                       # 稳定一下
        frame(arm2, 0.018)
    print("2) 搬运后 IK 残差 %.1f mm  方块 (%.3f, %.3f, %.3f)" %
          (err * 1000, *d.qpos[ca:ca + 3]))

    # ---- 3. 松爪，让方块落进盒子 ----
    for k in range(28):
        frame(arm2, 0.018 + (0.048 - 0.018) * (k + 1) / 28)
    for _ in range(int(a.hold_s * 30)):
        frame(arm2, 0.048)

    p = d.qpos[ca:ca + 3].copy()
    in_bin = (abs(p[0] - BIN[0]) < BIN_HALF and abs(p[1] - BIN[1]) < BIN_HALF
              and p[2] < BIN_H + 0.02)
    print("3) 落点 (%.3f, %.3f, %.3f)  %s" % (*p, "✓ 入盒" if in_bin else "✗ 未入盒"))
    if writer is not None:
        writer.release()
        print("录像 -> %s" % a.video)
    return 0 if in_bin else 2


if __name__ == "__main__":
    sys.exit(main())
