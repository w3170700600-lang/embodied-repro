# -*- coding: utf-8 -*-
"""三色分类搬取：三个 20mm 方块 → 各自颜色的盒子。

流程（对每个方块）：
  retarget 抓取轨迹 → IK 分步搬到目标盒上方 → 松爪 → 落盒判据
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
import auto_grasp_flat as A
from retarget import retarget as _retarget_base, slides

SCENE = "so101/scene_sort_final.xml"
# 三个方块起始位（扫网格得到，两两间距 28.3mm）
SPAWN = {"red": (0.235, -0.215), "green": (0.255, -0.195), "blue": (0.275, -0.175)}
# 三个盒子（场景里 bin_*_floor 的位置）
BIN = {"red": (0.150, -0.235), "green": (0.225, -0.235), "blue": (0.300, -0.235)}
BIN_HALF, BIN_H = 0.033, 0.025
CLOSE = 0.012
LIFT_Z = 0.12


def block_qadr(sim, color):
    return sim.model.jnt_qposadr[
        mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % color)]


def place_all(sim, arm0=None):
    """把三个方块摆到起始位，静置稳定。"""
    m, d = sim.model, sim.data
    for c, (x, y) in SPAWN.items():
        a = block_qadr(sim, c)
        d.qpos[a:a + 3] = [x, y, 0.011]
        d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        d.qvel[a:a + 6] = 0.0
    mujoco.mj_forward(m, d)
    arm0 = np.load(TRAJ).astype(float)[0][:5] if arm0 is None else arm0
    for _ in range(30):
        sim.cmd(arm0, 0.060)
        sim.step()


def run_one(sim, color, steps=274, verbose=True):
    """抓一个方块并搬到对应盒。返回落点。"""
    m, d = sim.model, sim.data
    ca = block_qadr(sim, color)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    x, y = SPAWN[color]

    # --- 1) retarget 抓取（用 task_grip7 的已验证轨迹，关节角直接复用）---
    import retarget as R
    R.SCENE = "so101/scene_task_grip7.xml"
    tr, _ = R.retarget((x, y), close=CLOSE)
    sim.reset(tr[0], 0.060)     # 摆臂 + 张开夹爪
    place_all(sim, tr[0])       # 用同一姿态摆方块，避免初始跳变
    ss = slides(len(tr), CLOSE) # 张开 232 步 → 合爪 → 保持
    for i in range(len(tr)):
        sim.cmd(tr[i], ss[i])
        sim.step()
    z_grab = d.qpos[ca + 2]
    if z_grab < 0.04:
        if verbose:
            print("  %s 抓取失败 (z=%.3f)" % (color, z_grab))
        return None

    # --- 2) 分步 IK 搬到目标盒上方 ---
    bx, by = BIN[color]
    ik = ToolIK(sim)
    Rd = d.site_xmat[sid].reshape(3, 3).copy()
    cube = d.qpos[ca:ca + 3].copy()
    site = d.site_xpos[sid].copy()
    off = cube - site
    tgt = np.array([bx, by, LIFT_Z + 0.01]) - off
    site0 = d.site_xpos[sid].copy()
    arm = np.rad2deg(d.qpos[sim.qid[:5]]).copy()
    for k in range(4):
        way = site0 + (tgt - site0) * (k + 1) / 4.0
        arm, _err = ik.move(sim, way, Rd, CLOSE, ticks=8, rounds=2)
    for _ in range(12):
        sim.cmd(arm, CLOSE)
        sim.step()

    # --- 3) 松爪落盒 ---
    for k in range(26):
        sim.cmd(arm, CLOSE + (0.048 - CLOSE) * (k + 1) / 26)
        sim.step()
    for _ in range(50):
        sim.cmd(arm, 0.048)
        sim.step()

    p = d.qpos[ca:ca + 3].copy()
    ok = (abs(p[0] - bx) < BIN_HALF and abs(p[1] - by) < BIN_HALF
          and p[2] < BIN_H + 0.02)
    if verbose:
        print("  %-6s 抓取✓ 落点(%.3f,%.3f,%.3f) → %s盒 %s" %
              (color, p[0], p[1], p[2], color, "✓" if ok else "✗"))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="red,green,blue")
    ap.add_argument("--video", default="")
    a = ap.parse_args()

    sim = SlideSim(SCENE)
    place_all(sim)
    order = [c.strip() for c in a.order.split(",")]

    writer = None
    if a.video:
        import cv2
        ren = mujoco.Renderer(sim.model, 480, 640)
        writer = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))

    print("三色分类搬取：%s" % " → ".join(order))
    ok_n = 0
    for color in order:
        p = run_one(sim, color)
        if p is not None:
            bx, by = BIN[color]
            if abs(p[0] - bx) < BIN_HALF and abs(p[1] - by) < BIN_HALF and p[2] < BIN_H + 0.02:
                ok_n += 1
        if writer is not None:
            ren.update_scene(sim.data, camera="front")
            writer.write(ren.render()[:, :, ::-1])

    print("\n分类成功 %d/%d" % (ok_n, len(order)))
    if writer is not None:
        writer.release()
        print("录像 -> %s" % a.video)


if __name__ == "__main__":
    main()
