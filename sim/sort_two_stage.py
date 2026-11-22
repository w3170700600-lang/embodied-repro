# -*- coding: utf-8 -*-
"""三色分类搬取（两次搬运法）：逐块投料到工位 → 抓起 → 搬进对应盒。

为什么"两次搬运"：可抓取工位只有约 40x40mm，三个 30mm 方块同时摆放会重叠弹开。
所以每轮只把当前目标块放到工位，其余两块暂存在远处桌面（仿真里等价于依次投料）。
每个方块走完整链路：工位抓取 → 分步 IK 平移 → 松爪落盒。

跑法：
    D:/mujoco-env/Scripts/python.exe sort_two_stage.py
    D:/mujoco-env/Scripts/python.exe sort_two_stage.py --video out/sort.mp4
"""
import argparse
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import retarget as R
from grasp_slide import SlideSim
from ik_tool import ToolIK

R.SCENE = "so101/scene_task_grip6.xml"   # 板高 15mm 对齐场景（生成抓取轨迹用）
SCENE = "so101/scene_sort_visual.xml"    # 分类场景：3 盒 + 30mm 方块 + 降低的盒壁
GRAB = (0.245, -0.200)                   # 唯一可抓工位（抓起稳定 167mm）
PARK = (0.45, 0.15)                      # 暂存位（远处桌面，等价"未投料"）
BIN = {"red": (0.150, -0.235), "green": (0.225, -0.235), "blue": (0.300, -0.235)}
JN = {c: "block_%s_free" % c for c in BIN}
COLORS = ["red", "green", "blue"]
CLOSE = 0.016
OPEN = 0.050
BIN_HALF, BIN_H = 0.033, 0.045


def qadr(m, c):
    return m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, JN[c])]


def set_block(m, d, c, xy, parked=False):
    a = qadr(m, c)
    if parked:
        d.qpos[a:a + 3] = [PARK[0] + 0.05 * COLORS.index(c), PARK[1], 0.015]
    else:
        d.qpos[a:a + 3] = [xy[0], xy[1], 0.015]
    d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    d.qvel[a:a + 6] = 0.0


def transport_one(sim, tr, ss, color, writer=None, ren=None):
    """把 color 从工位抓起，搬进对应盒。返回 (成功, 落点)。"""
    m, d = sim.model, sim.data
    ca = qadr(m, color)
    bx, by = BIN[color]

    # 1) 工位抓取
    for i, arm in enumerate(tr):
        sim.cmd(arm, ss[i])
        sim.step()
        if writer is not None and i % 4 == 0:
            ren.update_scene(d, camera="front")
            writer.write(ren.render()[:, :, ::-1])
    z_grab = d.qpos[ca + 2]
    if z_grab < 0.04:
        return False, d.qpos[ca:ca + 3].copy(), "抓取失败"

    # 2) 分步 IK 搬到目标盒上方（补偿夹持点偏移）
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    ik = ToolIK(sim)
    Rd = d.site_xmat[sid].reshape(3, 3).copy()
    off = d.qpos[ca:ca + 3] - d.site_xpos[sid]
    tgt = np.array([bx, by, 0.13]) - off
    s0 = d.site_xpos[sid].copy()
    arm = np.rad2deg(d.qpos[sim.qid[:5]]).copy()
    for k in range(4):
        way = s0 + (tgt - s0) * (k + 1) / 4.0
        arm, err = ik.move(sim, way, Rd, CLOSE, ticks=8, rounds=2)
        if writer is not None:
            ren.update_scene(d, camera="front")
            writer.write(ren.render()[:, :, ::-1])
    for _ in range(12):
        sim.cmd(arm, CLOSE)
        sim.step()

    # 3) 松爪落盒
    for k in range(26):
        sim.cmd(arm, CLOSE + (OPEN - CLOSE) * (k + 1) / 26)
        sim.step()
    for _ in range(50):
        sim.cmd(arm, OPEN)
        sim.step()
    if writer is not None:
        for _ in range(20):
            ren.update_scene(d, camera="front")
            writer.write(ren.render()[:, :, ::-1])

    p = d.qpos[ca:ca + 3].copy()
    ok = abs(p[0] - bx) < BIN_HALF and abs(p[1] - by) < BIN_HALF and p[2] < BIN_H
    return ok, p, "入盒" if ok else "未入盒"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="red,green,blue")
    ap.add_argument("--video", default="")
    a = ap.parse_args()
    order = [c.strip() for c in a.order.split(",")]

    tr, _ = R.retarget(GRAB, close=CLOSE)
    ss = R.slides(len(tr), CLOSE)

    sim = SlideSim(SCENE)
    m, d = sim.model, sim.data

    writer = ren = None
    if a.video:
        import cv2
        os.makedirs(os.path.dirname(a.video) or ".", exist_ok=True)
        ren = mujoco.Renderer(m, 480, 640)
        writer = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))

    # 初始：第一块在工位，其余暂存远处（仿真里等价"依次投料"到工位）
    mujoco.mj_resetData(m, d)
    d.qpos[sim.qid[:5]] = np.deg2rad(tr[0][:5])
    d.ctrl[sim.cid[:5]] = np.deg2rad(tr[0][:5])
    d.qpos[sim.qid[5]] = 0.060
    d.ctrl[sim.cid[5]] = 0.060
    set_block(m, d, order[0], GRAB)
    for c in order[1:]:
        set_block(m, d, c, None, parked=True)
    mujoco.mj_forward(m, d)
    for _ in range(20):
        sim.cmd(tr[0], 0.060)
        sim.step()

    def back_home():
        """从当前末态张爪回到抓取起点，避让已入盒的方块。"""
        cur = np.rad2deg(d.qpos[sim.qid[:5]]).copy()
        goal = tr[0][:5]
        for k in range(40):
            w = (k + 1) / 40.0
            sim.cmd(cur + (goal - cur) * w, 0.060)
            sim.step()

    print("三色分类搬取（两次搬运法·真连续）: %s" % " -> ".join(order), flush=True)
    print("工位 (%.3f,%.3f), 盒 %s" % (GRAB[0], GRAB[1], BIN), flush=True)
    ok_n = 0
    for i, color in enumerate(order):
        if i > 0:
            back_home()
            set_block(m, d, color, GRAB)      # 下一块投料到工位
            mujoco.mj_forward(m, d)
            for _ in range(15):
                sim.cmd(tr[0], 0.060)
                sim.step()

        ok, p, msg = transport_one(sim, tr, ss, color, writer, ren)
        ok_n += ok
        print("  %-6s 抓后搬运 -> 落点 (%.3f,%.3f,%.3f) %s盒 %s" %
              (color, p[0], p[1], p[2], color, "OK" if ok else "FAIL"), flush=True)

    # 静置 2 秒，检查所有方块都稳定留在对应盒
    for _ in range(60):
        sim.cmd(tr[0], 0.060)
        sim.step()
    print("\n=== 静置 2s 后终检 ===", flush=True)
    final_ok = 0
    for c in order:
        p = d.qpos[qadr(m, c):qadr(m, c) + 3]
        bx, by = BIN[c]
        ink = abs(p[0] - bx) < BIN_HALF and abs(p[1] - by) < BIN_HALF and p[2] < BIN_H
        final_ok += ink
        print("  %-6s %s %s" % (c, np.round(p, 3), "在盒" if ink else "出盒"), flush=True)

    print("\n入盒 %d/%d，静置后仍正确 %d/%d" % (ok_n, len(order), final_ok, len(order)), flush=True)
    if writer is not None:
        writer.release()
        print("录像 -> %s" % a.video, flush=True)

if __name__ == "__main__":
    main()
