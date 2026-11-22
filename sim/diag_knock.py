# -*- coding: utf-8 -*-
"""量一下「抓取时把方块撞飞」到底有多剧烈。

背景：之前的 diag_push_* 系列测的是「故意轻撞一下」，方块只滑 56mm / 0.2s 就停，
在那个尺度上「抓前再看一眼」就足够了，世界模型没有用武之地。

但真机上常见的失败不是轻撞，而是**夹爪带着抓取速度下探、位置偏了十几毫米**，
直接把方块顶飞。这种初速和翻滚姿态完全不同，滑行距离和停滞时间可能差一个数量级。

这个脚本就模拟后者：给下探目标人为加偏移（等价于感知/标定误差），
合爪后让方块自己跑 2 秒，记录位移、峰值速度、滑停时间、最终姿态。

输出决定后续要不要在这个尺度上重测世界模型。
"""
import argparse

import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = "so101/scene_stack.xml"
DT = 1.0 / 500
WATCH = 1000            # 合爪后观察 2.0 秒
OPEN = 0.55


def tilt_deg(q):
    w, x, y, z = q
    return float(np.rad2deg(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))


def knock(r, cj, qadr, dj, x0, y0, off_mm, gap_mm, slow):
    """对准 (x0, y0+off) 下探并合爪，返回方块运动统计。"""
    m, d = r.m, r.d
    mujoco.mj_resetData(m, d)
    d.qpos[qadr:qadr + 3] = [x0, y0, CUBE_HALF]
    d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
    r.set_arm(np.zeros(5))
    d.qpos[r.qa["gripper"]] = OPEN
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    p_start = d.qpos[qadr:qadr + 3].copy()

    off = off_mm / 1000.0
    tg = (x0, y0 + off)

    def solve(xy, z, th=OPEN):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = th
        mujoco.mj_forward(m, d)
        return r.ik_site(np.array([xy[0], xy[1], z]), theta=th)

    above = solve(tg, CUBE_HALF + 0.085 + gap_mm / 1000.0)
    grasp = solve(tg, CUBE_HALF - 0.004 + gap_mm / 1000.0)
    segs = [(r.arm_deg(), above, 300, OPEN, OPEN),
            (above, above, 150, OPEN, OPEN),
            (above, grasp, 340 if slow else 140, OPEN, OPEN),   # 下探速度
            (grasp, grasp, 160, OPEN, OPEN),
            (grasp, grasp, 420, OPEN, SD.SHUT)]
    for p0, p1, n, g0, g1 in segs:
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)

    # 合爪后自由演化
    vmax, stop_t, pos = 0.0, None, []
    for k in range(WATCH):
        d.ctrl[cj["gripper"]] = SD.SHUT
        mujoco.mj_step(m, d)
        v = float(np.linalg.norm(d.qvel[dj:dj + 2]))
        vmax = max(vmax, v)
        if v < 0.005 and stop_t is None and k > 40:
            stop_t = k * DT
        if k % 10 == 0:
            pos.append(d.qpos[qadr:qadr + 2].copy())
    p_end = d.qpos[qadr:qadr + 3].copy()
    disp = float(np.linalg.norm(p_end[:2] - p_start[:2]) * 1000)
    return dict(disp=disp, vmax=vmax, stop=stop_t,
                tilt=tilt_deg(d.qpos[qadr + 3:qadr + 7]),
                lifted=bool(p_end[2] > CUBE_HALF + 0.02),
                path=pos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", type=float, default=0.0,
                    help="下探时夹爪比正常再抬高多少 mm（更快的冲击）")
    a = ap.parse_args()

    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")
    qadr, dj = m.jnt_qposadr[jid], m.jnt_dofadr[jid]

    x0, y0 = 0.265, -0.115
    print("下探目标偏移（模拟感知误差）对「撞飞」的影响")
    print("  %-8s %-10s %-12s %-10s %-9s %s" %
          ("偏移", "位移", "峰值速度", "滑停时间", "倾斜", "结果"))
    for off in (0, -4, -8, -12, -16, -20, 8, 12):
        for slow in (True,):
            res = knock(r, cj, qadr, dj, x0, y0, off, a.gap, slow)
            tag = "被抓走" if res["lifted"] else (
                "原地" if res["disp"] < 3 else "撞飞")
            print("  %-8s %6.0fmm  %7.0fmm/s  %-10s %6.1f°  %s" %
                  ("%+dmm" % off, res["disp"], res["vmax"] * 1000,
                   ("%.2fs" % res["stop"]) if res["stop"] is not None else ">2s",
                   res["tilt"], tag), flush=True)


if __name__ == "__main__":
    main()
