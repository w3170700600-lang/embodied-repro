# -*- coding: utf-8 -*-
"""开口宽度 × 补偿 的二维对照。

背景：失败集中在方块 y≈-0.166（离盒子后壁 -0.1975 只有 30mm），而开口 82mm 时
      后爪指伸到 pinch_y−41mm = −0.207，正好穿过盒壁。
      同时"合爪推移 17.5mm"主要来自单动爪先空走 26mm 才碰到方块——
      开口越小，空走越少，推移越小，还能避开盒壁。是双赢变量，值得单独扫。

分开量三段位移，定位问题到底是"下探撞方块"还是"合爪推方块"。
"""
import random

import mujoco
import numpy as np

import demo_multi as DM
from demo_multi import COLORS, CUBE_HALF, sample_layout
from demo_smooth import HOME, Robot

SHUT = -0.10
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def ease(t):
    return t * t * (3 - 2 * t)


def grasp(r, cj, qadr, tg, th_open, compensate):
    m, d = r.m, r.d

    def solve(dz, theta=None):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SHUT if theta is None else theta
        mujoco.mj_forward(m, d)
        return r.ik_site(tg + np.array([0, 0, dz]), theta=theta)

    grasp_deg = solve(-0.004, th_open)
    if compensate:
        for _ in range(3):
            r.set_arm(grasp_deg)
            d.qpos[r.qa["gripper"]] = th_open
            mujoco.mj_forward(m, d)
            mid_o = r._tip_center().copy()
            d.qpos[r.qa["gripper"]] = 0.19
            mujoco.mj_forward(m, d)
            mid_c = r._tip_center().copy()
            R = d.xmat[r.bg].reshape(3, 3)
            delta_w = R @ (R.T @ (mid_o - mid_c))
            if np.linalg.norm(delta_w) < 0.0005:
                break
            r.set_arm(HOME)
            grasp_deg = r.ik_site(tg + delta_w + np.array([0, 0, -0.004]), theta=th_open)

    poses = {"above": solve(0.085, th_open), "grasp": grasp_deg, "lift": solve(0.110)}
    cur = r.arm_deg()
    segs = [(cur, poses["above"], 300, th_open, th_open),
            (poses["above"], poses["grasp"], 360, th_open, th_open),
            (poses["grasp"], poses["grasp"], 420, th_open, SHUT),
            (poses["grasp"], poses["lift"], 380, SHUT, SHUT)]
    p_arr = []
    for si, (p0, p1, n, g0, g1) in enumerate(segs):
        for k in range(n):
            t = ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
        p_arr.append(d.qpos[qadr:qadr + 3].copy())
    desc = np.hypot(*(p_arr[1][:2] - p_arr[0][:2])) * 1000
    close = np.hypot(*(p_arr[2][:2] - p_arr[1][:2])) * 1000
    return d.qpos[qadr + 2] > CUBE_HALF + 0.02, desc, close


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]

    print("%-6s %-6s %s" % ("开口θ", "补偿", "成功  下探推移  合爪推移"))
    for th in (0.35, 0.45, 0.55, 0.70, 0.90):
        for comp in (False, True):
            oks, ds, cs = [], [], []
            for i in range(10):
                rng = random.Random(7000 + i)
                tgt = COLORS[i % 3]
                assign = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))
                mujoco.mj_resetData(m, d)
                for c in COLORS:
                    d.qpos[qj[c]:qj[c] + 3] = [assign[c][0], assign[c][1], CUBE_HALF]
                    d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
                r.set_arm(np.zeros(5))
                d.qpos[r.qa["gripper"]] = th
                d.qvel[:] = 0
                mujoco.mj_forward(m, d)
                ok, de, cl = grasp(r, cj, qj[tgt], np.array([assign[tgt][0], assign[tgt][1], CUBE_HALF]), th, comp)
                oks.append(ok)
                ds.append(de)
                cs.append(cl)
            print("  %.2f  %-5s  %2d/10   %5.1fmm    %5.1fmm"
                  % (th, "有" if comp else "无", sum(oks), np.median(ds), np.median(cs)))


if __name__ == "__main__":
    main()
