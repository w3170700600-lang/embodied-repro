# -*- coding: utf-8 -*-
"""三层堆叠：检验"误差累积"能不能把任务推到脚本搞不定的区间。

两层时脚本 94%——因为每一层都只需对准正下方那块，静力学一次就算清了。
三层不一样：第二层只要有 4mm 偏差，第三层的可放区域就从 ±15mm 收窄到 ±11mm，
而且第二层自己可能微微倾斜，第三层放上去时会放大。

如果三层明显掉到 60~70%，那"选放置点/选放置姿态"就是真问题，
而判断"这一层放上去稳不稳"正是需要预测接触后果的地方。
"""
import random
import sys

import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def pick_place(r, cj, qj, color, src_xy, dst_xy, dst_top_z, place_gap=0.002):
    """抓 color 方块，放到 (dst_xy, dst_top_z) 上。dst_top_z 是支撑面高度。"""
    m, d = r.m, r.d
    src = np.array(src_xy)
    dst = np.array(dst_xy)

    def solve(t, dz, theta=None):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SD.SHUT if theta is None else theta
        mujoco.mj_forward(m, d)
        return r.ik_site(np.array([t[0], t[1], CUBE_HALF + dz]), theta=theta)

    above = solve(src, 0.085, SD.OPEN)
    grasp = solve(src, -0.004, SD.OPEN)
    lift = solve(src, 0.095)
    # 放置位：方块中心 = 支撑面 + 半高 + 间隙
    place_dz = (dst_top_z + CUBE_HALF + place_gap) - CUBE_HALF
    over = solve((dst[0], dst[1]), max(0.095, place_dz + 0.055))
    lower = solve((dst[0], dst[1]), place_dz)
    up = solve((dst[0], dst[1]), max(0.140, place_dz + 0.075))

    segs = [
        (r.arm_deg(), above, 300, SD.OPEN, SD.OPEN),
        (above, above, 150, SD.OPEN, SD.OPEN),
        (above, grasp, 420, SD.OPEN, SD.OPEN),
        (grasp, grasp, 200, SD.OPEN, SD.OPEN),
        (grasp, grasp, 420, SD.OPEN, SD.SHUT),
        (grasp, lift, 380, SD.SHUT, SD.SHUT),
        (lift, over, 480, SD.SHUT, SD.SHUT),
        (over, lower, 340, SD.SHUT, SD.SHUT),
        (lower, lower, 200, SD.SHUT, SD.WIDE),
        (lower, up, 300, SD.WIDE, SD.WIDE),
    ]
    for p0, p1, n, g0, g1 in segs:
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    r = Robot(SD.SCENE)
    m, d = r.m, r.d
    m.opt.timestep = SD.DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in ("red", "green", "blue")}

    base = np.array([0.262, -0.140])
    print("  %-4s %-30s %-9s %-8s %s" % ("ep", "红块 / 蓝块 最终", "塔高", "顶层倾斜", "结果"))
    n_ok = 0
    for ep in range(n):
        rng = random.Random(700 + ep)
        s_red = base + np.array([-0.055 + rng.uniform(-0.004, 0.004), rng.uniform(-0.008, 0.008)])
        s_blue = base + np.array([rng.uniform(0.050, 0.062), rng.uniform(-0.010, 0.010)])

        mujoco.mj_resetData(m, d)
        for c, p in (("green", base), ("red", s_red), ("blue", s_blue)):
            d.qpos[qj[c]:qj[c] + 3] = [p[0], p[1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = SD.OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)

        # 第一层：红 → 绿上（绿顶面 0.030）
        pick_place(r, cj, qj, "red", s_red, base, 0.030)
        p1 = d.qpos[qj["red"]:qj["red"] + 3].copy()
        layer1_ok = 0.035 < p1[2] < 0.055

        # 第二层：蓝 → 红上（红顶面 0.060）
        pick_place(r, cj, qj, "blue", s_blue, p1[:2], 0.060)
        p2 = d.qpos[qj["blue"]:qj["blue"] + 3].copy()
        t2 = SD.tilt_deg(d.qpos[qj["blue"] + 3:qj["blue"] + 7])
        on_top = 0.065 < p2[2] < 0.090
        ok = layer1_ok and on_top and abs(p2[0] - p1[0]) < 0.012 and abs(p2[1] - p1[1]) < 0.012 and t2 < 15
        n_ok += ok
        print("  %2d   红(%.3f,%.3f,%.0fmm) 蓝(%.3f,%.3f,%.0fmm)  %5.0fmm  %5.1f°   %s"
              % (ep + 1, p1[0], p1[1], p1[2] * 1000, p2[0], p2[1], p2[2] * 1000,
                 (p2[2] - CUBE_HALF) * 1000, t2, "✓" if ok else "✗"), flush=True)

    print("\n==== 三层堆叠 脚本成功率 %d/%d = %.0f%% ====" % (n_ok, n, 100 * n_ok / n))
    print("（两层是 94%，掉多少就看误差累积有多狠）")


if __name__ == "__main__":
    main()
