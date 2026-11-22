# -*- coding: utf-8 -*-
"""密集阵列搬运基线：4 块 2×2 紧邻，抓走一块，其余三块必须纹丝不动。

为什么这比前面的任务更需要"预测"：
  方块间距 8mm，而爪指厚约 2mm。下探时爪指必须从缝隙里挤进去，
  一旦姿态略偏就会蹭到邻居。而"蹭到之后邻居会被推多远、会不会连带翻倒"
  是接触动力学问题——静力学只能判断"静止时稳不稳"，算不出这个。

判定：目标方块搬到指定区域，且**其余三块位移都 < 5mm**。
跑法：D:/mujoco-env/Scripts/python.exe pack_demo.py --n 16
"""
import argparse

import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = "so101/scene_pack.xml"
NAMES = ["pk0", "pk1", "pk2", "pk3"]
DROP = np.array([0.205, -0.100])      # 搬到左上角空地


def build_pack(m, d, qadr, spacing, center=(0.262, -0.130)):
    """2×2 阵列，中心间距 = 30mm + spacing。"""
    step = CUBE_HALF * 2 + spacing
    offs = [(-step / 2, -step / 2), (step / 2, -step / 2),
            (-step / 2, step / 2), (step / 2, step / 2)]
    for n, (dx, dy) in zip(NAMES, offs):
        d.qpos[qadr[n]:qadr[n] + 3] = [center[0] + dx, center[1] + dy, CUBE_HALF]
        d.qpos[qadr[n] + 3:qadr[n] + 7] = [1, 0, 0, 0]


def grab(r, cj, target_xy, lift_z=0.095, theta=SD.OPEN):
    """抓到 target_xy 并提起。返回消耗步数。"""
    m, d = r.m, r.d
    tg = np.array([target_xy[0], target_xy[1], CUBE_HALF])

    def solve(dz, th=None):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SD.SHUT if th is None else th
        mujoco.mj_forward(m, d)
        return r.ik_site(tg + np.array([0, 0, dz]), theta=th)

    above = solve(0.085, theta)
    grasp = solve(-0.004, theta)
    lift = solve(lift_z)
    segs = [(r.arm_deg(), above, 300, theta, theta),
            (above, above, 150, theta, theta),
            (above, grasp, 420, theta, theta),
            (grasp, grasp, 200, theta, theta),
            (grasp, grasp, 420, theta, SD.SHUT),
            (grasp, lift, 380, SD.SHUT, SD.SHUT)]
    for p0, p1, n, g0, g1 in segs:
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--spacing", type=float, default=0.008, help="方块间距（米）")
    ap.add_argument("--theta", type=float, default=SD.OPEN, help="下探开角")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = SD.DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qadr = {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "%s_free" % n)]
            for n in NAMES}

    print("间距 %.0fmm，开角 %.2f，抓取目标 = 阵列最左后那块" % (a.spacing * 1000, a.theta))
    print("  %-4s %-8s %-9s %-28s %s" % ("ep", "抓取z", "目标位移", "邻居位移（其余三块）", "结果"))
    n_ok = 0
    for ep in range(a.n):
        mujoco.mj_resetData(m, d)
        build_pack(m, d, qadr, a.spacing)
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = a.theta
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        p0 = {n: d.qpos[qadr[n]:qadr[n] + 3].copy() for n in NAMES}

        grab(r, cj, p0["pk0"][:2], theta=a.theta)
        p1 = {n: d.qpos[qadr[n]:qadr[n] + 3].copy() for n in NAMES}
        z_grab = p1["pk0"][2]
        grabbed = z_grab > CUBE_HALF + 0.02
        nb = {n: float(np.hypot(*(p1[n][:2] - p0[n][:2])) * 1000) for n in NAMES[1:]}
        worst = max(nb.values())
        ok = grabbed and worst < 5.0
        n_ok += ok
        print("  %2d   %6.1fmm  %6.1fmm   %-28s %s"
              % (ep + 1, z_grab * 1000,
                 float(np.hypot(*(p1["pk0"][:2] - p0["pk0"][:2])) * 1000),
                 " ".join("%s:%.1f" % (n[2:], nb[n]) for n in NAMES[1:]),
                 "✓" if ok else ("✗抓空" if not grabbed else "✗碰倒邻居")), flush=True)

    print("\n==== 密集阵列基线 %d/%d = %.0f%% ====" % (n_ok, a.n, 100 * n_ok / a.n))
    print("（判定：抓起目标 + 其余三块位移都 <5mm）")


if __name__ == "__main__":
    main()
