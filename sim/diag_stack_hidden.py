# -*- coding: utf-8 -*-
"""隐藏参数测试：方块质量与摩擦随机、但脚本不知道。

这是让世界模型变得**不可替代**的关键设计。
静力学可以算"偏移 10mm 会倒"，但它需要知道质量和摩擦系数；
如果这两者是随机的、观察不到的，静力学就失效了，只能靠"看动力学响应去推断"——
而那正是世界模型（或系统辨识）该干的事。

本脚本只回答一个问题：脚本用固定参数时，隐藏参数能把成功率打到多低。
如果还是 90%+，说明这条也不通；如果掉到 60~75%，世界模型才有活儿干。
"""
import random

import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import Robot


def main():
    r = Robot(SD.SCENE)
    m, d = r.m, r.d
    m.opt.timestep = SD.DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in ("red", "green")}
    gid = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_%s_geom" % c)
           for c in ("red", "green")}
    bid = {c: m.geom_bodyid[gid[c]] for c in ("red", "green")}
    base_mass = {c: float(m.body_mass[bid[c]]) for c in ("red", "green")}
    base_fric = m.geom_friction[gid["red"]].copy()
    print("原始：质量 %.1fg  摩擦 %s" % (base_mass["red"] * 1000, np.round(base_fric, 2)))

    dst = np.array([0.262, -0.140])
    src = np.array([0.205, -0.120])
    print("\n  %-4s %-18s %-8s %-8s %s" % ("ep", "质量/摩擦（隐藏）", "最终z", "倾斜", "结果"))
    n_ok = 0
    n = 14
    for ep in range(n):
        rng = random.Random(500 + ep)
        mass = rng.uniform(0.018, 0.045)          # 18~45g
        fric = rng.uniform(0.45, 2.0)
        m.body_mass[bid["red"]] = mass
        m.geom_friction[gid["red"]] = [fric, 0.05, 0.001]

        mujoco.mj_resetData(m, d)
        for c, p in (("red", src), ("green", dst)):
            d.qpos[qj[c]:qj[c] + 3] = [p[0], p[1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = SD.OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        res = SD.run_stack(r, cj, qj, src, dst)
        n_ok += res["ok"]
        print("  %2d   %5.0fg / %.2f       %6.1fmm  %5.1f°   %s"
              % (ep + 1, mass * 1000, fric, res["z"] * 1000, res["tilt_a"],
                 "✓" if res["ok"] else "✗"), flush=True)

    print("\n==== 隐藏参数下脚本成功率 %d/%d = %.0f%% ====" % (n_ok, n, 100 * n_ok / n))
    m.body_mass[bid["red"]] = base_mass["red"]
    m.geom_friction[gid["red"]] = base_fric


if __name__ == "__main__":
    main()
