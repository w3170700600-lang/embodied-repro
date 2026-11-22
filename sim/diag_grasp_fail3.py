# -*- coding: utf-8 -*-
"""闭合补偿方向实测：无补偿 / +delta / -delta 三组对照。

指标不是只看成功率，更看**合爪瞬间方块被推了多少**（before_close → after_close）：
单动爪闭合时方块会被推向定爪 15–20mm，如果补偿方向对，这个推移应该降到几毫米。
"""
import random

import mujoco
import numpy as np

import demo_multi as DM
from demo_multi import COLORS, CUBE_HALF, sample_layout
from demo_smooth import HOME, Robot

OPEN, SHUT = 0.90, -0.10
PARK = {c: (0.55, 0.10 + 0.06 * i) for i, c in enumerate(COLORS)}
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def ease(t):
    return t * t * (3 - 2 * t)


def grasp(r, cj, qadr, tg, sign):
    """sign=0 不补偿；+1 / -1 决定 delta_w 的符号。返回 (ok, 合爪推移mm, 提起z)。"""
    m, d = r.m, r.d

    def solve(dz, theta=None):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SHUT if theta is None else theta
        mujoco.mj_forward(m, d)
        return r.ik_site(tg + np.array([0, 0, dz]), theta=theta)

    grasp_deg = solve(-0.004, OPEN)
    if sign:
        for _ in range(3):
            r.set_arm(grasp_deg)
            d.qpos[r.qa["gripper"]] = OPEN
            mujoco.mj_forward(m, d)
            mid_o = r._tip_center().copy()
            d.qpos[r.qa["gripper"]] = 0.19
            mujoco.mj_forward(m, d)
            mid_c = r._tip_center().copy()
            R = d.xmat[r.bg].reshape(3, 3)
            delta_w = sign * (R @ (R.T @ (mid_o - mid_c)))
            if np.linalg.norm(delta_w) < 0.0005:
                break
            r.set_arm(HOME)
            grasp_deg = r.ik_site(tg + delta_w + np.array([0, 0, -0.004]), theta=OPEN)

    poses = {"above": solve(0.085, OPEN), "grasp": grasp_deg, "lift": solve(0.110)}
    cur = r.arm_deg()
    segs = [(cur, poses["above"], 300, OPEN, OPEN),
            (poses["above"], poses["grasp"], 360, OPEN, OPEN),
            (poses["grasp"], poses["grasp"], 420, OPEN, SHUT),
            (poses["grasp"], poses["lift"], 380, SHUT, SHUT)]
    push = None
    for si, (p0, p1, n, g0, g1) in enumerate(segs):
        for k in range(n):
            t = ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
        if si == 1:
            p_close0 = d.qpos[qadr:qadr + 3].copy()
        if si == 2:
            p_close1 = d.qpos[qadr:qadr + 3].copy()
            push = np.hypot(*(p_close1[:2] - p_close0[:2])) * 1000
    z = d.qpos[qadr + 2]
    return z > CUBE_HALF + 0.02, push, z * 1000


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]

    for sign, name in ((0, "无补偿"), (1, "+delta"), (-1, "-delta")):
        oks, pushes = [], []
        for i in range(10):
            rng = random.Random(7000 + i)
            tgt = COLORS[i % 3]
            assign = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))
            mujoco.mj_resetData(m, d)
            for c in COLORS:
                d.qpos[qj[c]:qj[c] + 3] = [assign[c][0], assign[c][1], CUBE_HALF]
                d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
            r.set_arm(np.zeros(5))
            d.qpos[r.qa["gripper"]] = OPEN
            d.qvel[:] = 0
            mujoco.mj_forward(m, d)
            ok, push, z = grasp(r, cj, qj[tgt], np.array([assign[tgt][0], assign[tgt][1], CUBE_HALF]), sign)
            oks.append(ok)
            pushes.append(push)
        print("  %-6s 成功 %2d/10   合爪推移 中位 %5.1fmm  max %5.1fmm"
              % (name, sum(oks), np.median(pushes), max(pushes)))


if __name__ == "__main__":
    main()
