# -*- coding: utf-8 -*-
"""候选抓取点的差异，在合爪早期（25 步 = 100ms）是否已经可分辨。

为什么先做这个：世界模型开环预测的能力边界很清楚——
  10 步 0.3mm、25 步 0.7mm、50 步 2.0mm、100 步 5mm。
而完整抓取是 730 步，预测到最后误差几十 mm，不可能分辨 6mm 的候选差异。
所以只有当"好/坏候选的差异在 25 步内就显现"时，用 WM 排序才有物理基础。

本脚本用真实仿真测：同一个方块，用 9 个候选点（±6mm）各抓一次，记录
  · 合爪 25 步后的方块位移
  · 合爪结束时（420 步）的位移
  · 最终是否抓起来
看早期信号与最终成败的相关性有多强。
"""
import itertools

import mujoco
import numpy as np

from demo_multi import COLORS, CUBE_HALF
from demo_smooth import HOME, Robot, ease

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
OPEN, SHUT = 0.55, -0.10


def run_cand(r, d, m, cj, qadr, tg, nclose_probe=25):
    """下探到 grasp 位 → 合爪 nclose_probe 步（记录位移）→ 合到 SHUT → 提起。"""
    def solve(dz, theta=None):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SHUT if theta is None else theta
        mujoco.mj_forward(m, d)
        return r.ik_site(tg + np.array([0, 0, dz]), theta=theta)

    above = solve(0.085, OPEN)
    grasp = solve(-0.004, OPEN)
    lift = solve(0.110)
    cur = r.arm_deg()
    segs = [(cur, above, 300, OPEN, OPEN), (above, grasp, 360, OPEN, OPEN)]
    for p0, p1, n, g0, g1 in segs:
        for k in range(n):
            t = ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)

    p_at_grasp = d.qpos[qadr:qadr + 3].copy()
    # 合爪前 nclose_probe 步
    for k in range(nclose_probe):
        t = (k + 1) / 420.0
        d.ctrl[cj["gripper"]] = OPEN + (SHUT - OPEN) * t
        mujoco.mj_step(m, d)
    p_early = d.qpos[qadr:qadr + 3].copy()
    # 合完 + 提起
    for k in range(nclose_probe, 420):
        t = (k + 1) / 420.0
        d.ctrl[cj["gripper"]] = OPEN + (SHUT - OPEN) * t
        mujoco.mj_step(m, d)
    p_closed = d.qpos[qadr:qadr + 3].copy()
    for k in range(380):
        t = ease((k + 1) / 380)
        for j, nm in enumerate(ARM):
            d.ctrl[cj[nm]] = np.deg2rad(grasp[j] + (lift[j] - grasp[j]) * t)
        mujoco.mj_step(m, d)
    z_fin = d.qpos[qadr + 2]
    return (float(np.hypot(*(p_early[:2] - p_at_grasp[:2])) * 1000),
            float(np.hypot(*(p_closed[:2] - p_at_grasp[:2])) * 1000),
            float(z_fin))


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    PARK = {c: (0.55, 0.10 + 0.06 * i) for i, c in enumerate(COLORS)}

    base = (0.260, -0.140)
    offs = [o for o in itertools.product((-0.006, 0.0, 0.006), repeat=2)]
    print("基准位置 (%.3f, %.3f)，候选偏移 ±6mm，方块半宽 15mm"
          % (base[0], base[1]))
    print("  %-12s %-10s %-10s %-8s %s" % ("偏移(dx,dy)mm", "25步位移", "合爪位移", "提起z", "结果"))
    rows = []
    for dx, dy in offs:
        mujoco.mj_resetData(m, d)
        for c in COLORS:
            p = base if c == "green" else PARK[c]
            d.qpos[qj[c]:qj[c] + 3] = [p[0], p[1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        tg = np.array([base[0] + dx, base[1] + dy, CUBE_HALF])
        e25, ecl, z = run_cand(r, d, m, cj, qj["green"], tg)
        ok = z > CUBE_HALF + 0.02
        rows.append((dx, dy, e25, ecl, z, ok))
        print("  (%+5.0f,%+5.0f)  %5.1fmm    %5.1fmm    %6.1fmm  %s"
              % (dx * 1000, dy * 1000, e25, ecl, z * 1000, "✓" if ok else "✗"))

    a = np.array([[x[2], x[3], 1.0 if x[5] else 0.0] for x in rows])
    print("\n相关性：25步位移 vs 成败  %.2f   |  合爪位移 vs 成败  %.2f"
          % (np.corrcoef(a[:, 0], a[:, 2])[0, 1], np.corrcoef(a[:, 1], a[:, 2])[0, 1]))
    ok25 = a[a[:, 2] > 0.5, 0]
    ng25 = a[a[:, 2] < 0.5, 0]
    print("成功组 25步位移 中位 %.1fmm | 失败组 中位 %.1fmm"
          % (np.median(ok25) if len(ok25) else -1, np.median(ng25) if len(ng25) else -1))


if __name__ == "__main__":
    main()
