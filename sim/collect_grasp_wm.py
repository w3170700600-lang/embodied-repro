# -*- coding: utf-8 -*-
"""采集**抓取轨迹**的 18 维数据，给世界模型补上它缺失的分布。

为什么必须单独采：现有 explore.npz 是随机探索——动作每几帧大跳一次，
覆盖的是"大范围运动"。而真实抓取是 IK 平滑插值、小步逼近、精细接触，
两者动力学完全不同。实测用探索数据训的 WM 在抓取轨迹上预测误差 15mm，
比在探索数据上的 0.7mm 差 20 倍，根本没法用。

关键设计：**故意注入候选偏移**（±10mm），让数据里同时包含成功抓取和抓失败的轨迹。
否则模型只见过"一切顺利"，异常检测就无从谈起。

跑法：D:/mujoco-env/Scripts/python.exe collect_grasp_wm.py --n 60
产出：out/wm_grasp/grasp.npz（states, actions, episode, offset, success）
"""
import argparse
import os
import random

import mujoco
import numpy as np

from demo_multi import COLORS, CUBE_HALF, sample_layout
from demo_smooth import HOME, Robot, ease

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
OPEN, SHUT = 0.55, -0.10
STRIDE = 2          # 每 2 个仿真步记录一次 = 4ms，与 explore.npz 一致
PARK = {c: (0.55, 0.10 + 0.06 * i) for i, c in enumerate(COLORS)}


def state18(r, d, qadr, dj):
    q = np.rad2deg([d.qpos[r.qa[n]] for n in ARM])
    dq = np.rad2deg([d.qvel[r.qa[n]] for n in ARM])
    return np.concatenate([q, dq,
                           [np.rad2deg(d.qpos[r.qa["gripper"]]),
                            np.rad2deg(d.qvel[r.qa["gripper"]])],
                           d.qpos[qadr:qadr + 3],
                           d.qvel[dj:dj + 3]]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="out/wm_grasp")
    ap.add_argument("--offset", type=float, default=0.010, help="候选偏移上限（米）")
    a = ap.parse_args()

    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    dj = {c: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}

    import demo_multi as DM
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]

    S, A, E, OFF, OK = [], [], [], [], []
    for ep in range(a.n):
        rng = random.Random(9000 + ep)
        tgt = COLORS[ep % 3]
        lay = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))
        # 一半精确、一半带偏移（偏移量从 0 到上限均匀）
        if rng.random() < 0.45:
            dx = dy = 0.0
        else:
            dx = rng.uniform(-a.offset, a.offset)
            dy = rng.uniform(-a.offset, a.offset)

        mujoco.mj_resetData(m, d)
        for c in COLORS:
            d.qpos[qj[c]:qj[c] + 3] = [lay[c][0], lay[c][1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)

        tg = np.array([lay[tgt][0] + dx, lay[tgt][1] + dy, CUBE_HALF])

        def solve(dz, theta=None):
            r.set_arm(HOME)
            d.qpos[r.qa["gripper"]] = SHUT if theta is None else theta
            mujoco.mj_forward(m, d)
            return r.ik_site(tg + np.array([0, 0, dz]), theta=theta)

        try:
            above = solve(0.085, OPEN)
            grasp = solve(-0.004, OPEN)
            lift = solve(0.110)
        except Exception:
            continue
        cur = r.arm_deg()
        segs = [(cur, above, 300, OPEN, OPEN), (above, grasp, 360, OPEN, OPEN),
                (grasp, grasp, 420, OPEN, SHUT), (grasp, lift, 380, SHUT, SHUT)]
        for p0, p1, n, g0, g1 in segs:
            for k in range(n):
                t = ease((k + 1) / n)
                for j, nm in enumerate(ARM):
                    d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
                d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
                mujoco.mj_step(m, d)
                if k % STRIDE == 0:
                    S.append(state18(r, d, qj[tgt], dj[tgt]))
                    A.append(np.concatenate([[np.rad2deg(d.ctrl[cj[nm]]) for nm in ARM],
                                             [np.rad2deg(d.ctrl[cj["gripper"]])]]))
                    E.append(ep)
                    OFF.append(float(np.hypot(dx, dy) * 1000))
                    OK.append(float(d.qpos[qj[tgt] + 2] > CUBE_HALF + 0.02))
        if (ep + 1) % 10 == 0:
            print("  已采 %d/%d 集，%d 条" % (ep + 1, a.n, len(S)), flush=True)

    S = np.array(S, np.float32)
    A = np.array(A, np.float32)
    E = np.array(E, np.int32)
    OFF = np.array(OFF, np.float32)
    OK = np.array(OK, np.float32)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "grasp.npz"),
                        states=S, actions=A, episode=E, offset_mm=OFF, success=OK, dt=0.004)
    print("\n完成 %d 条转移 / %d 集" % (len(S), len(np.unique(E))))
    # 快速统计成功率
    succ = []
    for ep in np.unique(E):
        succ.append(OK[E == ep].max())
    print("抓取成功率 %.0f%%（含偏移样本）" % (100 * np.mean(succ)))


if __name__ == "__main__":
    main()
