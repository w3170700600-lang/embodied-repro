# -*- coding: utf-8 -*-
"""随机探索采集（给世界模型用）。

示教数据的动作分布很窄（只走那几条正确路径），世界模型在"错误动作"上没见过样本，
用来做候选评估就会瞎判。这个脚本专门采**随机动作**下的转移：

  - 手臂在关节空间随机跳目标（含会撞桌子/抓空的动作）
  - 夹爪随机开合
  - 只跟踪一个方块（其余两块停到远处），状态 18 维：
      [q(5) deg, dq(5) deg/s, gripper(deg), gripper_dq(deg/s), cube xyz(m), cube v(m/s)]
    动作 6 维：[arm5 目标(deg), gripper 目标(deg)]

跑法：D:/mujoco-env/Scripts/python.exe collect_explore.py --n 200 --steps 600
"""
import argparse
import os

import mujoco
import numpy as np

from demo_multi import COLORS, CUBE_HALF
from demo_smooth import Robot

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
DT = 1.0 / 500.0
REC_EVERY = 2          # 4ms 一条转移

# 几个"有用"的姿态种子：停靠位、方块上方、盒子上方、低姿态
SEEDS = np.array([
    [0, 0, 0, 0, 0],
    [40.9, 50.9, -44.4, 82.7, -11.7],
    [30.1, 45.6, -41.6, 91.7, -11.5],
    [55, 30, -55, 70, -5],
    [20, 20, -60, 60, 0],
    [60, 40, -30, 80, -15],
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--out", default="out/wm_explore")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    dj = {c: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    jr = {n: m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM + ["gripper"]}

    S, A, E = [], [], []
    for ep in range(a.n):
        mujoco.mj_resetData(m, d)
        cube = COLORS[ep % 3]
        # 目标方块随机摆在可达区，其余两块停远
        cx = rng.uniform(0.20, 0.33)
        cy = rng.uniform(-0.17, -0.09)
        for c in COLORS:
            if c == cube:
                pos = [cx, cy, CUBE_HALF]
            else:
                pos = [0.55, 0.10 + 0.06 * COLORS.index(c), CUBE_HALF]
            d.qpos[qj[c]:qj[c] + 3] = pos
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
            d.qvel[dj[c]:dj[c] + 6] = 0
        # 初始手臂姿态在某个种子附近
        seed_pose = SEEDS[rng.integers(len(SEEDS))] + rng.normal(0, 8, 5)
        r.set_arm(seed_pose)
        d.qpos[r.qa["gripper"]] = rng.uniform(-0.1, 1.6)
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)

        tgt = seed_pose.copy()
        tgt_g = float(d.qpos[r.qa["gripper"]])
        hold = int(rng.integers(8, 25))
        for step in range(a.steps):
            if step % hold == 0:          # 随机跳一个新的动作目标
                mode = rng.integers(3)
                if mode == 0:             # 围着一个种子随机
                    tgt = SEEDS[rng.integers(len(SEEDS))] + rng.normal(0, 20, 5)
                elif mode == 1:           # 在当前姿态附近扰动
                    tgt = np.rad2deg([d.qpos[r.qa[n]] for n in ARM]) + rng.normal(0, 12, 5)
                else:                     # 全范围随机
                    tgt = np.array([rng.uniform(-0.7, 0.7) * np.rad2deg(jr[n][1]) for n in ARM])
                tgt = np.clip(tgt, np.rad2deg([jr[n][0] for n in ARM]) + 2,
                              np.rad2deg([jr[n][1] for n in ARM]) - 2)
                tgt_g = float(rng.uniform(-0.15, 1.70))
                hold = int(rng.integers(8, 25))

            for j, n in enumerate(ARM):
                d.ctrl[cj[n]] = np.deg2rad(tgt[j])
            d.ctrl[cj["gripper"]] = tgt_g
            mujoco.mj_step(m, d)

            if step % REC_EVERY == 0:
                q = np.rad2deg([d.qpos[r.qa[n]] for n in ARM])
                dq = np.rad2deg([d.qvel[r.qa[n]] for n in ARM])
                g = np.rad2deg(d.qpos[r.qa["gripper"]])
                gd = np.rad2deg(d.qvel[r.qa["gripper"]])
                S.append(np.concatenate([q, dq, [g, gd],
                                         d.qpos[qj[cube]:qj[cube] + 3],
                                         d.qvel[dj[cube]:dj[cube] + 3]]))
                A.append(np.concatenate([tgt, [tgt_g]]))
                E.append(ep)
        if (ep + 1) % 20 == 0:
            print("  已采 %d/%d 集，%d 条转移" % (ep + 1, a.n, len(S)), flush=True)

    S = np.array(S, np.float32)
    A = np.array(A, np.float32)
    E = np.array(E, np.int32)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "explore.npz"),
                        states=S, actions=A, episode=E, dt=DT * REC_EVERY)
    print("\n完成：%d 条转移，%d 集" % (len(S), a.n))
    print("states", S.shape, " actions", A.shape, " dt=%.3fs" % (DT * REC_EVERY))
    print("state 各维范围:")
    names = ["q1..q5", "dq1..dq5", "grip", "grip_dq", "cube_xyz", "cube_v"]
    off = 0
    for nm, k in (("arm q", 5), ("arm dq", 5), ("grip", 1), ("grip_dq", 1), ("cube xyz", 3), ("cube v", 3)):
        seg = S[:, off:off + k]
        print("  %-9s %s ~ %s" % (nm, np.round(seg.min(0), 1), np.round(seg.max(0), 1)))
        off += k
    # 统计"有接触"的样本比例，确认覆盖到了碰撞/抓取
    print("\n（可在训练时用 cube 位移量筛出交互片段）")


if __name__ == "__main__":
    main()
