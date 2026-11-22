# -*- coding: utf-8 -*-
"""为分类搬取(sort)采集世界模型数据：22 维状态（比原版多 3 维方块线速度）。

为什么多 3 维
-------------
实测原版 19 维模型在 sort 场景里"预演判盒"只对 1/5，全被判成 table。
根因：状态里没有方块线速度，模型看不到自由落体与惯性，只能认为方块几乎不动。
分类任务的关键恰恰是"松手后落到哪"，所以必须显式给速度。

采集策略（不依赖抓取，抓取目前没打通）：
  · 每次跟踪一个颜色，随机摆到桌面/盒子上方，带随机初速度 → 覆盖下落、落盒、撞盒沿
  · 机械臂随机平滑游走 + 随机开合，覆盖臂运动对块的影响
  · 另外两个块放到不干扰的位置

输出 world_model/data/sort_rollouts.npz：
    S (N,22) = [arm q(5), arm dq(5), slide, slide_dq, cube pos(3), cube quat(4), cube vel(3)]
    A (N,6)  = 实际写进 ctrl 的 [arm 目标(5) 度, slide 目标(1) 米]
    S2(N,22)
    E (N,)   回合号

跑法：
    D:/mujoco-env/Scripts/python.exe world_model/collect_sort.py --episodes 150 --steps 60
"""
import argparse
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for d in (ROOT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

import auto_grasp_flat as A
from grasp_slide import SlideSim

SCENE = "so101/scene_sort_slide_flat.xml"
COLORS = ["red", "green", "blue"]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
Q_LO = np.array([-110, -100, -97, -95, -157])
Q_HI = np.array([110, 100, 97, 95, 163])
OUT = os.path.join(HERE, "data", "sort_rollouts.npz")


def dof_ids(sim):
    m = sim.model
    return [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS]


def read_state(sim, dofs, color):
    m, d = sim.model, sim.data
    q = np.rad2deg(d.qpos[sim.qid[:5]])
    dq = np.rad2deg(d.qvel[dofs[:5]])
    slide = float(d.qpos[sim.qid[5]])
    sdq = float(d.qvel[dofs[5]])
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % color)
    qa, da = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    cube = np.concatenate([d.qpos[qa:qa + 3], d.qpos[qa + 3:qa + 7], d.qvel[da:da + 3]])
    return np.concatenate([q, dq, [slide, sdq], cube]).astype(np.float32)


def set_block(sim, color, xyz, vel=(0.0, 0.0, 0.0)):
    m = sim.model
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % color)
    qa, da = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    sim.data.qpos[qa:qa + 3] = xyz
    sim.data.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    sim.data.qvel[da:da + 6] = 0.0
    sim.data.qvel[da:da + 3] = vel


def main(episodes=150, steps=60, seed=0):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rng = np.random.default_rng(seed)
    sim = SlideSim(SCENE)
    dofs = dof_ids(sim)

    S, Ac, S2, E = [], [], [], []
    for ep in range(episodes):
        color = COLORS[ep % 3]
        sim.reset(A.ARM0, float(rng.uniform(0.015, 0.035)))
        for c in COLORS:
            if c == color:
                xyz = [rng.uniform(0.12, 0.33), rng.uniform(-0.26, -0.09), rng.uniform(0.03, 0.09)]
                vel = [rng.normal(0, 0.18), rng.normal(0, 0.18), 0.0]
            else:
                xyz = [rng.uniform(0.10, 0.35), rng.uniform(0.02, 0.08), 0.017]
                vel = [0.0, 0.0, 0.0]
            set_block(sim, c, xyz, vel)
        mujoco.mj_forward(sim.model, sim.data)

        q = A.ARM0 + rng.normal(0, 6, 5)
        slide = float(sim.data.qpos[sim.qid[5]])
        for i in range(steps):
            s = read_state(sim, dofs, color)
            q = np.clip(q + rng.normal(0, 2.0, 5), Q_LO, Q_HI)
            if rng.random() < 0.08:
                slide = float(rng.uniform(0.014, 0.036))
            sim.cmd(q, slide)
            sim.step()
            s2 = read_state(sim, dofs, color)
            S.append(s)
            Ac.append(np.concatenate([sim.data.ctrl[sim.cid[:5]] * 180 / np.pi,
                                      [sim.data.ctrl[sim.cid[5]]]]).astype(np.float32))
            S2.append(s2)
            E.append(ep)

        if ep % 25 == 0:
            print("  回合 %3d  累计 %d 条" % (ep, len(S)), flush=True)

    S = np.asarray(S, np.float32)
    Ac = np.asarray(Ac, np.float32)
    S2 = np.asarray(S2, np.float32)
    E = np.asarray(E, np.int32)
    Y = S2 - S
    bad = ((np.abs(Y[:, 5:10]).max(1) > 2000) | (np.abs(Y[:, 10:12]).max(1) > 0.05)
           | ~np.isfinite(Y).all(1))
    print("丢弃异常 %d / %d" % (bad.sum(), len(S)), flush=True)
    S, Ac, S2, E = S[~bad], Ac[~bad], S2[~bad], E[~bad]
    np.savez_compressed(OUT, S=S, A=Ac, S2=S2, E=E)
    print("保存 %s" % OUT, flush=True)
    print("  样本 %d  状态维度 %d  动作维度 %d  文件 %.2f MB" %
          (len(S), S.shape[1], Ac.shape[1], os.path.getsize(OUT) / 1e6), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.episodes, a.steps, a.seed)
