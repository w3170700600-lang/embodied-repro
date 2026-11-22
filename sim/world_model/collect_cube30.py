# -*- coding: utf-8 -*-
"""为 cube30 分类场景采集世界模型数据（22 维状态，覆盖合爪接触动力学）。

采集模式（各 50%）：
  A. 随机游走：臂随机平滑运动 + 随机开合，方块随机位置/初速
  B. 合爪模拟：臂在抓取姿态附近，slide 从 0.060 合到随机 close 值，
     方块摆在可抓点附近（含偏移）——天然产生"抓住/抓不住"两种结局。

输出 world_model/data/cube30_rollouts.npz：
    S (N,22) A (N,6) S2 (N,22) E (N,)

跑法：
    D:/mujoco-env/Scripts/python.exe world_model/collect_cube30.py --episodes 300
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
from grasp_slide import SlideSim, TRAJ

SCENE = "so101/scene_sort_cube30.xml"
COLORS = ["red", "green", "blue"]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
Q_LO = np.array([-110, -100, -97, -95, -157])
Q_HI = np.array([110, 100, 97, 95, 163])
OUT = os.path.join(HERE, "data", "cube30_rollouts.npz")
# 密扫 81 点验证的可抓点
GRASPABLE = [(0.2225, -0.240), (0.2225, -0.232), (0.245, -0.210),
             (0.260, -0.202), (0.260, -0.180), (0.245, -0.200)]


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


def read_action(sim):
    """实际写进 ctrl 的 [arm目标(5) 度, slide目标(1) 米]。"""
    return np.concatenate([
        sim.data.ctrl[sim.cid[:5]] * 180 / np.pi,
        [sim.data.ctrl[sim.cid[5]]]]).astype(np.float32)


def set_block(sim, color, xyz, vel=(0.0, 0.0, 0.0)):
    m = sim.model
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % color)
    qa, da = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    sim.data.qpos[qa:qa + 3] = xyz
    sim.data.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    sim.data.qvel[da:da + 6] = 0.0
    sim.data.qvel[da:da + 3] = vel


def main(episodes=300, steps=70, seed=0):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rng = np.random.default_rng(seed)
    sim = SlideSim(SCENE, cube_joint="block_red_free")
    dofs = dof_ids(sim)
    traj = np.load(TRAJ).astype(float)

    S, Ac, S2, E = [], [], [], []
    for ep in range(episodes):
        color = COLORS[ep % 3]
        mode = "grasp" if rng.random() < 0.5 else "walk"
        sim.reset(traj[0][:5], float(rng.uniform(0.015, 0.060)))
        for c in COLORS:
            if c == color:
                if mode == "grasp":
                    gx, gy = GRASPABLE[rng.integers(len(GRASPABLE))]
                    xyz = [gx + rng.normal(0, 0.008), gy + rng.normal(0, 0.008), 0.015]
                else:
                    xyz = [rng.uniform(0.12, 0.33), rng.uniform(-0.26, -0.09), 0.015]
                vel = [rng.normal(0, 0.15), rng.normal(0, 0.15), 0.0]
            else:
                xyz = [rng.uniform(0.10, 0.35), rng.uniform(0.02, 0.08), 0.015]
                vel = [0.0, 0.0, 0.0]
            set_block(sim, c, xyz, vel)
        mujoco.mj_forward(sim.model, sim.data)

        if mode == "walk":
            q = A.ARM0 + rng.normal(0, 6, 5)
            slide = float(sim.data.qpos[sim.qid[5]])
            for _ in range(steps):
                s = read_state(sim, dofs, color)
                q = np.clip(q + rng.normal(0, 2.0, 5), Q_LO, Q_HI)
                if rng.random() < 0.08:
                    slide = float(rng.uniform(0.014, 0.036))
                sim.cmd(q, slide)
                sim.step()
                S.append(s); Ac.append(read_action(sim))
                S2.append(read_state(sim, dofs, color)); E.append(ep)
        else:
            gx, gy = GRASPABLE[rng.integers(len(GRASPABLE))]
            jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % color)
            qa = sim.model.jnt_qposadr[jid]
            sim.data.qpos[qa:qa + 3] = [gx + rng.normal(0, 0.006),
                                        gy + rng.normal(0, 0.006), 0.015]
            mujoco.mj_forward(sim.model, sim.data)
            grab = traj[232, :5] + rng.normal(0, 1.5, 5)
            close = float(rng.uniform(0.010, 0.024))
            slide = 0.060
            n_close = int(steps * 0.4)                # 前 40% 合爪
            n_lift = steps - n_close                  # 后 60% 合爪+抬升
            for k in range(steps):
                s = read_state(sim, dofs, color)
                if k < n_close:                        # 合爪
                    slide += float(np.clip(close - slide, -0.008, 0.008))
                else:                                  # 合爪保持 + 抬升（关键：方块被提起的动力学）
                    slide = close
                    grab = grab.copy()
                    grab[1] -= 0.25                    # shoulder_lift 每 -0.25° 抬臂
                sim.cmd(grab, slide)
                sim.step()
                S.append(s); Ac.append(read_action(sim))
                S2.append(read_state(sim, dofs, color)); E.append(ep)

        if ep % 30 == 0:
            print("  回合 %3d (%s)  累计 %d 条" % (ep, mode, len(S)), flush=True)

    S = np.asarray(S, np.float32); Ac = np.asarray(Ac, np.float32)
    S2 = np.asarray(S2, np.float32); E = np.asarray(E, np.int32)
    Y = S2 - S
    bad = ((np.abs(Y[:, 5:10]).max(1) > 2000) | (np.abs(Y[:, 10:12]).max(1) > 0.05)
           | ~np.isfinite(Y).all(1))
    print("丢弃异常 %d / %d" % (bad.sum(), len(S)), flush=True)
    S, Ac, S2, E = S[~bad], Ac[~bad], S2[~bad], E[~bad]
    np.savez_compressed(OUT, S=S, A=Ac, S2=S2, E=E)
    print("保存 %s" % OUT, flush=True)
    print("  样本 %d  状态 %d 维  文件 %.2f MB" %
          (len(S), S.shape[1], os.path.getsize(OUT) / 1e6), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--steps", type=int, default=70)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.episodes, a.steps, a.seed)
