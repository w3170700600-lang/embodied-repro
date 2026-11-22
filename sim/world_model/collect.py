# -*- coding: utf-8 -*-
"""采集世界模型的训练数据：状态 → 动作 → 下一状态。

为什么单独一个脚本
------------------
世界模型要学的是"给当前状态和动作，下一步会变成什么样"。MuJoCo 是唯一的真值来源，
所以先用它批量跑出一堆转移 (s, a, s')，再离线训练。

采集策略是混合的（纯随机动作几乎碰不到方块，模型学不到接触）：
  · 60%  "脚本抓取"：照示教轨迹走，带随机噪声 + 随机方块起始偏移 → 覆盖接近/合爪/抬起
  · 40%  "随机平滑"：关节空间随机游走 + 随机开合爪 → 覆盖自由空间、碰撞、桌面

输出 world_model/data/rollouts.npz：
    S  (N,19)  状态      = [arm q(5), arm dq(5), slide, slide_dq, cube pos(3), cube quat(4)]
    A  (N,6)   动作（实际写进 ctrl 的目标）= [arm q(5), slide]
    S2 (N,19)  下一状态
    E  (N,)    回合编号（切分训练/验证时按回合切，避免同一段轨迹泄漏）
"""
import os
import sys

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import auto_grasp_flat as A          # noqa: E402
from grasp_slide import SlideSim     # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rollouts.npz")
TRAJ = np.load(A.TRAJ).astype(float)


def dof_ids(sim):
    m = sim.model
    return [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                      "wrist_roll", "gripper")]


def read_state(sim, dofs):
    m, d = sim.model, sim.data
    q = np.rad2deg(d.qpos[sim.qid[:5]])
    dq = np.rad2deg(d.qvel[dofs[:5]])
    slide = float(d.qpos[sim.qid[5]])
    sdq = float(d.qvel[dofs[5]])
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    a = m.jnt_qposadr[j]
    cube = np.concatenate([d.qpos[a:a + 3], d.qpos[a + 3:a + 7]])
    return np.concatenate([q, dq, [slide, sdq], cube]).astype(np.float32)


def scripted_actions(rng, n):
    """照示教轨迹走，但加噪声和随机起始/终点偏移。返回 (n,6) 的目标动作。"""
    start = rng.integers(0, 40)
    idx = np.arange(start, min(start + n, len(TRAJ)))
    idx = np.clip(idx, 0, len(TRAJ) - 1)
    arm = TRAJ[idx, :5].copy()
    arm += rng.normal(0, 1.2, size=arm.shape)
    # 夹爪按脚本开合：前段张开，中段合上，后段保持
    open_mm = A.OPEN_MM
    close_mm = rng.uniform(16, 22)
    k = np.arange(n)
    slide = np.full(n, open_mm)
    mid = int(n * 0.55)
    slide[mid:mid + 25] = np.linspace(open_mm, close_mm, min(25, n - mid))[:len(slide[mid:mid + 25])]
    slide[mid + 25:] = close_mm
    return np.column_stack([arm, slide / 1000.0]).astype(np.float32)


def random_actions(rng, n):
    """关节空间随机游走 + 随机开合。"""
    q = A.ARM0 + rng.normal(0, 8, size=(n, 5))
    q = np.cumsum(rng.normal(0, 2.0, size=(n, 5)), axis=0) + q
    q = np.clip(q, np.array([-110, -100, -97, -95, -157]), np.array([110, 100, 97, 95, 163]))
    slide = np.full(n, A.OPEN_MM / 1000.0)
    for _ in range(rng.integers(1, 4)):
        i = rng.integers(0, n)
        j = min(n, i + rng.integers(10, 40))
        slide[i:j] = rng.uniform(15, 40) / 1000.0
    return np.column_stack([q, slide]).astype(np.float32)


def main(episodes=240, steps=110, seed=0, only_random=False):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rng = np.random.default_rng(seed)
    sim = SlideSim(A.SCENE)
    dofs = dof_ids(sim)
    tgt = A.grasp_target()

    S, Ac, S2, E = [], [], [], []
    skipped = 0
    for ep in range(episodes):
        scripted = (not only_random) and (ep % 10 < 6)
        # 初始位：**必须是"能站住"的姿态**。
        # 早先给 ±6° 关节、±3cm 方块位置，很多回合一开始爪片就嵌进方块里，
        # 接触求解器直接爆掉（实测臂速出现 ±380°/s 的尖峰），监督数据被污染。
        for _try in range(6):
            q0 = A.ARM0 + rng.normal(0, 1.5, 5)
            cube = np.array([tgt[0] + rng.uniform(-0.012, 0.012),
                             tgt[1] + rng.uniform(-0.012, 0.012), 0.0148])
            yaw = float(np.rad2deg(np.arctan2(A.N[1], A.N[0]))) + rng.normal(0, 8)
            quat = [np.cos(np.radians(yaw) / 2), 0, 0, np.sin(np.radians(yaw) / 2)]
            sim.reset(q0, A.OPEN_MM / 1000.0, cube.tolist(), cube_quat=quat)
            for _ in range(25):
                sim.cmd(q0, A.OPEN_MM / 1000.0)
                sim.step()
            vmax = np.abs(np.rad2deg(sim.data.qvel[dofs[:5]])).max()
            if vmax < 40:            # 站住了才算合格
                break
        else:
            skipped += 1
            continue

        acts = (random_actions(rng, steps) if not scripted
                else scripted_actions(rng, steps))
        for i in range(steps):
            a = acts[i]
            s = read_state(sim, dofs)
            sim.cmd(a[:5], float(a[5]))
            sim.step()
            s2 = read_state(sim, dofs)
            S.append(s)
            Ac.append(np.concatenate([sim.data.ctrl[sim.cid[:5]].copy() * 180 / np.pi,
                                      [sim.data.ctrl[sim.cid[5]]]]).astype(np.float32))
            S2.append(s2)
            E.append(ep)
        if ep % 20 == 0:
            print(f"  回合 {ep:3d}  累计样本 {len(S)}")

    S = np.asarray(S, np.float32)
    Ac = np.asarray(Ac, np.float32)
    S2 = np.asarray(S2, np.float32)
    E = np.asarray(E, np.int32)
    # 丢掉个别数值爆掉的样本（接触求解的尖峰），否则归一化会被这些点带偏
    Y = S2 - S
    # 只丢真正爆掉的（接触求解发散），正常的高加速步要留着 —— 那些正是"抓取瞬间"的样本，
    # 阈值太紧会把 28% 的数据连同抓取段一起删掉。
    bad = ((np.abs(Y[:, 5:10]).max(1) > 2000) | (np.abs(Y[:, 10:12]).max(1) > 0.05)
           | ~np.isfinite(Y).all(1))
    print(f"\n丢弃异常样本 {bad.sum()} / {len(S)}（{bad.mean()*100:.1f}%），跳过回合 {skipped}")
    S, Ac, S2, E = S[~bad], Ac[~bad], S2[~bad], E[~bad]
    np.savez_compressed(OUT, S=S, A=Ac, S2=S2, E=E)
    print(f"\n保存 {OUT}")
    print(f"  样本 {len(S)}  回合 {episodes}  状态维度 {S.shape[1]}  动作维度 {Ac.shape[1]}")
    print(f"  文件 {os.path.getsize(OUT)/1e6:.1f} MB")
    # 快速统计：有多少样本里夹爪真的合上了
    closed = (S[:, 6] > 0).mean() if False else ((Ac[:, 5] < 0.026) & (Ac[:, 5] > 0.010)).mean()
    print(f"  夹爪处于合拢区间的样本占比 {closed*100:.1f}%")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--steps", type=int, default=110)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-only", action="store_true")
    a = ap.parse_args()
    main(a.episodes, a.steps, a.seed, a.random_only)
