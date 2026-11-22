# -*- coding: utf-8 -*-
"""按 TD-MPC2 的用法重做：短 horizon + 频繁重规划（离线版，一次仿真扫完）。

## 为什么这样设计

上一版 `diag_push_grasp.py` 是「撞击瞬间看一眼 → 开环推 0.6s 到方块停下 → 去抓」。
TD-MPC2 的实测配置是 horizon=3、iterations=6：**只信很短的前瞻，然后立刻用新观测重规划**。
它不是靠"预测得远"做事，是靠"预测得近但一直修正"。

所以这里的核心变量不是"观测多频繁"，而是 **D = 从最后一次观测到真正抓取之间的延迟**
（相机曝光 + 推理 + 通信，真机 50~200ms）。这个延迟内方块还在滑，必须靠模型推过去。

- 开环（老做法）：从撞击瞬间（t=0）预测到 t=T_grab，horizon = T_grab（长达 0.6s）
- 闭环（MPC 式）：每 D 秒用新观测 reset 一次，最后一次观测在 T_grab−D，horizon = D

**误差不累积的原因**：每次预测都从真实观测出发，不叠加上一轮的预测误差。

一次仿真记录完整状态序列，然后离线按不同的 (T_grab, D) 组合算预测误差，几秒出全部结果。

用法：
  D:/mujoco-env/Scripts/python.exe diag_push_mpc.py
"""
import argparse

import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot
from world_model.wm18 import WorldModel18

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = "so101/scene_stack.xml"
DT = 1.0 / 500
WM_DT = 0.004                     # 1 个 WM 步 = 2 个仿真步
RETREAT = 200                     # 退开动作（0.4s）
HORIZON = 1.0                     # 记录 1.0s 完整轨迹


def state18(r, d, qadr, dj):
    q = np.rad2deg([d.qpos[r.qa[n]] for n in ARM])
    dq = np.rad2deg([d.qvel[r.qa[n]] for n in ARM])
    return np.concatenate([q, dq,
                           [np.rad2deg(d.qpos[r.qa["gripper"]]),
                            np.rad2deg(d.qvel[r.qa["gripper"]])],
                           d.qpos[qadr:qadr + 3],
                           d.qvel[dj:dj + 3]]).astype(np.float32)


def rollout(r, cj, qadr, dj, x0, y0, speed_n=55, friction=None):
    """撞击后继续仿真 1.0s，返回逐 WM 步的状态/动作序列。

    friction 用来改方块-桌面摩擦：默认 1.2 时方块 0.3s 就滑停（位移只 12mm），
    降下来才会滑得久远 —— 那才是「必须提前规划」的场景。
    """
    m, d = r.m, r.d
    gid_save = None
    if friction is not None:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_red_geom")
        gid_save = (gid, m.geom_friction[gid].copy())
        m.geom_friction[gid] = [friction, 0.05, 0.001]
    mujoco.mj_resetData(m, d)
    d.qpos[qadr:qadr + 3] = [x0, y0, CUBE_HALF]
    d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
    r.set_arm(np.zeros(5))
    d.qpos[r.qa["gripper"]] = SD.SHUT
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    def solve(xy, z):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SD.SHUT
        mujoco.mj_forward(m, d)
        return r.ik_site(np.array([xy[0], xy[1], z]), theta=SD.SHUT)

    back = solve((x0, y0 - 0.060), CUBE_HALF + 0.055)
    low = solve((x0, y0 - 0.060), CUBE_HALF)
    hit = solve((x0, y0 - 0.012), CUBE_HALF)
    away = solve((x0, y0 - 0.060), CUBE_HALF + 0.110)

    S, A = [], []
    phase1 = [("pre", back, 300), ("lo", low, 240), ("hit", hit, speed_n)]
    for tag, p1, n in phase1:
        p0 = r.arm_deg() if tag == "pre" else None
        if p0 is None:
            p0 = r.arm_deg()
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = SD.SHUT
            mujoco.mj_step(m, d)

    # 撞击结束 → 记录 1.0s
    p0 = r.arm_deg()
    total = int(round(HORIZON / DT))
    for k in range(total):
        if k < RETREAT:
            t = SD.ease((k + 1) / RETREAT)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (away[j] - p0[j]) * t)
        d.ctrl[cj["gripper"]] = SD.SHUT
        mujoco.mj_step(m, d)
        if k % 2 == 1:            # 每 2 个仿真步 = 1 个 WM 步
            S.append(state18(r, d, qadr, dj))
            A.append(np.concatenate([[np.rad2deg(d.ctrl[cj[nm]]) for nm in ARM],
                                     [np.rad2deg(d.ctrl[cj["gripper"]])]]).astype(np.float32))
    if gid_save is not None:
        m.geom_friction[gid_save[0]] = gid_save[1]
    return np.array(S, np.float64), np.array(A, np.float32)


def predict(s, n, method, wm, acts):
    """从 s 出发推 n 个 WM 步。acts 是实际下发的动作序列（已知，不算作弊）。"""
    if method == "零阶保持":
        return s[12:15].copy()
    if method == "线性外推":
        return s[12:15] + s[15:18] * (n * WM_DT)
    st = np.array(s, np.float64)
    for k in range(n):
        st = wm.step(st, acts[min(k, len(acts) - 1)])
    return st[12:15].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="world_model/model_hinge3.npz")
    ap.add_argument("--friction", type=float, default=None, help="方块摩擦（默认 1.2）")
    a = ap.parse_args()

    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")]
    dj = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")]
    wm = WorldModel18(a.model)

    cases = [(0.250, -0.140), (0.235, -0.125), (0.265, -0.115),
             (0.245, -0.150), (0.275, -0.140)]
    methods = ("零阶保持", "线性外推", "世界模型")

    print("先看方块滑行速度随时间衰减（决定哪个 T_grab 才有难度）：")
    data = []
    for x0, y0 in cases:
        S, A = rollout(r, cj, qadr, dj, x0, y0, friction=a.friction)
        data.append((x0, y0, S, A))
        line = "  (%.3f,%.3f) " % (x0, y0)
        for T in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
            i = min(int(round(T / WM_DT)), len(S) - 1)
            v = float(np.linalg.norm(S[i][15:18]))
            line += " t=%.1fs:%5.1fmm/s" % (T, v * 1000)
        print(line)
        print("       总位移 %.1fmm" % (np.linalg.norm(S[-1][12:14] - S[0][12:14]) * 1000), flush=True)

    print("\n==== 误差（mm）：T_grab = 抓取时刻；D = 最后一次观测到抓取的延迟 ====")
    print("开环 = 从撞击瞬间预测到 T_grab（老做法）；闭环 = 从 T_grab−D 的观测预测 D 秒 ====\n")
    for T in (0.3, 0.4, 0.5, 0.6, 0.8):
        i = int(round(T / WM_DT))
        print("T_grab = %.1fs" % T)
        hdr = "    %-10s" % "方法"
        for D in ("开环", 0.05, 0.10, 0.20):
            hdr += "%-14s" % (("D=%dms" % (D * 1000)) if D != "开环" else "开环")
        print(hdr)
        for n in methods:
            line = "    %-10s" % n
            cells = []
            if True:
                errs = [float(np.linalg.norm(predict(S[0], i, n, wm, A[:i])[:2] - S[i][12:14]) * 1000)
                        for _, _, S, A in data]
                cells.append("%5.1f/%-6.1f" % (np.median(errs), max(errs)))
            for D in (0.05, 0.10, 0.20):
                j = i - int(round(D / WM_DT))
                if j < 0:
                    cells.append("—")
                    continue
                errs = [float(np.linalg.norm(predict(S[j], i - j, n, wm, A[j:i])[:2] - S[i][12:14]) * 1000)
                        for _, _, S, A in data]
                cells.append("%5.1f/%-6.1f" % (np.median(errs), max(errs)))
            print(line + "".join("%-14s" % c for c in cells))
        print("    （中位/最大，5 个撞击位置）\n")


if __name__ == "__main__":
    main()
