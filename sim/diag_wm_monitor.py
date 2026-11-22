# -*- coding: utf-8 -*-
"""预测-比对式监控：世界模型能不能提前发现"这一抓要坏事"。

思路（与 rerank 的区别）：
  rerank 想"预测 730 步后的成败"——误差累积不允许，已实测否定。
  监控只要求"预测未来 25 步（100ms）"，这个尺度上 WM 误差 0.7mm，足够用。
  做法：沿真实轨迹滚动预测 25 步，比较预测状态与实际状态；
  偏差突然变大 = 发生了模型没见过的事（方块被抓走/被推飞/卡住），触发降级。

本脚本离线对比：正常抓取 vs 注定失败的抓取，看两条误差曲线何时分离。
"""
import mujoco
import numpy as np

from demo_multi import COLORS, CUBE_HALF
from demo_smooth import HOME, Robot, ease
from world_model.wm18 import WorldModel18

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
OPEN, SHUT = 0.55, -0.10
STRIDE = 2          # 每 2 个仿真步 = 1 个 WM 步（4ms）
HORIZON = 25        # 预测 25 个 WM 步 = 100ms


def state18(r, d, qadr, dj):
    q = np.rad2deg([d.qpos[r.qa[n]] for n in ARM])
    dq = np.rad2deg([d.qvel[r.qa[n]] for n in ARM])
    return np.concatenate([q, dq,
                           [np.rad2deg(d.qpos[r.qa["gripper"]]),
                            np.rad2deg(d.qvel[r.qa["gripper"]])],
                           d.qpos[qadr:qadr + 3],
                           d.qvel[dj:dj + 3]]).astype(np.float32)


def record_trial(r, d, m, cj, qadr, dj, tg):
    """跑一次完整抓取，每 STRIDE 步记录 (状态, 动作)。"""
    def solve(dz, theta=None):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SHUT if theta is None else theta
        mujoco.mj_forward(m, d)
        return r.ik_site(tg + np.array([0, 0, dz]), theta=theta)

    above = solve(0.085, OPEN)
    grasp = solve(-0.004, OPEN)
    lift = solve(0.110)
    cur = r.arm_deg()
    segs = [(cur, above, 300, OPEN, OPEN), (above, grasp, 360, OPEN, OPEN),
            (grasp, grasp, 420, OPEN, SHUT), (grasp, lift, 380, SHUT, SHUT)]
    S, A, tag = [], [], []
    for si, (p0, p1, n, g0, g1) in enumerate(segs):
        for k in range(n):
            t = ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
            if k % STRIDE == 0:
                S.append(state18(r, d, qadr, dj))
                A.append(np.concatenate([[np.rad2deg(d.ctrl[cj[nm]]) for nm in ARM],
                                         [np.rad2deg(d.ctrl[cj["gripper"]])]]))
                tag.append(si)
    return np.array(S), np.array(A), np.array(tag), float(d.qpos[qadr + 2])


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    dj = {c: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    PARK = {c: (0.55, 0.10 + 0.06 * i) for i, c in enumerate(COLORS)}
    wm = WorldModel18("world_model/model_hinge2.npz")

    base = (0.260, -0.140)
    trials = [("正常 (0,0)", 0.0, 0.0), ("偏移 y+6mm", 0.0, 0.006),
              ("偏移 (-6,-6)", -0.006, -0.006), ("偏移 y+10mm", 0.0, 0.010)]

    print("世界模型滚动监控：预测 %d 步（%.0fms）后的方块位置，与实际比"
          % (HORIZON, HORIZON * 4))
    print("  %-14s %-6s %s" % ("情形", "结果", "各阶段段末 预测误差 (mm)"))
    for name, dx, dy in trials:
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
        S, A, tag, z = record_trial(r, d, m, cj, qj["green"], dj["green"], tg)

        errs, segs_seen = [], []
        for i in range(0, len(S) - HORIZON - 1):
            pred = wm.rollout(S[i], A[i:i + HORIZON])[-1]
            err = float(np.linalg.norm(pred[12:15] - S[i + HORIZON][12:15]) * 1000)
            errs.append(err)
            segs_seen.append(tag[i])
        errs = np.array(errs)
        segs_seen = np.array(segs_seen)
        # 按"预测起点所在的段"分桶
        per = []
        for si in range(4):
            m_ = segs_seen == si
            per.append(np.median(errs[m_]) if m_.any() else -1)
        print("  %-14s %-6s 下探 %4.1f | 合爪 %4.1f | 提起 %4.1f | 后段 %4.1f"
              % (name, "✓" if z > CUBE_HALF + 0.02 else "✗",
                 per[0], per[1], per[2], per[3] if per[3] > 0 else float("nan")))
        print("  %-14s        全程 p90 %.1f  max %.1f" % ("", np.percentile(errs, 90), errs.max()))


if __name__ == "__main__":
    main()
