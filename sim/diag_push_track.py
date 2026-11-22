# -*- coding: utf-8 -*-
"""任务级验证：把方块推出去，再追上去抓。

为什么这个任务非 WM 不可：
  推完之后方块在桌面上滑行（摩擦减速）。机械臂要先抬起来（否则挡住视线和路径），
  再重新接近抓取——这段要 300 步 = 0.6 秒。而方块在这 0.6 秒里已经滑了 20~40mm，
  超过 15mm 的抓取容差。
  三种做法：
    · 零阶保持：拿"推完那一瞬间"的位置去抓 → 方块早跑了
    · 线性外推：用初速度外推 → 但方块在减速，会外推过头
    · 世界模型：递推 300 步，能学到摩擦减速
"""
import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot
from world_model.wm18 import WorldModel18

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = "so101/scene_stack.xml"


def state18(r, d, qadr, dj):
    q = np.rad2deg([d.qpos[r.qa[n]] for n in ARM])
    dq = np.rad2deg([d.qvel[r.qa[n]] for n in ARM])
    return np.concatenate([q, dq,
                           [np.rad2deg(d.qpos[r.qa["gripper"]]),
                            np.rad2deg(d.qvel[r.qa["gripper"]])],
                           d.qpos[qadr:qadr + 3],
                           d.qvel[dj:dj + 3]]).astype(np.float32)


def push_then_predict(r, cj, qadr, dj, wm, push_speed=0.12, settle=300):
    """推方块 → 抬手 → 开环预测 → 对比三估计器。返回各方法误差(mm)。"""
    m, d = r.m, r.d

    def solve(xy, z, theta=SD.OPEN):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = theta
        mujoco.mj_forward(m, d)
        return r.ik_site(np.array([xy[0], xy[1], z]), theta=theta)

    start = np.array([0.250, -0.140])
    # 夹爪从 -y 侧靠近方块（-y 方向是朝相机一侧，空间更大）
    back = solve((start[0], start[1] - 0.055), CUBE_HALF + 0.06)
    low = solve((start[0], start[1] - 0.055), CUBE_HALF)
    contact = solve((start[0], start[1] - 0.012), CUBE_HALF)   # 推到方块边缘
    away = solve((start[0], start[1] - 0.055), CUBE_HALF + 0.11)

    segs = [(r.arm_deg(), back, 300, SD.SHUT, SD.SHUT),
            (back, low, 240, SD.SHUT, SD.SHUT),
            (low, contact, 55, SD.SHUT, SD.SHUT),    # 高速撞击（0.36 m/s）
            (contact, away, 200, SD.SHUT, SD.SHUT)]  # 立刻退开，让方块自己滑
    S, A, seg_end = [], [], []
    for p0, p1, n, g0, g1 in segs:
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
            if k % 2 == 0:
                S.append(state18(r, d, qadr, dj))
                A.append(np.concatenate([[np.rad2deg(d.ctrl[cj[nm]]) for nm in ARM],
                                         [np.rad2deg(d.ctrl[cj["gripper"]])]]))
        seg_end.append(len(S))

    # 推完时刻 = 抬起段开头。从这里开环预测 settle 步
    i_hit = min(seg_end[2], len(S) - 1)         # 撞击结束（方块刚获得速度）
    s0 = np.array(S[i_hit], np.float64)
    t0_pos = s0[12:15].copy()
    acts = np.array(A[i_hit:], np.float32)      # 退开动作
    pad = np.repeat(acts[-1:], max(0, settle // 2 - len(acts)), axis=0)
    acts = np.concatenate([acts, pad])[:settle // 2]

    s = s0.copy()
    for a in acts:
        s = wm.step(s, a)
    p_wm = s[12:15]

    # 真值：继续静置
    for _ in range(settle):
        mujoco.mj_step(m, d)
    true = d.qpos[qadr:qadr + 3].copy()

    p_zoh = t0_pos
    p_lv = t0_pos + s0[15:18] * 0.004 * settle
    return dict(zoh=float(np.linalg.norm(p_zoh - true) * 1000),
                lv=float(np.linalg.norm(p_lv - true) * 1000),
                wm=float(np.linalg.norm(p_wm - true) * 1000),
                moved=float(np.linalg.norm(true[:2] - start) * 1000))


def main():
    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = SD.DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")]
    dj = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")]
    wm = WorldModel18("world_model/model_hinge3.npz")

    print("推方块 → 抬起退开 0.6s → 预测落点 vs 实际（mm）")
    print("  %-4s %-10s %-10s %-10s %-10s" % ("ep", "实际滑行", "零阶保持", "线性外推", "世界模型"))
    res = []
    for ep in range(6):
        mujoco.mj_resetData(m, d)
        d.qpos[qadr:qadr + 3] = [0.250, -0.140, CUBE_HALF]
        d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = SD.OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        out = push_then_predict(r, cj, qadr, dj, wm)
        res.append(out)
        print("  %2d   %6.1fmm    %6.1fmm    %6.1fmm    %6.1fmm"
              % (ep + 1, out["moved"], out["zoh"], out["lv"], out["wm"]), flush=True)

    print("\n均值：零阶保持 %.1f | 线性外推 %.1f | 世界模型 %.1f mm"
          % (np.mean([x["zoh"] for x in res]),
             np.mean([x["lv"] for x in res]),
             np.mean([x["wm"] for x in res])))
    print("（抓取容差 15mm；超过就是抓空）")


if __name__ == "__main__":
    main()
