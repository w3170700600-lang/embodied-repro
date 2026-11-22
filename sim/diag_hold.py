# -*- coding: utf-8 -*-
"""世界模型的真正用法：提起前先在模型里预演，判断这一抓会不会半路掉。

## 和前一个脚本的区别

`diag_wm_guard.py` 是「预测 vs 实测」比对，属于事后发现（方块已经被推走了）。
这里是**事前推演**：从抓住的状态出发，用 WM 把「继续提起 + 横移」这段动作在模型里
跑一遍，看方块会不会从爪指间滑出去。会掉就先别提，放下来重抓。

这才是「世界模型」的名字该有的意思：在模型里试演，避免在现实里失败。

## 判据

抓住之后，方块应当跟着夹爪刚性上升。所以用「方块上升量 / 夹爪上升量」这个比值：
    ≈1   夹得牢
    ≈0   完全没夹住
    中间  会滑、会掉

WM 在 100 步（0.4s）上的方块位置误差约 5mm，而提起高度是 115mm，
比值判据对这点误差不敏感 —— 信噪比足够。

## 怎么造「抓住但会掉」

夹爪合到不同角度：0.19 rad 是刚好夹住 30mm 方块的位置，继续闭合才产生夹持力。
所以合到 0.19 / 0.15 / 0.10 / 0.05 / -0.05 / -0.10，就能造出从「一碰就掉」到「夹得很稳」的梯度。

用法：
  D:/mujoco-env/Scripts/python.exe diag_hold.py
"""
import argparse

import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot
from world_model.wm18 import WorldModel18
from world_model.wm_monitor import state18

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = "so101/scene_stack.xml"
DT = 1.0 / 500
OPEN = 0.55
BASE = (0.265, -0.115)
WM_STEPS = 100          # 预演 100 个 WM 步 = 0.4s
SPAN = 320              # 横移 120mm 用的步数


def solve(r, m, d, xy, z, th):
    r.set_arm(HOME)
    d.qpos[r.qa["gripper"]] = th
    mujoco.mj_forward(m, d)
    return r.ik_site(np.array([xy[0], xy[1], z]), theta=th)


def run(r, cj, qadr, dj, close_to, wm=None, drag=0.0):
    """抓一次并搬运，返回 (是否全程未掉, 提起后 z, WM 预演比值)。"""
    m, d = r.m, r.d
    mujoco.mj_resetData(m, d)
    d.qpos[qadr:qadr + 3] = [BASE[0], BASE[1], CUBE_HALF]
    d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
    for nm, off in (("green", (0.330, -0.075)), ("blue", (0.205, -0.175))):
        oid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % nm)
        ad = m.jnt_qposadr[oid]
        d.qpos[ad:ad + 3] = [off[0], off[1], CUBE_HALF]
        d.qpos[ad + 3:ad + 7] = [1, 0, 0, 0]
    r.set_arm(np.zeros(5))
    d.qpos[r.qa["gripper"]] = OPEN
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    above = solve(r, m, d, BASE, CUBE_HALF + 0.085, OPEN)
    grasp = solve(r, m, d, BASE, CUBE_HALF - 0.004, OPEN)
    lift = solve(r, m, d, BASE, CUBE_HALF + 0.115, close_to)

    segs = [(r.arm_deg(), above, 300, OPEN, OPEN),
            (above, above, 150, OPEN, OPEN),
            (above, grasp, 420, OPEN, OPEN),
            (grasp, grasp, 200, OPEN, OPEN),
            (grasp, grasp, 420, OPEN, close_to)]
    for p0, p1, n, g0, g1 in segs:
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)

    # ---- 这里就是「决定要不要提」的时刻：先用 WM 预演 ----
    ratio = None
    if wm is not None:
        s0 = state18(r, d, qadr, dj).astype(np.float64)
        z0 = s0[14]
        # 预演提起段的动作（每 2 个仿真步 = 1 个 WM 步）
        st = s0.copy()
        for k in range(WM_STEPS):
            t = SD.ease(min(1.0, (k + 1) / (380 / 2)))
            arm = [grasp[j] + (lift[j] - grasp[j]) * t for j in range(5)]
            a = np.concatenate([[arm[j] for j in range(5)], [np.rad2deg(close_to)]]).astype(np.float32)
            st = wm.step(st, a)
        dz_cube = st[14] - z0
        dz_grip = 0.115 - (-0.004)
        ratio = float(dz_cube / dz_grip)

    # ---- 真实执行：提起 + 横移 ----
    z_grasp = d.qpos[qadr + 2]
    segs2 = [(grasp, lift, 380, close_to, close_to)]
    for p0, p1, n, g0, g1 in segs2:
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
    z_after_lift = d.qpos[qadr + 2]
    lifted_ok = bool(z_after_lift > CUBE_HALF + 0.06)

    # 横移 120mm（更接近真实搬运）
    target = solve(r, m, d, (BASE[0], BASE[1] + 0.12), CUBE_HALF + 0.115, close_to)
    for k in range(SPAN):
        t = SD.ease((k + 1) / SPAN)
        for j, nm in enumerate(ARM):
            d.ctrl[cj[nm]] = np.deg2rad(lift[j] + (target[j] - lift[j]) * t)
        d.ctrl[cj["gripper"]] = close_to
        mujoco.mj_step(m, d)
    z_end = d.qpos[qadr + 2]
    survived = bool(z_end > CUBE_HALF + 0.06)
    return survived, lifted_ok, z_after_lift, ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="world_model/model_hinge3.npz")
    ap.add_argument("--span", type=int, default=320, help="横移步数，越大越慢")
    a = ap.parse_args()
    global SPAN
    SPAN = a.span

    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")
    qadr, dj = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    wm = WorldModel18(a.model)

    print("夹爪闭合程度 → 抓持牢不牢（搬运 120mm 后是否还夹着）")
    print("  %-10s %-10s %-12s %-12s %s" %
          ("合到位", "提起后z", "搬运后", "WM预演比值", "判定"))
    for close_to in (0.19, 0.15, 0.10, 0.05, -0.02, -0.10):
        survived, lifted_ok, z_lift, ratio = run(r, cj, qadr, dj, close_to, wm)
        verdict = "夹得牢" if (lifted_ok and survived) else \
                  ("提起就掉" if not lifted_ok else "半路掉了")
        print("  %-10s %6.1fmm  %-12s %-12s %s" %
              ("%.2f" % close_to, z_lift * 1000,
               "还在" if survived else "掉了",
               ("%.2f" % ratio) if ratio is not None else "—", verdict), flush=True)


if __name__ == "__main__":
    main()
