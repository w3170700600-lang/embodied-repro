# -*- coding: utf-8 -*-
"""在线验证：闭环重规划后到底抓得住吗（对比开环老做法）。

对应 `diag_push_mpc.py` 的离线结论——把预测 horizon 从 0.6s 缩到 100ms 后误差归零。
这里用真实抓取确认，而且刻意只用**零阶保持**（最朴素的方法）：
如果 ZOH + 短 horizon 就能抓满，那说明世界模型在这个任务里确实没有位置。

  --mode open   撞击瞬间看一眼，开环预测到 T_grab（老做法）
  --mode close  推进到 T_grab−D 再看一眼，只预测 D 秒（TD-MPC2 式重规划）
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
WM_DT = 0.004


def state18(r, d, qadr, dj):
    q = np.rad2deg([d.qpos[r.qa[n]] for n in ARM])
    dq = np.rad2deg([d.qvel[r.qa[n]] for n in ARM])
    return np.concatenate([q, dq,
                           [np.rad2deg(d.qpos[r.qa["gripper"]]),
                            np.rad2deg(d.qvel[r.qa["gripper"]])],
                           d.qpos[qadr:qadr + 3],
                           d.qvel[dj:dj + 3]]).astype(np.float32)


def predict(s, t_rem, method, wm, act_hold):
    if method == "零阶保持":
        return s[12:15].copy()
    if method == "线性外推":
        return s[12:15] + s[15:18] * t_rem
    st = np.array(s, np.float64)
    for _ in range(int(round(t_rem / WM_DT))):
        st = wm.step(st, act_hold)
    return st[12:15].copy()


def run(r, cj, qadr, dj, x0, y0, method, mode, delay, t_grab, wm, friction=None):
    """撞击 → 按 mode 决定何时观测 → 抓。返回 (预测点, 真值, 是否抓起)。"""
    m, d = r.m, r.d
    if friction is not None:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_red_geom")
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

    cur = r.arm_deg()
    for p1, n in ((back, 300), (low, 240), (hit, 55)):
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(cur[j] + (p1[j] - cur[j]) * t)
            d.ctrl[cj["gripper"]] = SD.SHUT
            mujoco.mj_step(m, d)
        cur = p1.copy()

    n_tot = int(round(t_grab / DT))
    i_obs = 0 if mode == "open" else max(0, n_tot - int(round(delay / DT)))
    obs_state, act_hold, pred = None, None, None
    cur = r.arm_deg()
    for k in range(n_tot):
        if k < 200:
            t = SD.ease((k + 1) / 200)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(cur[j] + (away[j] - cur[j]) * t)
        d.ctrl[cj["gripper"]] = SD.SHUT
        mujoco.mj_step(m, d)
        if k == i_obs:
            obs_state = state18(r, d, qadr, dj)
            act_hold = np.concatenate([[np.rad2deg(d.ctrl[cj[nm]]) for nm in ARM],
                                       [np.rad2deg(d.ctrl[cj["gripper"]])]]).astype(np.float32)
            pred = predict(obs_state, (n_tot - i_obs) * DT, method, wm, act_hold)
    truth = d.qpos[qadr:qadr + 3].copy()
    ok = grab_at(r, cj, qadr, pred[:2])
    return pred, truth, ok


def grab_at(r, cj, qadr, xy):
    m, d = r.m, r.d
    tg = np.array([xy[0], xy[1], CUBE_HALF])

    def solve(dz, th=None):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SD.SHUT if th is None else th
        mujoco.mj_forward(m, d)
        return r.ik_site(tg + np.array([0, 0, dz]), theta=th)

    above = solve(0.085, SD.OPEN)
    grasp = solve(-0.004, SD.OPEN)
    lift = solve(0.095)
    for p0, p1, n, g0, g1 in ((r.arm_deg(), above, 300, SD.OPEN, SD.OPEN),
                              (above, above, 150, SD.OPEN, SD.OPEN),
                              (above, grasp, 420, SD.OPEN, SD.OPEN),
                              (grasp, grasp, 200, SD.OPEN, SD.OPEN),
                              (grasp, grasp, 420, SD.OPEN, SD.SHUT),
                              (grasp, lift, 380, SD.SHUT, SD.SHUT)):
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
    return bool(d.qpos[qadr + 2] > CUBE_HALF + 0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="world_model/model_hinge3.npz")
    ap.add_argument("--friction", type=float, default=None)
    ap.add_argument("--t-grab", type=float, default=0.6)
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
    # (mode, delay, method)
    cfgs = [("open", 0.0, "零阶保持"), ("open", 0.0, "世界模型"),
            ("close", 0.10, "零阶保持"), ("close", 0.10, "世界模型")]
    tally = {c: 0 for c in cfgs}
    print("T_grab=%.1fs  摩擦=%s" % (a.t_grab, a.friction if a.friction else "默认1.2"))
    print("  %-16s %s" % ("位置", " ".join("%s%s" % (
        "开环" if c[0] == "open" else "闭环%.0fms" % (c[1] * 1000), "ZOH" if c[2] == "零阶保持" else "WM")
        for c in cfgs)))
    for x0, y0 in cases:
        row = []
        for c in cfgs:
            pred, truth, ok = run(r, cj, qadr, dj, x0, y0, c[2], c[0], c[1], a.t_grab, wm, a.friction)
            e = float(np.linalg.norm(pred[:2] - truth[:2]) * 1000)
            tall = np.linalg.norm(truth[:2] - np.array([x0, y0])) * 1000
            row.append("%5.1f(e%4.0f)%s" % (e, tall, "✓" if ok else "✗"))
            tally[c] += ok
        print("  (%.3f,%.3f) %s" % (x0, y0, " ".join(row)), flush=True)
    print("\n  ==== 抓取成功率（5 个位置）====")
    for c in cfgs:
        print("    %s%s: %d/5" % ("开环 " if c[0] == "open" else "闭环%.0fms " % (c[1] * 1000),
                                  "零阶保持" if c[2] == "零阶保持" else "世界模型", tally[c]))


if __name__ == "__main__":
    main()
