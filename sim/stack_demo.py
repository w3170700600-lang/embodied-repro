# -*- coding: utf-8 -*-
"""堆叠任务基线：把红方块摞到绿方块上。

为什么换成堆叠：原任务是"搬到盒子里"——接触后果简单（抓起/抓空），
每一步都有解析解，世界模型没有用武之地。
堆叠不一样：放下去的瞬间是两个自由刚体的接触，会不会滑、会不会把底座撞歪、
会不会整体塌，IK 和几何都算不出来，只能靠"想象后果"。

本脚本先建立**无世界模型的脚本基线**，回答两个问题：
  1. 这个任务在 MuJoCo 里能不能稳定跑通（物理别乱抖）
  2. 纯脚本的成功率有多高——如果本来就 95%，世界模型同样没有空间

判定（三条同时满足才算成功）：
  · 红块中心 z 落在 0.035~0.062（坐在绿块顶面 0.030 上方）
  · 红绿水平偏差 < 12mm
  · 红块倾斜 < 15°（倒了不算）

跑法：D:/mujoco-env/Scripts/python.exe stack_demo.py --n 20
"""
import argparse
import random

import mujoco
import numpy as np

from demo_multi import COLORS, CUBE_HALF
from demo_smooth import HOME, Robot, ease

SCENE = "so101/scene_stack.xml"

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
DT = 1.0 / 500.0
OPEN, SHUT = 0.55, -0.10      # 与搬运任务一致（0.42 太小会撞方块）
WIDE = 0.78                   # 松爪用（略大于方块宽度即可，行程过大反而推走方块）
TOP_Z = 2 * CUBE_HALF         # 底座顶面高度 0.030


def tilt_deg(q):
    """方块局部 z 轴与世界 z 轴的夹角（度）。"""
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    up = R @ np.array([0, 0, 1.0])
    return float(np.rad2deg(np.arccos(np.clip(up[2], -1, 1))))


def run_stack(r, cj, qj, src_xy, dst_xy, grasp_dz=0.0, place_gap=0.002,
              lower_speed=1.0, on_step=None):
    """完整堆叠一次。返回指标字典。"""
    m, d = r.m, r.d

    def solve(t, dz, theta=None):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SHUT if theta is None else theta
        mujoco.mj_forward(m, d)
        return r.ik_site(np.array([t[0], t[1], CUBE_HALF + dz]), theta=theta)

    src = np.array(src_xy)
    dst = np.array(dst_xy)
    # 抓取段
    above = solve(src, 0.085, OPEN)
    grasp = solve(src, -0.004 + grasp_dz, OPEN)
    lift = solve(src, 0.095)
    # 搬运段
    over = solve((dst[0], dst[1]), 0.095)
    lower = solve((dst[0], dst[1]), TOP_Z + CUBE_HALF + place_gap - CUBE_HALF)
    up = solve((dst[0], dst[1]), 0.130)

    segs = [
        (r.arm_deg(), above, 300, OPEN, OPEN),
        (above, above, 200, OPEN, OPEN),          # 到点后停一下，消掉下冲速度
        (above, grasp, 420, OPEN, OPEN),
        (grasp, grasp, 200, OPEN, OPEN),          # 到点停稳再合爪（下探有残余速度会把方块推走）
        (grasp, grasp, 420, OPEN, SHUT),
        (grasp, lift, 380, SHUT, SHUT),
        (lift, over, 480, SHUT, SHUT),
        (over, lower, int(320 / lower_speed), SHUT, SHUT),
        (lower, lower, 200, SHUT, WIDE),          # 松爪
        (lower, up, 300, WIDE, WIDE),             # 抬起让开
    ]
    trace = []
    for si, (p0, p1, n, g0, g1) in enumerate(segs):
        for k in range(n):
            t = ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
            if on_step is not None:
                on_step(si, k, n)
        trace.append((si, d.qpos[qj["red"]:qj["red"] + 3].copy(),
                      d.qpos[qj["green"]:qj["green"] + 3].copy(),
                      tilt_deg(d.qpos[qj["red"] + 3:qj["red"] + 7]),
                      float(np.hypot(*(d.qpos[qj["red"]:qj["red"] + 2]
                                       - d.qpos[qj["green"]:qj["green"] + 2])) * 1000)))

    p_src = d.qpos[qj["red"]:qj["red"] + 3].copy()
    q_src = d.qpos[qj["red"] + 3:qj["red"] + 7].copy()
    p_dst = d.qpos[qj["green"]:qj["green"] + 3].copy()
    q_dst = d.qpos[qj["green"] + 3:qj["green"] + 7].copy()
    xy_err = float(np.hypot(*(p_src[:2] - p_dst[:2])) * 1000)
    tilt_a, tilt_b = tilt_deg(q_src), tilt_deg(q_dst)
    on_top = 0.035 < p_src[2] < 0.062
    ok = on_top and xy_err < 12.0 and tilt_a < 15.0
    return dict(ok=ok, z=p_src[2], xy_err=xy_err, tilt_a=tilt_a, tilt_b=tilt_b,
                dst_shift=float(np.hypot(*(p_dst[:2] - dst)) * 1000), trace=trace)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in ("red", "green")}

    print("%-4s %-22s %-6s %-8s %-8s %-7s %-7s" %
          ("ep", "底座位置 / 落点偏差", "结果", "红块z", "水平偏差", "倾斜", "底座被推"))
    n_ok = 0
    res = []
    for ep in range(a.n):
        rng = random.Random(a.seed0 + ep)
        # 底座固定在工作区中部；红块随机落在附近但不重叠
        dst = np.array([0.262 + rng.uniform(-0.006, 0.006), -0.140 + rng.uniform(-0.006, 0.006)])
        # 采样：clip 会把点挤到边界，可能破坏最小间距 → 夹爪张开 61mm 时会撞到底座。
        # 实测间距 <30mm 必失败、>55mm 稳定，这里要求 ≥55mm。
        src = None
        for _ in range(200):
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(0.060, 0.100)
            c = dst + rad * np.array([np.cos(ang), np.sin(ang) * 0.8])
            c[0] = np.clip(c[0], 0.205, 0.325)
            c[1] = np.clip(c[1], -0.158, -0.095)
            if np.hypot(*(c - dst)) >= 0.055:
                src = c
                break
        if src is None:
            continue

        mujoco.mj_resetData(m, d)
        d.qpos[qj["green"]:qj["green"] + 3] = [dst[0], dst[1], CUBE_HALF]
        d.qpos[qj["green"] + 3:qj["green"] + 7] = [1, 0, 0, 0]
        d.qpos[qj["red"]:qj["red"] + 3] = [src[0], src[1], CUBE_HALF]
        d.qpos[qj["red"] + 3:qj["red"] + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)

        m_ = run_stack(r, cj, qj, src, dst)
        res.append(m_)
        n_ok += m_["ok"]
        print("%2d   (%.3f,%.3f)/(%.3f,%.3f) %s  %5.1fmm  %5.1fmm  %5.1f°  %5.1fmm"
              % (ep + 1, src[0], src[1], dst[0], dst[1], "✓" if m_["ok"] else "✗",
                 m_["z"] * 1000, m_["xy_err"], m_["tilt_a"], m_["dst_shift"]), flush=True)
        if not m_["ok"] and a.verbose:
            print("     段末轨迹 (si: 红块xyz/绿块xyz):")
            for t in m_["trace"]:
                si, pr, pg, tl, dd = t
                print("       %d: 红(%+.3f,%+.3f,%+.3f) 倾斜%5.1f° 距绿%5.1fmm | 绿(%+.3f,%+.3f)"
                      % (si, pr[0], pr[1], pr[2], tl, dd, pg[0], pg[1]))

    print("\n==== 脚本基线成功率 %d/%d = %.0f%% ====" % (n_ok, a.n, 100 * n_ok / a.n))
    zs = np.array([x["z"] for x in res])
    print("红块最终高度 中位 %.1fmm  范围 %.1f~%.1f" % (np.median(zs) * 1000, zs.min() * 1000, zs.max() * 1000))
    print("底座被推动 中位 %.1fmm  max %.1f" %
          (np.median([x["dst_shift"] for x in res]), max(x["dst_shift"] for x in res)))


if __name__ == "__main__":
    main()
