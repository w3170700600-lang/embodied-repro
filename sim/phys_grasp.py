# -*- coding: utf-8 -*-
"""物理抓取测试：官方 hinge 夹爪真正靠接触力抓起 30mm 方块。

流程：摆位 → 移到抓取位（夹持中心=方块中心-4mm）→ 合爪 → 抬升 → 判定。
判定标准：
  1) 合爪时爪面与方块之间有接触（不是空夹）
  2) 方块没被推走（水平位移 < 10mm）
  3) 抬升后方块随夹爪一起上升（相对夹爪无下滑 > 8mm）
"""
import sys

import mujoco
import numpy as np

from demo_multi import CUBE_HALF
from demo_smooth import CLOSE_ANG, HOME, Robot

CUBE = sys.argv[1] if len(sys.argv) > 1 else "green"
XY = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.26, -0.13)

r = Robot()
m, d = r.m, r.d
m.opt.timestep = 1.0 / 500          # 物理测试用 2ms（200Hz 对接触太粗）

qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
      for c in ("red", "green", "blue")}
cg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_%s_geom" % CUBE)
cj = r.ci = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a): a for a in range(m.nu)}
ga = cj["gripper"]
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

ARM_BODIES = ("gripper", "moving_jaw_so101_v1")


def jaw_contacts():
    """返回 (接触数, 最大法向力)。"""
    n, fmax = 0, 0.0
    for k in range(d.ncon):
        ct = d.contact[k]
        if ct.geom1 == cg:
            other = ct.geom2
        elif ct.geom2 == cg:
            other = ct.geom1
        else:
            continue
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[other]) or ""
        if bn in ARM_BODIES or "jaw" in bn:
            n += 1
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, k, f)
            fmax = max(fmax, abs(f[0]))
    return n, fmax


def settle(ctrl_map, steps):
    for _ in range(steps):
        for jname, val in ctrl_map.items():
            d.ctrl[cj[jname]] = val
        mujoco.mj_step(m, d)


# ---- 1. 摆位 ----
mujoco.mj_resetData(m, d)
d.qpos[qj[CUBE]:qj[CUBE] + 3] = [XY[0], XY[1], CUBE_HALF]
d.qpos[qj[CUBE] + 3:qj[CUBE] + 7] = [1, 0, 0, 0]
# 其余两块停到远处
for c in ("red", "green", "blue"):
    if c == CUBE:
        continue
    d.qpos[qj[c]:qj[c] + 3] = [0.55, 0.10 + 0.06 * ("red green blue".split().index(c)), CUBE_HALF]
    d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
mujoco.mj_forward(m, d)

# ---- 2. 求抓取臂角 ----
# 用示教里已验证的抓取姿态作 IK 初值（从零位起会收敛到"爪插桌下"的分支）
zt = CUBE_HALF - 0.004
for i in range(8):
    r.set_arm(HOME)
    deg = r.ik_site(np.array([XY[0], XY[1], zt]))
    r.set_arm(deg)
    mujoco.mj_forward(m, d)
    low = r.gripper_lowest_z()
    print("  尝试 %d: 目标 z=%.0fmm 爪指最低 %+.1fmm 臂 %s" % (i + 1, zt * 1000, low * 1000, np.round(deg, 1)))
    if low > 0.002:
        break
    zt += 0.004

# ---- 3. 移到抓取位（张开爪）----
target = {n: np.deg2rad(v) for n, v in zip(ARM, deg)}
target["gripper"] = 1.60
settle(target, 500)
p0 = d.qpos[qj[CUBE]:qj[CUBE] + 3].copy()
print("就位后：方块 %s  爪角 %.1f°" % (np.round(p0, 4), np.rad2deg(d.qpos[r.qa['gripper']])))

# ---- 4. 合爪 ----
for k in range(300):
    target["gripper"] = 1.60 + (-0.10 - 1.60) * (k + 1) / 300
    settle(target, 1)
p1 = d.qpos[qj[CUBE]:qj[CUBE] + 3].copy()
ncon, fmax = jaw_contacts()
print("合爪后：爪角 %.1f°  接触 %d 个  最大法向力 %.2fN  方块位移 %.1fmm"
      % (np.rad2deg(d.qpos[r.qa['gripper']]), ncon, fmax, np.linalg.norm(p1 - p0) * 1000))

# ---- 5. 抬升 ----
pinch0 = r.pinch().copy()
cube0 = d.qpos[qj[CUBE]:qj[CUBE] + 3].copy()
for k in range(400):
    lift = deg.copy()
    lift[1] -= 18.0 * (k + 1) / 400      # shoulder_lift 负角 = 抬升（正角是往下压）
    for n, v in zip(ARM, lift):
        d.ctrl[cj[n]] = np.deg2rad(v)
    d.ctrl[ga] = -0.10
    mujoco.mj_step(m, d)
pinch1 = r.pinch().copy()
cube1 = d.qpos[qj[CUBE]:qj[CUBE] + 3].copy()
dz_pinch = (pinch1[2] - pinch0[2]) * 1000
dz_cube = (cube1[2] - cube0[2]) * 1000
print("抬升后：夹持点升 %+.1fmm  方块升 %+.1fmm  相对下滑 %.1fmm  爪角 %.1f°"
      % (dz_pinch, dz_cube, dz_pinch - dz_cube, np.rad2deg(d.qpos[r.qa['gripper']])))

ok = (ncon > 0 and np.linalg.norm(p1 - p0) < 0.010
      and dz_cube > 0.030 and (dz_pinch - dz_cube) < 0.008)
print("判定：%s" % ("✓ 抓起来了" if ok else "❌ 未通过"))
