# -*- coding: utf-8 -*-
"""验证"下探时后爪指撞盒子后壁"是不是抓取失败的主因。

线索：ep2 感知误差 0.6mm（极准）却抓不起来，方块 y=-0.166，
      而盒子后壁在 y=-0.1975、高 12mm。夹爪下探时开口 82mm（±41mm）→
      后爪指会伸到 y=-0.207，正好穿过盒壁。

本脚本做两件事：
  A. 标定 hinge 角 θ → 实际开口宽度（旧代码一直用 0.90 = "张 82mm"）
  B. 固定 x、扫 y（离盒壁的远近），用**精确** target 抓，看成功率与方块位移
     —— 排除感知误差这个变量，纯粹看几何冲突
"""
import mujoco
import numpy as np

from demo_multi import BIN, COLORS, CUBE_HALF
from demo_smooth import Robot
from eval_hybrid import OPEN, SHUT, grasp_once

PARK = {c: (0.55, 0.10 + 0.06 * i) for i, c in enumerate(COLORS)}
GID = ("fixed_jaw_sph_tip%d", "moving_jaw_sph_tip%d")


def opening(r):
    m, d = r.m, r.d
    pf = np.mean([d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, GID[0] % i)]
                  for i in (1, 2, 3)], axis=0)
    pm = np.mean([d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, GID[1] % i)]
                  for i in (1, 2, 3)], axis=0)
    return float(np.linalg.norm(pf - pm)), pf, pm


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}

    # ---------- A. θ → 开口宽度 ----------
    print("=== A. 夹爪角 → 实际开口宽度 ===")
    r.set_arm(np.zeros(5))
    for th in (0.30, 0.45, 0.60, 0.75, 0.90, 1.10):
        d.qpos[r.qa["gripper"]] = th
        mujoco.mj_forward(m, d)
        w, pf, pm = opening(r)
        print("  θ=%.2f rad  开口 %5.1f mm  单边 %5.1f mm" % (th, w * 1000, w * 500))

    # ---------- B. 扫 y ----------
    print("\n=== B. 精确 target 下，方块离盒壁的远近对抓取的影响 ===")
    print("  （盒后壁 y=-0.1975，高 12mm；开口 82mm 时后爪指到 pinch_y-41mm）")
    print("   y(mm)  后爪指y  %s" % "  结果   方块位移  提起高度")
    for y in (-0.174, -0.166, -0.156, -0.146, -0.136, -0.120):
        nok = 0
        disp, lift = [], []
        for rep in range(3):
            mujoco.mj_resetData(m, d)
            for c in COLORS:
                p = (0.218, y) if c == "green" else PARK[c]
                d.qpos[qj[c]:qj[c] + 3] = [p[0], p[1], CUBE_HALF]
                d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
            d.qvel[:] = 0
            r.set_arm(np.zeros(5))
            d.qpos[r.qa["gripper"]] = OPEN
            mujoco.mj_forward(m, d)
            p0 = d.qpos[qj["green"]:qj["green"] + 3].copy()
            grasp_once(r, d, m, cj, np.array([0.218, y]))
            p1 = d.qpos[qj["green"]:qj["green"] + 3].copy()
            # 用桌面摩擦保持：提起后 z 明显高于半高才算成功
            ok = p1[2] > CUBE_HALF + 0.02
            nok += ok
            disp.append(np.hypot(*(p1[:2] - p0[:2])) * 1000)
            lift.append(p1[2] * 1000)
        back = (y - 0.041) * 1000
        print("  %6.1f  %6.1f   %d/3   %5.1fmm   %5.1fmm" %
              (y * 1000, back, nok, np.mean(disp), np.mean(lift)))


if __name__ == "__main__":
    main()
