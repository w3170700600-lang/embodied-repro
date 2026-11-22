# -*- coding: utf-8 -*-
"""慢合爪 / 两段合爪测试：验证能否扩大"方块位置偏一点也能抓"的窗口。

基于 grip6（两板已对齐 15mm）。原合爪 24 步（232→256），本脚本把合爪段
拉长到 N 步，arm 保持抓取姿态不动，抬升段用 TRAJ 的 256→315。
"""
import numpy as np
import mujoco

from grasp_slide import SlideSim, TRAJ

SCENE = "so101/scene_task_grip6.xml"
OPEN = 0.060
CLOSE = 0.016


def make_seq(close_steps=24, close=CLOSE, two_stage=False):
    """返回 (arm_seq (T,5), slide_seq (T,))。"""
    traj = np.load(TRAJ).astype(float)
    pre = traj[:232, :5]                    # 接近到抓取位
    lift = traj[256:316, :5]                # 抬升段（60 步）
    grab = traj[232, :5]                    # 抓取姿态（合爪时 arm 不动）

    arm = list(pre)
    sl = [OPEN] * len(pre)

    if two_stage:
        # 两段：先 12 步快速合到 0.040（还没碰到方块），再慢合到目标
        n1 = 12
        n2 = max(1, close_steps - n1)
        for k in range(n1):
            arm.append(grab); sl.append(OPEN + (0.040 - OPEN) * (k + 1) / n1)
        for k in range(n2):
            arm.append(grab); sl.append(0.040 + (close - 0.040) * (k + 1) / n2)
    else:
        for k in range(close_steps):
            arm.append(grab)
            sl.append(OPEN + (close - OPEN) * (k + 1) / close_steps)

    for a in lift:                          # 抬升，slide 保持合拢
        arm.append(a); sl.append(close)

    return np.asarray(arm), np.asarray(sl)


def run_once(x, y, close_steps=24, two_stage=False, close=CLOSE, hold=45, sim=None):
    arm, sl = make_seq(close_steps, close, two_stage)
    own = sim is None
    if own:
        sim = SlideSim(SCENE)
    sim.reset(arm[0], OPEN, [x, y, 0.017])
    m, d = sim.model, sim.data
    ca = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
    peak = d.qpos[ca + 2]
    for i in range(len(arm)):
        sim.cmd(arm[i], sl[i]); sim.step()
        peak = max(peak, d.qpos[ca + 2])
    z_stop = d.qpos[ca + 2]
    for _ in range(hold):
        sim.cmd(arm[-1], close); sim.step()
    z_hold = d.qpos[ca + 2]
    return peak, z_stop, z_hold


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, nargs="+", default=[24, 40, 60, 80])
    ap.add_argument("--two-stage", action="store_true")
    a = ap.parse_args()

    # 测试点：中心 + 各方向偏移（15mm ≈ 圆弧 2.7°）
    pts = [
        (0.251, -0.201, "中心"),
        (0.240, -0.214, "左16mm"),
        (0.229, -0.226, "左32mm"),
        (0.261, -0.188, "右16mm"),
        (0.271, -0.174, "右32mm"),
        (0.240, -0.190, "前12mm"),
        (0.240, -0.214, "前/左"),
    ]
    for steps in a.steps:
        ok = 0
        print("\n=== 合爪 %d 步 %s ===" % (steps, "两段" if a.two_stage else "线性"))
        for x, y, name in pts:
            peak, zs, zh = run_once(x, y, close_steps=steps, two_stage=a.two_stage)
            good = zh > 0.05
            ok += good
            print("  %-7s 峰值%+4.0fmm 停%.3f %s" % (name, (peak - 0.015) * 1000, zh,
                  "✓" if good else "✗"))
        print("  成功率 %d/%d" % (ok, len(pts)))


if __name__ == "__main__":
    main()
