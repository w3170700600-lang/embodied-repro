# -*- coding: utf-8 -*-
"""修正移动爪的滑动方向：改为沿两板连线（板面法向），而不是沿舵机轴。

原 axis 与两板连线差 48.5°，导致合爪时移动爪"斜着扫"，把方块推歪。
"""
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from grasp_slide import SlideSim, TRAJ

SRC = "so101/scene_task_grip2.xml"
DST = "so101/scene_task_grip3.xml"


def calc_axis_local():
    """在合爪前的姿态下，算"两板连线方向"在 moving_jaw 局部坐标里的表示。"""
    sim = SlideSim(SRC)
    traj = np.load(TRAJ).astype(float)
    sim.reset(traj[0][:5], 0.060, [0.251, -0.201, 0.017])
    for i in range(232):
        sim.cmd(traj[i][:5], 0.060)
        sim.step()
    m, d = sim.model, sim.data
    gp = d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate_gripper")]
    gm = d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate_moving_jaw_so101_v1")]
    jaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    R = d.xmat[jaw].reshape(3, 3)
    n_world = gm - gp                      # 从固定板指向移动板 = 张开方向
    n_world /= np.linalg.norm(n_world)
    axis_local = R.T @ n_world
    axis_local /= np.linalg.norm(axis_local)
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
    old = m.jnt_axis[j].copy()
    print("原 axis(局部) %s" % np.round(old, 4))
    print("两板连线(世界) %s  长度 %.1f mm" % (np.round(n_world, 3), np.linalg.norm(gm - gp) * 1000))
    print("新 axis(局部) %s" % np.round(axis_local, 4))
    ang = np.degrees(np.arccos(np.clip(old @ axis_local, -1, 1)))
    print("原/新夹角 %.1f°" % ang)
    return axis_local


def main():
    ax = calc_axis_local()
    s = open(SRC, encoding="utf-8").read()
    old_str = 'axis="0.974561 -0.224124 0"'
    new_str = 'axis="%.6f %.6f %.6f"' % tuple(ax)
    if old_str not in s:
        print("!! 未找到原 axis 字符串")
        return
    s = s.replace(old_str, new_str)
    open(DST, "w", encoding="utf-8", newline="\n").write(s)
    print("生成 %s  axis=%s" % (DST, new_str))


if __name__ == "__main__":
    main()
