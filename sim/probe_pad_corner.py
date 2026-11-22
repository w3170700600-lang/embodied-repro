# -*- coding: utf-8 -*-
"""算两块板的 8 个角点世界坐标，看板底是否伸到桌面(z=0)以下。"""
import numpy as np
import mujoco

from grasp_slide import SlideSim, TRAJ


def corners(m, d, gname):
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
    pos = d.geom_xpos[g].copy()
    mat = d.geom_xmat[g].reshape(3, 3).copy()
    hx, hy, hz = m.geom_size[g]
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                pts.append(pos + mat @ np.array([sx * hx, sy * hy, sz * hz]))
    return np.asarray(pts), (hx, hy, hz)


def main():
    traj = np.load(TRAJ).astype(float)
    sim = SlideSim("so101/scene_task_grip.xml")
    sim.reset(traj[0][:5], 0.060, [0.251, -0.201, 0.017])
    m, d = sim.model, sim.data

    for i in range(246):
        s = 0.060 if i < 232 else 0.060 + (0.018 - 0.060) * (i - 232) / 24.0
        sim.cmd(traj[i][:5], s)
        sim.step()

    print("步 245（合爪中）：")
    for gn in ("plate_gripper", "plate_moving_jaw_so101_v1"):
        pts, size = corners(m, d, gn)
        print("  %-28s size=(%.3f,%.3f,%.3f)  角点 z: 最低 %6.2f mm  最高 %6.2f mm" %
              (gn, *size, pts[:, 2].min() * 1000, pts[:, 2].max() * 1000))

    print("\n方块底面 z = %.1f mm  顶面 %.1f mm" %
          (d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")] + 2] * 1000 - 15,
           d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")] + 2] * 1000 + 15))


if __name__ == "__main__":
    main()
