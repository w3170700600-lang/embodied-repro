# -*- coding: utf-8 -*-
"""看夹爪与舵机的连接：打印 body 层级/关节轴，并渲染夹爪特写。"""
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from grasp_slide import SlideSim, TRAJ

SCENE = "so101/scene_task_grip2.xml"


def main():
    sim = SlideSim(SCENE)
    traj = np.load(TRAJ).astype(float)
    sim.reset(traj[0][:5], 0.060, [0.251, -0.201, 0.017])
    for i in range(232):
        sim.cmd(traj[i][:5], 0.060)
        sim.step()
    m, d = sim.model, sim.data

    print("=== body 树（从 wrist 往下）===")
    for name in ("wrist", "gripper", "moving_jaw_so101_v1"):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        p = m.body_parentid[b]
        print("  %-26s parent=%-24s pos=%s" %
              (name, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, p), np.round(m.body_pos[b], 4)))

    print("\n=== gripper slide 关节 ===")
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
    print("  axis  = %s" % np.round(m.jnt_axis[j], 4))
    print("  pos   = %s  (关节在 body 内的安装点)" % np.round(m.jnt_pos[j], 4))
    print("  range = %s" % np.round(m.jnt_range[j], 4))
    print("  qpos  = %.1f mm" % (d.qpos[m.jnt_qposadr[j]] * 1000))

    print("\n=== 舵机与夹爪的世界位置 ===")
    for name in ("wrist", "gripper", "moving_jaw_so101_v1"):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        print("  %-26s %s" % (name, np.round(d.xpos[b], 4)))
    for g in ("sts3215_03a_v1", "sts3215_03a_no_horn_v1"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        if gid >= 0:
            print("  geom %-21s %s" % (g, np.round(d.geom_xpos[gid], 4)))

    # 两块板的法向与位置
    print("\n=== 两块指板 ===")
    for gn in ("plate_gripper", "plate_moving_jaw_so101_v1"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn)
        R = d.geom_xmat[gid].reshape(3, 3)
        print("  %-30s pos=%s  法向(局部z)=%s" %
              (gn, np.round(d.geom_xpos[gid], 4), np.round(R[:, 2], 3)))

    # 特写渲染
    gp = d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate_gripper")]
    lun = 0.5 * (d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate_gripper")]
                 + d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate_moving_jaw_so101_v1")])
    ren = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lun
    cam.distance = 0.16
    cam.azimuth = 120
    cam.elevation = -12
    ren.update_scene(d, camera=cam)
    from PIL import Image
    Image.fromarray(ren.render()).save(os.path.join(HERE, "docs", "gripper_closeup.png"))
    print("\n特写 -> docs/gripper_closeup.png")
    ren.close()


if __name__ == "__main__":
    main()
