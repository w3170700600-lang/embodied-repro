# -*- coding: utf-8 -*-
"""对比 flat 与 grip 两个场景在同一轨迹 246 步时的状态。"""
import numpy as np
import mujoco

from grasp_slide import SlideSim, TRAJ


def run(scene_name, scene):
    traj = np.load(TRAJ).astype(float)
    sim = SlideSim(scene)
    sim.reset(traj[0][:5], 0.060, [0.251, -0.201, 0.017])
    m, d = sim.model, sim.data
    for i in range(246):
        s = 0.060 if i < 232 else 0.060 + (0.018 - 0.060) * (i - 232) / 24.0
        sim.cmd(traj[i][:5], s)
        sim.step()
    gp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate_gripper")
    gm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate_moving_jaw_so101_v1")
    ca = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
    print("%-10s 目标arm=%s" % (scene_name, np.round(traj[245][:5], 1)))
    print("           实到arm=%s" % np.round(np.rad2deg(d.qpos[sim.qid[:5]]), 1))
    print("           slide=%.1fmm(ctrl %.1f)  板z 固定 %.1f / 移动 %.1f  方块z %.1f  ncon=%d" %
          (d.qpos[sim.qid[5]] * 1000, d.ctrl[sim.cid[5]] * 1000,
           d.geom_xpos[gp][2] * 1000, d.geom_xpos[gm][2] * 1000, d.qpos[ca + 2] * 1000, d.ncon))


run("flat", "so101/scene_task_slide_flat.xml")
run("grip", "so101/scene_task_grip.xml")
