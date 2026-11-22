# -*- coding: utf-8 -*-
"""看合爪阶段到底谁挡住了 slide：打印每个接触的 geom 名与法向力。"""
import numpy as np
import mujoco

from grasp_slide import SlideSim, TRAJ

SCENE = "so101/scene_task_grip.xml"


def gname(m, g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ("geom%d" % g)


def main():
    traj = np.load(TRAJ).astype(float)
    sim = SlideSim(SCENE)
    sim.reset(traj[0][:5], 0.060, [0.251, -0.201, 0.017])
    m, d = sim.model, sim.data
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")

    for i in range(274):
        s = 0.060 if i < 232 else (0.060 + (0.018 - 0.060) * (i - 232) / 24.0 if i < 256 else 0.018)
        sim.cmd(traj[i][:5], s)
        sim.step()

        if i in (240, 245, 250, 258, 260, 262):
            print("\n=== 步 %d  slide=%.2fmm  ctrl=%.2fmm  force=%.2fN  ncon=%d ===" %
                  (i, d.qpos[sim.qid[5]] * 1000, d.ctrl[sim.cid[5]] * 1000,
                   d.actuator_force[5], d.ncon), flush=True)
            for k in range(d.ncon):
                c = d.contact[k]
                f = np.zeros(6)
                mujoco.mj_contactForce(m, d, k, f)
                print("   %-28s <-> %-28s  法向 %6.2f N" %
                      (gname(m, c.geom1), gname(m, c.geom2), f[0]), flush=True)
            # 方块位置与板面位置
            ca = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
            print("   方块 z=%.1fmm  板缝=%.1fmm" % (d.qpos[ca + 2] * 1000, d.qpos[sim.qid[5]] * 1000))


if __name__ == "__main__":
    main()
