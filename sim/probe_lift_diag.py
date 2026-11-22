# -*- coding: utf-8 -*-
"""诊断：抬升时夹爪到底发生了什么（slide 有没有被顶开、接触还在不在）。"""
import numpy as np
import mujoco

from grasp_slide import SlideSim, TRAJ

SCENE = "so101/scene_task_slide_flat.xml"
gid = lambda m, n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)


def main():
    traj = np.load(TRAJ).astype(float)
    sim = SlideSim(SCENE)
    sim.reset(traj[0][:5], 0.060, [0.251, -0.201, 0.017])
    m, d = sim.model, sim.data
    cadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
    gp, gm, gc = gid(m, "plate_gripper"), gid(m, "plate_moving_jaw_so101_v1"), gid(m, "cube_geom")
    gid_slide = 5

    print(" 步  slide(mm)  夹紧力N   板z(mm)  方块z(mm)  接触")
    for i in range(274):
        if i < 232:
            s = 0.060
        elif i < 256:
            s = 0.060 + (0.018 - 0.060) * (i - 232) / 24.0
        else:
            s = 0.018
        sim.cmd(traj[i][:5], s)
        sim.step()

        if i % 20 == 0 or 230 <= i <= 256 or i % 5 == 0 and i > 256:
            slide_mm = d.qpos[sim.qid[5]] * 1000
            force = d.actuator_force[gid_slide]
            pz = 0.5 * (d.geom_xpos[gp][2] + d.geom_xpos[gm][2]) * 1000
            cz = d.qpos[cadr + 2] * 1000
            ncon = sum(1 for k in range(d.ncon)
                       if {d.contact[k].geom1, d.contact[k].geom2} & {gp, gm}
                       and {d.contact[k].geom1, d.contact[k].geom2} & {gc})
            print("%3d  %7.2f  %7.2f  %7.1f  %8.1f  %4d" %
                  (i, slide_mm, force, pz, cz, ncon), flush=True)

    # 抬升段结束再停 2 秒
    print("\n保持 2 秒：")
    for k in range(60):
        sim.cmd(traj[273][:5], 0.018)
        sim.step()
        if k % 20 == 0:
            print("  t=%.1fs  slide %.2fmm  方块z %.1fmm  接触 %d" %
                  (k / 30, d.qpos[sim.qid[5]] * 1000, d.qpos[cadr + 2] * 1000,
                   sum(1 for kk in range(d.ncon)
                       if {d.contact[kk].geom1, d.contact[kk].geom2} & {gp, gm}
                       and {d.contact[kk].geom1, d.contact[kk].geom2} & {gc})))


if __name__ == "__main__":
    main()
