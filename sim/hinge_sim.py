# -*- coding: utf-8 -*-
"""hinge 夹爪版仿真：控制循环 + retarget + 抓取。

夹爪通道是弧度(0~1.745)，不是米。arm 仍是度。
恢复 hinge 后视觉正常（爪片绕轴张开，不飞）。
"""
import numpy as np
import mujoco

TRAJ = "out/replay_ep12_q.npy"
SCENE = "so101/scene_sort_hinge.xml"
BASE_XY = (0.251, -0.201)
OPEN = np.radians(50.0)
CLOSE = np.radians(16.0)
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


class HingeSim:
    def __init__(self, scene=SCENE, cube_joint="block_red_free"):
        self.model = mujoco.MjModel.from_xml_path(scene)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = 1.0 / 300
        self.sub = 10
        self.cube_joint = cube_joint
        self.qid = [self.model.jnt_qposadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM + ("gripper",)]
        self.cid = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                    for n in ARM + ("gripper",)]

    def reset(self, arm_deg, grip_ang, cube_xyz=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qid[:5]] = np.deg2rad(arm_deg)
        self.data.ctrl[self.cid[:5]] = np.deg2rad(arm_deg)
        self.data.qpos[self.qid[5]] = grip_ang
        self.data.ctrl[self.cid[5]] = grip_ang
        if cube_xyz is not None:
            j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.cube_joint)
            a = self.model.jnt_qposadr[j]
            self.data.qpos[a:a + 3] = cube_xyz
            self.data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)

    def cmd(self, arm_deg, grip_ang):
        self.data.ctrl[self.cid[:5]] = np.deg2rad(arm_deg)
        self.data.ctrl[self.cid[5]] = grip_ang
        for _ in range(self.sub):
            mujoco.mj_step(self.model, self.data)

    def cube_z(self):
        j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.cube_joint)
        return float(self.data.qpos[self.model.jnt_qposadr[j] + 2])


def grip_seq(n, close=CLOSE, open_ang=OPEN, close_steps=24, close_from=232):
    """夹爪角时序：张开 -> 合到 close。"""
    return np.array([open_ang if i < close_from else
                     (open_ang + (close - open_ang) * (i - close_from) / close_steps
                      if i < close_from + close_steps else close)
                     for i in range(n)])


def retarget(new_xy, traj_len=316, close=CLOSE, open_ang=OPEN):
    """末端轨迹平移到 new_xy，逐帧 IK 求 arm。返回 (arm_seq, grip_seq, sim_end)。"""
    from ik_tool import ToolIK
    traj = np.load(TRAJ).astype(float)
    gs = grip_seq(traj_len, close, open_ang)
    T0 = len(traj) - 1
    def arm_at(i): return traj[min(i, T0), :5]

    # 1) 标准轨迹 site 序列（用原场景的板中心当夹持点参考）
    sim = HingeSim()
    sim.reset(traj[0][:5], open_ang, [BASE_XY[0], BASE_XY[1], 0.015])
    sid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    sites, rots = [], []
    for i in range(traj_len):
        sim.cmd(arm_at(i), gs[i])
        sites.append(sim.data.site_xpos[sid].copy())
        rots.append(sim.data.site_xmat[sid].reshape(3, 3).copy())

    # 2) 新位置逐帧 IK（gripper 固定张开角）
    sim2 = HingeSim()
    sim2.reset(traj[0][:5], open_ang, [new_xy[0], new_xy[1], 0.015])
    ik = ToolIK(sim2)
    dx, dy = new_xy[0] - BASE_XY[0], new_xy[1] - BASE_XY[1]
    out = np.zeros((traj_len, 5))
    for i in range(traj_len):
        tgt = sites[i] + np.array([dx, dy, 0.0])
        arm, err, _ = ik.solve(tgt, rots[i], arm_at(i), open_ang, max_dev=8.0)
        out[i] = arm
    return out, gs, sim2


if __name__ == "__main__":
    import sys
    x, y = float(sys.argv[1]), float(sys.argv[2])
    arm, gs, sim = retarget((x, y))
    for i, a in enumerate(arm):
        sim.cmd(a, gs[i])
    z1 = sim.cube_z()
    for _ in range(50):
        sim.cmd(arm[-1], CLOSE)
    print("retarget (%s,%s): 抬到 z=%.3f 停后 z=%.3f %s" %
          (x, y, z1, sim.cube_z(), "✓" if sim.cube_z() > 0.04 else "✗"))
