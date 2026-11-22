"""调试：逐帧看方块与两爪的接触情况，找出哪几帧是"两爪同时夹住"。"""
import mujoco
import numpy as np

from sim_env import SO101Sim

traj = np.load("out/replay_ep12_q.npy").astype(float)
env = SO101Sim()
env.reset(q_deg=traj[0], cube_xyz=[0.245, -0.195, 0.02])
m, d = env.model, env.data

print("帧   方块z   与固定爪  与活动爪  与桌面")
for i in range(len(traj)):
    env.set_action_deg(traj[i])
    env.step()
    if not (235 <= i <= 285):
        continue
    nf = nm = nt = 0
    for k in range(d.ncon):
        c = d.contact[k]
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
        pair = {n1, n2}
        if "cube" not in "".join(pair):
            continue
        if "gripper" in pair:
            nf += 1
        if "moving_jaw_so101_v1" in pair:
            nm += 1
        if "world" in pair:
            nt += 1
    if i % 3 == 0:
        print(f"{i:3d}  {env.cube_pos()[2]:.3f}   {nf:6d}   {nm:7d}   {nt:4d}")
