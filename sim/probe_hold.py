"""找"抬到最高且能停住"的那一帧：回放到第 stop 帧后保持不动 3 秒，看方块是否还在手里。"""
import numpy as np

from sim_env import SO101Sim

traj = np.load("out/replay_ep12_q.npy").astype(float)
for stop in (262, 264, 266, 268, 270, 272, 274, 276, 280):
    e = SO101Sim(scene="so101/scene_task_pad.xml")
    e.reset(q_deg=traj[0], cube_xyz=[0.239, -0.195, 0.017])
    for i in range(stop):
        e.set_action_deg(traj[i])
        e.step()
    z_stop = e.cube_pos()[2]
    for _ in range(90):
        e.set_action_deg(traj[stop - 1])
        e.step()
    z_hold = e.cube_pos()[2]
    tag = "保持" if z_hold > 0.05 else "滑落"
    print(f"停在第 {stop:3d} 帧: 停下时 z={z_stop:.3f}  停 3 秒后 z={z_hold:.3f}  {tag}")
