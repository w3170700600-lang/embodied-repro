# -*- coding: utf-8 -*-
"""标定方块该放在哪：把真机轨迹回放一遍，扫一个位置网格，看哪一格能夹起来。

为什么需要这步：URDF/MJCF 里的 `gripperframe` 站点是"参考点"，不是两爪的夹持中心；
直接拿它当方块位置，爪子会把方块推走（实测推了 29mm）。这里用"能不能夹起来"
做物理标定，比推公式可靠。

用法：
    D:/mujoco-env/Scripts/python.exe sweep_grasp.py
"""
import os

import numpy as np

from sim_env import SO101Sim

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def try_grasp(env, traj, cube_xy, verbose=False):
    """回放轨迹，返回方块抬升高度（米）。"""
    env.reset(q_deg=traj[0], cube_xyz=[cube_xy[0], cube_xy[1], 0.02])
    z0 = None
    zmax = -9
    for q in traj:
        env.set_action_deg(q)
        env.step()
        z = env.cube_pos()[2]
        if z0 is None:
            z0 = z
        zmax = max(zmax, z)
    # 同时看方块被推走多少（水平位移），帮助判断偏哪边
    drift = np.linalg.norm(env.cube_pos()[:2] - np.array(cube_xy))
    return zmax - z0, drift


def main():
    traj = np.load(os.path.join(OUT, "replay_ep12_q.npy")).astype(float)
    env = SO101Sim()

    xs = np.arange(0.235, 0.305, 0.010)
    ys = np.arange(-0.215, -0.144, 0.010)
    best = None
    print("   x       y     抬升mm  被推走mm")
    for x in xs:
        for y in ys:
            lift, drift = try_grasp(env, traj, (x, y))
            flag = ""
            if best is None or lift > best[0]:
                best = (lift, x, y, drift)
                flag = "  <- 目前最好"
            print(f" {x:.3f}  {y:+.3f}  {lift*1000:6.1f}  {drift*1000:7.1f}{flag}")

    lift, x, y, drift = best
    print(f"\n最佳：({x:.3f}, {y:.3f})  抬升 {lift*1000:.0f}mm  被推 {drift*1000:.0f}mm")
    np.save(os.path.join(OUT, "cube_xy_calib.npy"), np.array([x, y]))
    env.close()


if __name__ == "__main__":
    main()
