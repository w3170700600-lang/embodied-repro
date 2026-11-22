# -*- coding: utf-8 -*-
"""轨迹重定向：把标定好的示教轨迹平移到新的方块位置。

原理：标准轨迹的末端位置序列已知，整体加上 (dx,dy) 就是新位置的目标轨迹；
逐帧用 IK 求关节角，得到一条"同形态、换了位置"的轨迹。
"""
import numpy as np
import mujoco

from grasp_slide import SlideSim, TRAJ
import auto_grasp_flat as A
from ik_tool import ToolIK

SCENE = "so101/scene_task_grip6.xml"
BASE_XY = (0.251, -0.201)


def slides(n=274, close=0.016, close_steps=24):
    """合爪时序：232 步前张开，接着 close_steps 步线性合到 close。"""
    return np.array([0.060 if i < 232 else
                     (0.060 + (close - 0.060) * (i - 232) / close_steps if i < 232 + close_steps
                      else close)
                     for i in range(n)])


def retarget(new_xy, close=0.016, close_steps=24, traj_len=274):
    """返回 (新轨迹 (traj_len,5), 已推进到末态的 sim)。"""
    traj = np.load(TRAJ).astype(float)
    ss = slides(traj_len, close, close_steps)
    T0 = len(traj) - 1
    def arm_at(i):
        """超过示教长度后，抬升段末尾姿态保持。"""
        return traj[min(i, T0), :5]

    # 1) 标准轨迹的末端(site)位置序列
    sim = SlideSim(SCENE)
    sim.reset(traj[0][:5], 0.060, [BASE_XY[0], BASE_XY[1], 0.017])
    sid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    sites, rots = [], []
    for i in range(traj_len):
        sim.cmd(arm_at(i), ss[i])
        sim.step()
        sites.append(sim.data.site_xpos[sid].copy())
        rots.append(sim.data.site_xmat[sid].reshape(3, 3).copy())
    sim.close() if hasattr(sim, "close") else None

    # 2) 新位置：逐帧 IK
    sim2 = SlideSim(SCENE)
    sim2.reset(traj[0][:5], 0.060, [new_xy[0], new_xy[1], 0.017])
    m, d = sim2.model, sim2.data
    ik = ToolIK(sim2)
    dx, dy = new_xy[0] - BASE_XY[0], new_xy[1] - BASE_XY[1]
    out = np.zeros((traj_len, 5))
    cur = np.rad2deg(d.qpos[sim2.qid[:5]]).copy()
    for i in range(traj_len):
        tgt = sites[i] + np.array([dx, dy, 0.0])
        # 每帧用自己的姿态，否则会被强制成末态朝向
        arm, err, _ = ik.solve(tgt, rots[i], arm_at(i), ss[i], max_dev=8.0)
        out[i] = arm
        cur = arm
        sim2.cmd(arm, ss[i])
        sim2.step()
    return out, sim2


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, required=True)
    ap.add_argument("--y", type=float, required=True)
    ap.add_argument("--save", default="")
    a = ap.parse_args()

    tr, sim = retarget((a.x, a.y))
    m, d = sim.model, sim.data
    ca = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
    print("方块 (%.3f, %.3f)  重定向后 抬到 z=%.3f" % (a.x, a.y, d.qpos[ca + 2]))
    for _ in range(50):
        sim.cmd(tr[-1], 0.016)
        sim.step()
    print("   停 1.7s 后 z=%.3f  %s" % (d.qpos[ca + 2], "✓" if d.qpos[ca + 2] > 0.05 else "✗"))
    if a.save:
        np.save(a.save, tr)
        print("   轨迹已存 %s" % a.save)


if __name__ == "__main__":
    main()
