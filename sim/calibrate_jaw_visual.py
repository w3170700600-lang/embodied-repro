# -*- coding: utf-8 -*-
"""标定视觉爪的 hinge 角 ↔ 两爪间隙曲线，反推 slide→角度映射。

方法：逐角度渲染前先纯几何测量（mj_forward，不跑物理）：
  - 动爪 mesh 顶点云（挂在 jaw_visual 上）
  - 固定爪 mesh 顶点云（gripper body 的 wrist_roll_follower）
  - 用 KDTree 求两云最小距离 = 视觉间隙
然后按锚点求解：
  slide=0.016（抓 30mm 方块）→ 间隙约 32mm
  slide=0.060（全开）        → 间隙取曲线上较大值
输出线性系数 k, b（angle = k*slide + b）。

跑法：D:/mujoco-env/Scripts/python.exe calibrate_jaw_visual.py
"""
import numpy as np
import mujoco

SCENE = "so101/_pivot_test.xml"


def min_dist(vm, vf, step=8):
    """两顶点云最小距离（降采样 + 分块 numpy，免 scipy）。"""
    vm = vm[::step]
    vf = vf[::step]
    best = 1e9
    for i in range(0, len(vm), 256):
        blk = vm[i:i + 256]
        d2 = ((blk[:, None, :] - vf[None, :, :]) ** 2).sum(-1)
        best = min(best, float(np.sqrt(d2.min())))
    return best


def mesh_verts(m, d, gid):
    did = m.geom_dataid[gid]
    a = m.mesh_vertadr[did]
    n = m.mesh_vertnum[did]
    v = m.mesh_vert[a:a + n]
    return d.geom_xpos[gid] + v @ d.geom_xmat[gid].reshape(3, 3).T


def main():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)

    # 动爪视觉 geom（jaw_visual body 内）
    g_move = None
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        if bn == "jaw_visual":
            g_move = g
    # 固定爪 geom（wrist_roll_follower mesh，在 gripper body 内）
    g_fixed = None
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        if bn == "gripper" and m.geom_dataid[g] >= 0:
            mn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g])
            if mn == "wrist_roll_follower_so101_v1":
                g_fixed = g
    print("moving geom:", g_move, " fixed geom:", g_fixed)
    assert g_move is not None and g_fixed is not None

    jq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "jaw_visual_hinge")]
    gj = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")]
    d.qpos[gj] = 0.0

    rows = []
    for ang in np.arange(0.0, 1.80, 0.05):
        d.qpos[jq] = ang
        mujoco.mj_forward(m, d)
        vm = mesh_verts(m, d, g_move)
        vf = mesh_verts(m, d, g_fixed)
        # 只取靠近爪尖的前段顶点，避免把根部的两块大件算进去
        gap = min_dist(vm, vf)
        rows.append((float(np.rad2deg(ang)), gap * 1000))
    print("角度(deg)  两爪最小间隙(mm)")
    for a, g in rows:
        print("  %6.1f     %6.1f" % (a, g))

    # 目标锚点
    A = np.array(rows)
    ang, gap = A[:, 0], A[:, 1]
    i_c = int(np.argmin(np.abs(gap - 32.0)))   # 抓 30mm 方块 → 间隙 32mm
    i_o = int(np.argmin(np.abs(gap - 62.0)))   # 全开 → 间隙 62mm
    print("\n锚点: 间隙 %.1fmm -> %.1f°   间隙 %.1fmm -> %.1f°"
          % (gap[i_c], ang[i_c], gap[i_o], ang[i_o]))
    k = np.deg2rad(ang[i_o] - ang[i_c]) / (0.060 - 0.016)
    b = np.deg2rad(ang[i_c]) - k * 0.016
    print("线性映射: angle = %.4f*slide + %.5f  (rad)" % (k, b))
    print("  slide 0.016 -> %.1f°   slide 0.060 -> %.1f°"
          % (np.rad2deg(k * 0.016 + b), np.rad2deg(k * 0.060 + b)))


if __name__ == "__main__":
    main()
