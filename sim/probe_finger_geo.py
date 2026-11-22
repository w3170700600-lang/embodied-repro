"""量抓取姿态下两爪的真实几何：闭合方向、垂直伸展、内侧表面位置。

为什么必须"真回放"：位置伺服带载有稳态误差，静态摆 qpos 得到的几何和回放不一样。
"""
import numpy as np
import mujoco

from grasp_slide import SlideSim, SCENES

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
CUBE = [0.245, -0.195, 0.017]
OPEN_MM = 36.0
CLOSE_MM = 22.0


def body_mesh_world(sim, body_name):
    m, d = sim.model, sim.data
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != bid:
            continue
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        did = m.geom_dataid[g]
        a, n = m.mesh_vertadr[did], m.mesh_vertnum[did]
        V = m.mesh_vert[a:a + n]
        R = d.geom_xmat[g].reshape(3, 3)
        out.append(V @ R.T + d.geom_xpos[g])
    return np.vstack(out)


def main():
    sim = SlideSim(SCENES["task"])
    m, d = sim.model, sim.data
    sim.reset(TRAJ[0][:5], OPEN_MM / 1000.0, CUBE)
    for i in range(232):
        sim.cmd(TRAJ[i][:5], OPEN_MM / 1000.0)
        sim.step()
    for k in range(1, 26):
        s = OPEN_MM + (CLOSE_MM - OPEN_MM) * k / 25
        sim.cmd(TRAJ[231][:5], s / 1000.0)
        sim.step()
    for _ in range(40):
        sim.cmd(TRAJ[231][:5], CLOSE_MM / 1000.0)
        sim.step()

    # 闭合方向 = slide 关节轴在世界系
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    axis_local = m.jnt_axis[jid]
    n_world = d.xmat[bid].reshape(3, 3) @ axis_local
    n_world /= np.linalg.norm(n_world)

    _j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    cube = d.qpos[m.jnt_qposadr[_j]:m.jnt_qposadr[_j] + 3].copy()
    F = body_mesh_world(sim, "gripper")
    M = body_mesh_world(sim, "moving_jaw_so101_v1")
    print(f"slide 实际 = {d.qpos[sim.qid[5]]*1000:.1f} mm")
    print(f"闭合轴(世界) = {np.round(n_world,3)}")
    print(f"方块中心 = {np.round(cube,4)}   (半边长 15mm, 顶面 z={cube[2]+0.015:.4f})")
    print()
    for tag, V in (("固定爪(含手掌外壳)", F), ("活动爪", M)):
        t = (V - cube) @ n_world          # 沿闭合轴的相对位置
        z = V[:, 2] - cube[2]             # 相对方块中心的垂直位置
        print(f"--- {tag}: {len(V)} 顶点")
        print(f"    沿闭合轴 {t.min()*1000:+7.1f} ~ {t.max()*1000:+7.1f} mm")
        print(f"    垂直方向 {z.min()*1000:+7.1f} ~ {z.max()*1000:+7.1f} mm")
        # 只看方块高度范围内的点（|z|<15mm）—— 也就是能接触侧面的部分
        sel = np.abs(z) < 0.015
        if sel.sum():
            print(f"    |z|<15mm 的点 {sel.sum()} 个，沿闭合轴 {t[sel].min()*1000:+7.1f} ~ {t[sel].max()*1000:+7.1f} mm")
        # 按 5mm 高度分层看最内侧
        print("    分层（相对方块中心）:  z 区间 -> 该层沿闭合轴最内侧位置")
        for lo in range(-20, 20, 5):
            s = (z >= lo / 1000.0) & (z < (lo + 5) / 1000.0)
            if s.sum() < 20:
                continue
            print(f"      z {lo:+3d}~{lo+5:+3d} mm  ({s.sum():5d}点)  "
                  f"闭合轴 {t[s].min()*1000:+7.1f} ~ {t[s].max()*1000:+7.1f} mm")
    print()
    print("接触点（如果有）:")
    for k in range(d.ncon):
        c = d.contact[k]
        pair = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world") + \
               " + " + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world")
        if "cube" not in pair:
            continue
        rel = (c.pos - cube) * 1000
        print(f"  {pair:32s} 相对方块中心 {np.round(rel,1)} mm  法向 {np.round(c.frame[:3],2)}")


if __name__ == "__main__":
    main()
