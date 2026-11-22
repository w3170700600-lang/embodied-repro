"""诊断平动夹爪：关节有没有动、爪口实际张多宽、方块相对爪口在哪。"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

traj = np.load("out/replay_ep12_q.npy").astype(float)
sim = SlideSim(SCENES["task"])
m, d = sim.model, sim.data
sim.reset(traj[0][:5], 0.060, [0.245, -0.195, 0.017])
jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
print(f"slide 关节 range={np.round(m.jnt_range[jid], 4)}  "
      f"actuator ctrlrange={np.round(m.actuator_ctrlrange[5], 4)}")


def jaw_verts(body_name):
    mid_ids = set()
    for g in range(m.ngeom):
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if body_name in bn and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid_ids.add(m.geom_dataid[g])
    pts = []
    for g in range(m.ngeom):
        if m.geom_dataid[g] not in mid_ids or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
        v = m.mesh_vert[a:a + n]
        pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.vstack(pts) if pts else np.zeros((0, 3))


print("\n 帧  slide指令 slide实际  方块z   与固定爪最近  与活动爪最近")
for i in range(0, 290):
    s = 0.060 if i < 232 else (0.060 + (0.029 - 0.060) * (i - 232) / 24 if i < 256 else 0.029)
    sim.cmd(traj[i][:5], s)
    sim.step()
    if i % 25 == 0 or i in (232, 240, 250, 256, 260, 266, 274):
        cube = np.array([d.qpos[m.jnt_qposadr[mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")] + k] for k in range(3)])
        F = jaw_verts("gripper")
        M = jaw_verts("moving_jaw")
        df = np.min(np.linalg.norm(F - cube, axis=1)) if len(F) else np.nan
        dm = np.min(np.linalg.norm(M - cube, axis=1)) if len(M) else np.nan
        print(f"{i:4d}  {s*1000:7.1f}  {d.qpos[sim.qid[5]]*1000:7.1f}  "
              f"{cube[2]:.3f}   {df*1000:8.1f}mm  {dm*1000:8.1f}mm")
