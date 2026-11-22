"""找"两爪同时贴住方块"的 slide 值。

判据：方块 8 个顶点分别到固定爪、活动爪的最小距离，同时 < 3mm 才算夹住。
比"两爪网格之间的最小间距"可靠——后者量的常是爪根部，不是爪面。
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

BLOCK_XY = (0.245, -0.195)
traj = np.load("out/replay_ep12_q.npy").astype(float)
sim = SlideSim(SCENES["task"])
m, d = sim.model, sim.data
sim.reset(traj[0][:5], 0.060, [BLOCK_XY[0], BLOCK_XY[1], 0.017])
for i in range(250):
    sim.cmd(traj[i][:5], 0.060)
    sim.step()


def jaw_verts(name):
    mids = {m.geom_dataid[g] for g in range(m.ngeom)
            if name in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "")
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
    P = []
    for g in range(m.ngeom):
        if m.geom_dataid[g] in mids and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
            P.append(m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.vstack(P)


def min_dist(V, pts):
    """pts 每个点到点云 V 的最近距离（分块算，避免内存爆）。"""
    out = []
    for p in pts:
        best = 1e9
        for k in range(0, len(V), 4000):
            chunk = V[k:k + 4000]
            best = min(best, float(np.min(np.linalg.norm(chunk - p, axis=1))))
        out.append(best)
    return np.array(out)


j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
adr = m.jnt_qposadr[j]
c0 = d.qpos[adr:adr + 3].copy()
half = 0.015
corners = np.array([[c0[0] + sx * half, c0[1] + sy * half, c0[2] + sz * half]
                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
print(f"方块中心 {np.round(c0, 4)}")

print(f"\n{'slide':>7}{'到固定爪最小':>14}{'到活动爪最小':>14}   判定")
for s in np.arange(0.0, 0.0601, 0.005):
    d.qpos[sim.qid[5]] = s
    mujoco.mj_forward(m, d)
    F = jaw_verts("gripper")
    M = jaw_verts("moving_jaw")
    df = float(np.min(min_dist(F, corners)))
    dm = float(np.min(min_dist(M, corners)))
    tag = "两爪都贴住" if max(df, dm) < 0.003 else ("只有一侧" if min(df, dm) < 0.003 else "")
    print(f"{s*1000:7.1f}{df*1000:14.1f}{dm*1000:14.1f}   {tag}")
