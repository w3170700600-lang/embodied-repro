"""列出末端所有 mesh 的名字、尺寸、世界包围盒，用来认清哪两个才是爪片。"""
import numpy as np
import mujoco

from sort_env import SortEnv


def main():
    env = SortEnv()
    env.reset(seed=0)
    m, d = env.model, env.data
    q = np.array([29.4, 29.6, -9.6, 67.7, 12.7, 70.0])
    d.qpos[env.qpos_ids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    site = d.site_xpos[sid].copy()

    seen = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid)
        adr, num = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = m.mesh_vert[adr:adr + num].copy()
        R = d.geom_xmat[g].reshape(3, 3)
        W = v @ R.T + d.geom_xpos[g]
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        seen[name] = (body, num, W.min(0), W.max(0), np.linalg.norm(W.mean(0) - site))

    print(f"site = {np.round(site,4)}\n")
    print(f"{'mesh':34s}{'body':24s}{'顶点':>7}{'距site':>8}  世界包围盒 (m)")
    for name, (body, num, lo, hi, dist) in sorted(seen.items(), key=lambda kv: kv[1][4]):
        print(f"{name[:33]:34s}{body[:23]:24s}{num:7d}{dist*1000:7.0f}mm  "
              f"x[{lo[0]:.3f},{hi[0]:.3f}] y[{lo[1]:.3f},{hi[1]:.3f}] z[{lo[2]:.3f},{hi[2]:.3f}]")


if __name__ == "__main__":
    main()
