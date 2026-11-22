"""用真机抓取姿态做基准：看真实的爪口朝向、两爪位置、方块应该在哪。"""
import numpy as np
import mujoco

from sort_env import SortEnv

FIXED_MESH = "wrist_roll_follower_so101_v1"
MOVING_MESH = "moving_jaw_so101_v1"


def jaw_polytope(m, d, mesh_name):
    mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
    for g in range(m.ngeom):
        if m.geom_dataid[g] != mid:
            continue
        adr, num = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = m.mesh_vert[adr:adr + num].copy()
        R = d.geom_xmat[g].reshape(3, 3)
        return v @ R.T + d.geom_xpos[g]
    return np.zeros((0, 3))


def main():
    traj = np.load("out/replay_ep12_q.npy").astype(float)
    # 真机合爪时刻（之前分析：帧 210~225 之间合上）
    for idx in (200, 215, 225):
        q = traj[idx]
        env = SortEnv()
        env.reset(seed=0)
        env.data.qpos[env.qpos_ids] = np.deg2rad(q)
        mujoco.mj_forward(env.model, env.data)
        m, d = env.model, env.data
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        site = d.site_xpos[sid].copy()
        sR = d.site_xmat[sid].reshape(3, 3)
        F = jaw_polytope(m, d, FIXED_MESH)
        M = jaw_polytope(m, d, MOVING_MESH)

        print(f"=== 帧 {idx}  关节 {np.round(q,1)}")
        print(f"  site        {np.round(site,4)}")
        print(f"  site +z(轴) {np.round(sR[:,2],3)}   +x {np.round(sR[:,0],3)}   +y {np.round(sR[:,1],3)}")
        print(f"  固定爪质心  {np.round(F.mean(0),4)}")
        print(f"  活动爪质心  {np.round(M.mean(0),4)}")
        # 沿三个方向看两爪质心差
        dc = M.mean(0) - F.mean(0)
        print(f"  两爪质心差  {np.round(dc,4)} (|d|={np.linalg.norm(dc)*1000:.1f}mm)")
        for i, nm in enumerate("xyz"):
            print(f"    沿{nm}: {dc[i]*1000:6.1f}mm", end="")
        print()
        # 与 site 的偏移
        print(f"  两爪中点    {np.round((F.mean(0)+M.mean(0))/2,4)}"
              f"  中点-site {np.round((F.mean(0)+M.mean(0))/2-site,4)}")
        print()


if __name__ == "__main__":
    main()
