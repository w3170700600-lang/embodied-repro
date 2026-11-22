"""干净版夹持区扫描：时序正确（执行器收敛约 110 子步），只在站点局部坐标里扫。

之前几轮测量都被同一个坑带偏：用裸 mj_step 跑 40 次，夹爪只走了 1/3 行程，
读到的角度（44° / 41.8°）全是"还在路上"的中间值。这里统一用 env.step（10 子步/次）。
"""
import itertools

import mujoco
import numpy as np

from sort_env import SortEnv

Q = np.array([29.4, 29.6, -9.6, 67.7, 12.7, 75.0])
CLOSE = 0.0        # 完全合死，被方块挡住才停


def verts(m, d, mesh):
    mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, mesh)
    for g in range(m.ngeom):
        if m.geom_dataid[g] != mid:
            continue
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = m.mesh_vert[a:a + n].copy()
        return v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    return np.zeros((0, 3))


def main():
    env = SortEnv()
    env.reset(seed=0)
    m, d = env.model, env.data
    m.opt.gravity[:] = 0                      # 方块悬空，只看几何
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    qadr = env.qadr["red"]

    d.qpos[env.qpos_ids] = np.deg2rad(Q)
    mujoco.mj_forward(m, d)
    site = d.site_xpos[sid].copy()
    R = d.site_xmat[sid].reshape(3, 3)
    print(f"姿态 {Q}")
    print(f"site {np.round(site,4)}")
    print(f"  +x {np.round(R[:,0],2)} (手指)  +y {np.round(R[:,1],2)}  +z {np.round(R[:,2],2)}")

    def squeeze(cube_xyz):
        q = Q.copy()
        q[5] = 75.0
        env.set_action_deg(q, clamp=False)
        d.qpos[env.qpos_ids] = np.deg2rad(q)
        mujoco.mj_forward(m, d)

        def pin():
            d.qpos[qadr:qadr + 3] = cube_xyz
            d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
            d.qvel[qadr:qadr + 6] = 0
        pin()
        for _ in range(14):                  # 张开并稳定
            env.step()
            pin()
        q[5] = CLOSE
        env.set_action_deg(q, clamp=False)
        for _ in range(24):                  # 合爪，足够收敛（24×10=240 子步）
            env.step()
            pin()
        return float(env.get_q_deg()[5])

    base = squeeze(site + np.array([0, 0, 0.6]))
    print(f"\n空合爪 -> {base:.1f}°（这是基线，明显大于它的才叫被挡住）\n")

    A = np.arange(-0.08, 0.061, 0.010)
    B = np.arange(-0.05, 0.051, 0.010)
    C = np.arange(-0.05, 0.051, 0.010)
    hits = []
    for a in A:
        print(f"--- a = {a*1000:+.0f} mm（沿手指轴）")
        print(f"{'b\\c':>6}" + "".join(f"{c*1000:>6.0f}" for c in C))
        for b in B:
            row = ""
            for c in C:
                p = site + a * R[:, 0] + b * R[:, 1] + c * R[:, 2]
                ang = squeeze(p)
                if ang > base + 8:
                    row += f"{ang:6.0f}"
                    hits.append((a, b, c, ang))
                else:
                    row += "     ."
            print(f"{b*1000:>6.0f}{row}")
        print()

    print(f"命中 {len(hits)} 个")
    if hits:
        H = np.array(hits)
        print(f"  合爪角 {H[:,3].min():.0f} ~ {H[:,3].max():.0f}°")
        for i, ax in enumerate("abc"):
            print(f"  {ax}: {H[:,i].min()*1000:+.0f} ~ {H[:,i].max()*1000:+.0f} mm"
                  f"  中位 {np.median(H[:,i])*1000:+.0f}")
        top = H[H[:, 3] >= np.percentile(H[:, 3], 85)]
        off = np.median(top[:, :3], axis=0)
        print(f"\n捏合点（site 局部）: [{off[0]*1000:+.0f}, {off[1]*1000:+.0f}, {off[2]*1000:+.0f}] mm")
        np.save("out/pinch_offset_site.npy", off)
    else:
        print("整片区域都夹不到 3cm 方块 —— 这个姿态下爪口根本容不下 30mm")


if __name__ == "__main__":
    main()
