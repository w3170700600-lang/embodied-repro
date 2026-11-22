"""用接触点精确定位捏合点：让方块卡在两爪之间，看它到底和爪子碰在哪。

命中位置先用 calib_grasp 扫出来的区域（站点沿手指轴 -60~-30mm），
然后把接触点取中点、换算到 site 局部坐标系，得到 PINCH_OFFSET。
"""
import numpy as np
import mujoco

from sort_env import SortEnv

Q = np.array([29.4, 29.6, -9.6, 67.7, 12.7, 70.0])


def squeeze(env, cube_xyz, close_deg=0.0, settle=40):
    """方块钉住，合爪，返回 (合到角度, 每个接触点的世界位置, 每个接触的法向)。"""
    m, d = env.model, env.data
    env.reset(seed=0)
    m.opt.gravity[:] = 0
    qadr = env.qadr["red"]

    def pin():
        d.qpos[qadr:qadr + 3] = cube_xyz
        d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
        d.qvel[qadr:qadr + 6] = 0

    q = Q.copy()
    d.qpos[env.qpos_ids] = np.deg2rad(q)
    d.ctrl[env.act_ids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)
    pin()
    for _ in range(settle):
        mujoco.mj_step(m, d)
        pin()

    q[5] = close_deg
    d.ctrl[env.act_ids] = np.deg2rad(q)
    for _ in range(settle):
        mujoco.mj_step(m, d)
        pin()

    cid = {g for g in range(m.ngeom)
           if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").startswith("block_red")}
    pts, nrm = [], []
    for k in range(d.ncon):
        c = d.contact[k]
        if c.geom1 in cid or c.geom2 in cid:
            pts.append(c.pos.copy())
            nrm.append(c.frame[:3].copy())
    return float(env.get_q_deg()[5]), np.array(pts), np.array(nrm)


def main():
    env = SortEnv()
    env.reset(seed=0)
    m, d = env.model, env.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

    d.qpos[env.qpos_ids] = np.deg2rad(Q)
    mujoco.mj_forward(m, d)
    site = d.site_xpos[sid].copy()
    R = d.site_xmat[sid].reshape(3, 3)
    print(f"姿态 {Q}")
    print(f"site {np.round(site,4)}")
    print(f"  +x {np.round(R[:,0],3)} +y {np.round(R[:,1],3)} +z {np.round(R[:,2],3)}\n")

    best = None
    for a in np.arange(-0.065, -0.025, 0.005):
        for b in (-0.02, 0.0, 0.02):
            p = site + a * R[:, 0] + b * R[:, 2]
            if p[2] < 0.018:
                continue
            ang, pts, nrm = squeeze(env, p)
            if ang > 30 and len(pts) >= 2:
                mid = pts.mean(0)
                off = R.T @ (mid - site)
                print(f"a={a*1000:+.0f} b={b*1000:+.0f}mm  合爪{ang:5.1f}°  接触{len(pts)}个"
                      f"  接触中点 {np.round(mid,4)}  site局部偏移 {np.round(off,4)}")
                if best is None or ang > best[0]:
                    best = (ang, off, mid, a, b)

    if best:
        ang, off, mid, a, b = best
        print(f"\n最佳: a={a*1000:+.0f}mm b={b*1000:+.0f}mm  合爪 {ang:.1f}°")
        print(f"捏合点 = site + R@[{off[0]*1000:+.1f}, {off[1]*1000:+.1f}, {off[2]*1000:+.1f}]mm")
        print(f"世界坐标 {np.round(mid,4)}   （桌面 z=0）")
        np.save("out/pinch_offset_site.npy", off)
        print("已存 out/pinch_offset_site.npy")
    else:
        print("没有找到能夹住的点")


if __name__ == "__main__":
    main()
