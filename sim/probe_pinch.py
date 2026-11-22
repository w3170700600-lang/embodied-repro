"""精确标定：捏合点相对 site 的偏移、开口宽度 vs 角度。

结论会写进 sim_env.PINCH_OFFSET，供专家控制器和策略都用同一套几何。
"""
import numpy as np
import mujoco

from sort_env import SortEnv

FIXED_MESH = "wrist_roll_follower_so101_v1"
MOVING_MESH = "moving_jaw_so101_v1"


def jaw_verts(m, d, mesh_name):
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
    env = SortEnv()
    env.reset(seed=0)
    m, d = env.model, env.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")]

    # 手指朝下的姿态
    q = np.array([29.4, 29.6, -9.6, 67.7, 12.7, 70.0])
    print(f"{'角':>6}{'site':>10}{'固定爪 z 范围':>18}{'活动爪 z 范围':>18}{'两爪最小间距':>14}")
    for ang in (0, 20, 41.8, 60, 90, 100):
        q[5] = ang
        d.qpos[env.qpos_ids] = np.deg2rad(q)
        mujoco.mj_forward(m, d)
        site = d.site_xpos[sid].copy()
        R = d.site_xmat[sid].reshape(3, 3)
        F = jaw_verts(m, d, FIXED_MESH)
        M = jaw_verts(m, d, MOVING_MESH)
        # 两爪最小间距（在工具轴附近 8cm 内）
        ax = R[:, 0]                        # 手指方向
        def near(V):
            t = (V - site) @ ax
            return V[(t > -0.10) & (t < 0.02)]
        Fn, Mn = near(F), near(M)
        dmin = 999
        if len(Fn) and len(Mn):
            # 只算张开方向上的最近：沿 z 轴（张开轴）
            oz = R[:, 2]
            pf = Fn @ oz
            pm = Mn @ oz
            dmin = abs(np.median(pm) - np.median(pf))
        print(f"{ang:6.1f}{site[2]:10.3f}"
              f"{F[:,2].min():8.3f}~{F[:,2].max():.3f}"
              f"{M[:,2].min():8.3f}~{M[:,2].max():.3f}"
              f"{dmin*1000:12.0f}mm")

    # 捏合点：用 41.8°（夹住 3cm 方块）时两爪在张开轴上的中点，沿手指轴取爪垫中点
    q[5] = 41.8
    d.qpos[env.qpos_ids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)
    site = d.site_xpos[sid].copy()
    R = d.site_xmat[sid].reshape(3, 3)
    ax, oz = R[:, 0], R[:, 2]
    F = jaw_verts(m, d, FIXED_MESH)
    M = jaw_verts(m, d, MOVING_MESH)
    print(f"\nsite {np.round(site,4)}  手指方向 {np.round(ax,3)}  张开方向 {np.round(oz,3)}")

    # 在"两爪之间"的通道里找：沿手指轴切片，每层看两爪的 z 投影间距
    print(f"\n{'沿手指 mm':>10}{'两爪间隙 mm':>12}")
    rows = []
    for t in np.arange(-0.08, 0.021, 0.005):
        base = site + t * ax
        pf = (F - base) @ oz
        pm = (M - base) @ oz
        # 只取离该层前后 5mm 内的点
        sel_f = np.abs((F - base) @ ax) < 0.005
        sel_m = np.abs((M - base) @ ax) < 0.005
        if sel_f.sum() < 5 or sel_m.sum() < 5:
            continue
        gap = np.median(pm[sel_m]) - np.median(pf[sel_f])
        rows.append((t, gap))
        print(f"{t*1000:10.0f}{gap*1000:12.1f}")
    if rows:
        rows = np.array(rows)
        ok = rows[rows[:, 1] > 0.020]      # 间隙够 3cm 的层
        if len(ok):
            t_mid = ok[:, 0].mean()
            print(f"\n可容纳 3cm 方块的手指轴范围: {ok[:,0].min()*1000:.0f} ~ {ok[:,0].max()*1000:.0f} mm"
                  f"  中点 {t_mid*1000:.0f} mm")
            print(f"=> 捏合点 = site + ({t_mid*1000:.0f}mm) * 手指轴")
            print(f"=> PINCH_OFFSET(沿手指轴) = {t_mid:.4f} m")


if __name__ == "__main__":
    main()
