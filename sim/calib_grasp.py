"""用物理测量夹持区：关重力、钉住方块、扫位置，看合爪会不会被挡。

为什么这么做：夹爪的网格里混着伺服外壳，用"质心"或"站点"推几何都不可靠
（之前的错误就是这么来的）。改成让物理说话——方块在爪口里合不拢，就是夹到了。
"""
import itertools
import sys

import mujoco
import numpy as np

from sort_env import SortEnv

GRIP_CLOSE = 13.0


def find_pose(env, target_xy=(0.245, -0.118), tool_down=True, seed=None):
    """找一个姿态，使 site 落在 target_xy 上方、且手指方向（site +x）朝下。

    手指方向经真机姿态验证是 site 的 **+x**，不是 +z。
    """
    m, d = env.model, env.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    q = np.array(env.get_q_deg() if seed is None else seed, float)
    q[3], q[4] = 75.0, -10.0
    q[5] = 70.0
    lo = np.rad2deg(m.jnt_range[:5, 0])
    hi = np.rad2deg(m.jnt_range[:5, 1])
    tgt = np.array([target_xy[0], target_xy[1], 0.00])
    down = np.array([0.0, 0.0, -1.0]) if tool_down else np.array([0.0, 0.0, 1.0])

    for it in range(300):
        d.qpos[env.qpos_ids] = np.deg2rad(q)
        mujoco.mj_forward(m, d)
        pos = d.site_xpos[sid].copy()
        R = d.site_xmat[sid].reshape(3, 3)
        e_pos = tgt - pos
        e_ax = np.cross(R[:, 0], down) * 0.05
        err = np.concatenate([e_pos, e_ax])
        if np.linalg.norm(e_pos) < 0.0015 and np.linalg.norm(e_ax) < 0.002:
            break
        Jp = np.zeros((3, m.nv))
        Jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, Jp, Jr, sid)
        J = np.vstack([Jp[:, :5], Jr[:, :5]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
        mx = np.abs(dq).max()
        if mx > 0.2:
            dq *= 0.2 / mx
        q[:5] = np.clip(np.rad2deg(np.deg2rad(q[:5]) + dq), lo, hi)
    return q, float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_ax))


def probe(env, cube_xyz, q_base, close_deg=0.0, settle=40):
    """方块钉在 cube_xyz，张开→合到 close_deg，返回实际合到的角度。

    注意两点（都踩过）：
    - 不能把夹爪的 qpos 钉住，否则读回来的是自己写进去的值；必须让执行器驱动。
    - close_deg 要取 0：13° 的开口正好约等于 3cm 方块，用 13° 测不出被挡。
    """
    m, d = env.model, env.data
    env.reset(seed=0)
    m.opt.gravity[:] = 0
    qadr = env.cube_qadr

    def hold_cube():
        d.qpos[qadr:qadr + 3] = cube_xyz
        d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
        d.qvel[qadr:qadr + 6] = 0

    # 先把手臂摆到基准姿态（直接写 qpos + ctrl，避免限幅慢慢爬）
    q = np.array(q_base, float)
    q[5] = 70.0
    d.qpos[env.qpos_ids] = np.deg2rad(q)
    d.ctrl[env.act_ids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)
    hold_cube()
    for _ in range(settle):
        mujoco.mj_step(m, d)
        hold_cube()

    # 合爪：只改夹爪的执行器目标
    q[5] = close_deg
    d.ctrl[env.act_ids] = np.deg2rad(q)
    for _ in range(settle):
        mujoco.mj_step(m, d)
        hold_cube()
    return float(env.get_q_deg()[5])


def main():
    env = SortEnv()
    env.reset(seed=0)
    m, d = env.model, env.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

    # 红块的所有 geom（用于统计接触）
    env.cube_geoms = set()
    for g in range(m.ngeom):
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if bn.startswith("block_red"):
            env.cube_geoms.add(g)
    env.cube_qadr = env.qadr["red"]
    print(f"红块 geom: {sorted(env.cube_geoms)}")

    q, ep, ea = find_pose(env)
    d.qpos[env.qpos_ids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)
    site = d.site_xpos[sid].copy()
    R = d.site_xmat[sid].reshape(3, 3)
    print(f"IK: 位置残差 {ep*1000:.1f}mm 轴残差 {ea:.3f}")
    print(f"关节 {np.round(q,1)}")
    print(f"site {np.round(site,4)}  +x(手指) {np.round(R[:,0],3)}  +z(张开) {np.round(R[:,2],3)}")

    # 合拢时的基线：空合爪角度
    base_ang = probe(env, site + np.array([0.0, 0.0, 0.30]), q)
    print(f"空合爪（方块在 30cm 外）-> {base_ang:.1f}°   （越大说明被挡）\n")
    # 顺手量一下 3cm 方块被夹住时会停在几度
    for dz in (-0.03, 0.0, 0.03):
        for bb in (-0.02, 0.0, 0.02):
            p = site + np.array([0.0, 0.0, 0.03]) + dz * R[:, 0] + bb * R[:, 2]
            if p[2] < 0.02:
                continue
            ang = probe(env, p, q)
            print(f"  试放 {dz*1000:+.0f}(手指) {bb*1000:+.0f}(张开) -> {ang:5.1f}°")
    print()

    # 粗扫：站点坐标系 a(沿手指 +x) × b(沿张开 +z) × c(沿 +y)
    mode = sys.argv[1] if len(sys.argv) > 1 else "coarse"
    if mode == "coarse":
        A = np.arange(-0.06, 0.081, 0.010)
        B = np.arange(-0.040, 0.041, 0.010)
        C = np.arange(-0.020, 0.021, 0.010)
    else:
        A = np.arange(-0.03, 0.031, 0.005)
        B = np.arange(-0.02, 0.021, 0.005)
        C = np.arange(-0.010, 0.011, 0.005)

    hits = []
    tot = len(A) * len(B) * len(C)
    print(f"扫描 {len(A)}×{len(B)}×{len(C)} = {tot} 个位置 ...")
    for i, (a, b, c) in enumerate(itertools.product(A, B, C)):
        p = site + a * R[:, 0] + c * R[:, 1] + b * R[:, 2]
        if p[2] < 0.02:      # 别埋进桌子里
            continue
        ang = probe(env, p, q)
        if ang > 6.0:
            hits.append((a, b, c, ang, 0))
        if (i + 1) % 200 == 0:
            print(f"  ...{i+1}/{tot}  命中 {len(hits)}", flush=True)

    print(f"\n命中 {len(hits)} 个：")
    print(f"{'a(手指)':>9}{'b(张开)':>9}{'c(侧向)':>9}{'合爪角':>8}{'接触':>6}")
    for a, b, c, ang, ncon in sorted(hits, key=lambda r: -r[3]):
        print(f"{a*1000:9.0f}{b*1000:9.0f}{c*1000:9.0f}{ang:8.1f}{ncon:6d}")


if __name__ == "__main__":
    main()
