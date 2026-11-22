"""先量出"手指捏合线"相对方块中心偏了多少，按这个偏差平移再夹。

物理判断：接触点在方块中心**上方**约 14mm（捏合线在方块顶面），等于捏着上棱——
夹持力的作用点在重心之上，物件会被力矩翻出去。这也是为什么把摩擦拉到 5 都没用。
所以必须先把爪子相对方块往下挪 1.4cm，让接触落在重心附近。
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
READY = 231            # 合爪前的那一帧
OPEN, CLOSE = 0.036, 0.018


def verts(sim, name):
    m, d = sim.model, sim.data
    mids = {m.geom_dataid[g] for g in range(m.ngeom)
            if name in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "")
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
    P = []
    for g in range(m.ngeom):
        if m.geom_dataid[g] in mids and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
            P.append(m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.vstack(P)


def near_pt(V, c, thresh=0.020):
    """取离方块中心最近的一小片点（限制在方块高度范围内）。"""
    band = V[(V[:, 2] > c[2] - thresh) & (V[:, 2] < c[2] + thresh)]
    if len(band) == 0:
        band = V
    dd = np.linalg.norm(band - c, axis=1)
    k = np.argsort(dd)[:40]
    return band[k].mean(0)


def site_of(sim):
    sid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    return sim.data.site_xpos[sid].copy()


def shift(sim, delta, arm, slide, rounds=6):
    """把 site 平移 delta（米），带稳态误差补偿。"""
    m, d = sim.model, sim.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    target = site_of(sim) + np.asarray(delta, float)
    arm = np.array(arm, float, copy=True)
    for _ in range(rounds):
        for _ in range(60):
            d.qpos[sim.qid[:5]] = np.deg2rad(arm)
            mujoco.mj_forward(m, d)
            err = target - d.site_xpos[sid]
            if np.linalg.norm(err) < 0.0006:
                break
            J = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, J, None, sid)
            J3 = J[:, :5]
            dq = J3.T @ np.linalg.solve(J3 @ J3.T + 2e-4 * np.eye(3), err)
            mx = np.abs(dq).max()
            if mx > 0.03:
                dq *= 0.03 / mx
            arm = arm + np.rad2deg(dq)
        for _ in range(30):
            sim.cmd(arm, slide)
            sim.step()
        err = target - site_of(env_site := sim)
        if np.linalg.norm(err) < 0.0012:
            break
        target = target + err
    return sim.state()[0]


def run(shift_xyz=(0, 0, 0), close=CLOSE, hold_s=3.0, verbose=True):
    sim = SlideSim(SCENES["task"])
    sim.reset(TRAJ[0][:5], OPEN, [0.245, -0.195, 0.017])
    z0 = sim.cube_z()
    peak = z0

    def hold(arm, slide, secs):
        nonlocal peak
        for _ in range(int(secs * 30)):
            sim.cmd(arm, slide)
            sim.step()
            peak = max(peak, sim.cube_z())

    for i in range(READY + 1):
        sim.cmd(TRAJ[i][:5], OPEN)
        sim.step()
        peak = max(peak, sim.cube_z())
    arm = TRAJ[READY][:5].copy()
    hold(arm, OPEN, 0.8)

    if np.any(shift_xyz):
        arm = shift(sim, shift_xyz, arm, OPEN)
    z_shift = sim.cube_z()

    for k in range(1, 26):
        hold(arm, OPEN + (close - OPEN) * k / 25, 1 / 30)
    s_closed = float(sim.data.qpos[sim.qid[5]])
    hold(arm, close, 1.0)

    for i in range(256, 280):
        sim.cmd(TRAJ[i][:5], close)
        sim.step()
        peak = max(peak, sim.cube_z())
    hold(TRAJ[279][:5], close, hold_s)
    z_hold = sim.cube_z()
    if verbose:
        print(f"  平移 {np.round(np.array(shift_xyz)*1000,0)}mm -> 平移后 z={z_shift:.3f} "
              f"合爪实到 {s_closed*1000:5.1f}mm 峰值 {(peak-z0)*1000:+5.0f}mm "
              f"停 {hold_s:.0f}s 后 z={z_hold:.3f}  "
              + ("✓ 抓住" if z_hold > 0.05 else "✗ 滑落"))
    return z_hold


def measure():
    """量出捏合线相对方块中心的偏差。"""
    sim = SlideSim(SCENES["task"])
    sim.reset(TRAJ[0][:5], OPEN, [0.245, -0.195, 0.017])
    for i in range(READY + 1):
        sim.cmd(TRAJ[i][:5], OPEN)
        sim.step()
    j = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    c = sim.data.qpos[sim.model.jnt_qposadr[j]:sim.model.jnt_qposadr[j] + 3].copy()
    A = near_pt(verts(sim, "gripper"), c)
    B = near_pt(verts(sim, "moving_jaw"), c)
    mid = (A + B) / 2
    d = c - mid
    print(f"方块中心 {np.round(c, 4)}")
    print(f"两爪最近点 固定 {np.round(A, 4)}  活动 {np.round(B, 4)}")
    print(f"捏合中点 {np.round(mid, 4)}")
    print(f"偏差（方块 - 捏合中点）= {np.round(d*1000, 1)} mm")
    return d


if __name__ == "__main__":
    print("== 量偏差 ==")
    d = measure()
    print("\n== 按偏差平移后再夹 ==")
    run(shift_xyz=tuple(d))
    print("\n== 对照：不补偏差 ==")
    run(shift_xyz=(0, 0, 0))
