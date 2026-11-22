"""合爪前先往下沉，让爪垫咬住方块中部而不是顶部。

依据：示教里两爪的接触点在 z=0.028，而方块中心在 0.015、顶面 0.030 —— 只夹住最上面 3mm，
方块等于被"夹着边"吊起来，一动就翻下去。下沉 1cm 左右应该能咬住中部。
下沉用闭环（量实测 site 再修目标），因为位置伺服带载有稳态误差。
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)


def site_of(sim):
    sid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    return sim.data.site_xpos[sid].copy()


def descend(sim, dz, arm, slide, rounds=6, tol=0.0015):
    """把 site 往下挪 dz（米），带稳态误差补偿。"""
    m, d = sim.model, sim.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    target = site_of(sim) - np.array([0, 0, dz])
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
            if mx > 0.05:
                dq *= 0.05 / mx
            arm = arm + np.rad2deg(dq)
        for _ in range(35):
            sim.cmd(arm, slide)
            sim.step()
        err = target - site_of(sim)
        if np.linalg.norm(err) < tol:
            break
        target = target + err
    return sim.state()[0]


def run(dz, open_mm=36.0, close_mm=18.0, settle_s=1.0, hold_s=3.0):
    sim = SlideSim(SCENES["task"])
    op, cl = open_mm / 1000.0, close_mm / 1000.0
    sim.reset(TRAJ[0][:5], op, [0.245, -0.195, 0.017])
    z0 = sim.cube_z()
    peak = z0

    def hold(arm, slide, secs):
        nonlocal peak
        for _ in range(int(secs * 30)):
            sim.cmd(arm, slide)
            sim.step()
            peak = max(peak, sim.cube_z())

    for i in range(232):
        sim.cmd(TRAJ[i][:5], op)
        sim.step()
        peak = max(peak, sim.cube_z())
    arm = TRAJ[231][:5].copy()
    hold(arm, op, settle_s)
    z_pre = sim.cube_z()

    if dz > 0:
        arm = descend(sim, dz, arm, op)
    z_down = sim.cube_z()

    for k in range(1, 26):
        hold(arm, op + (cl - op) * k / 25, 1 / 30)
    s_closed = float(sim.data.qpos[sim.qid[5]])
    hold(arm, cl, settle_s)

    for i in range(256, 280):
        sim.cmd(TRAJ[i][:5], cl)
        sim.step()
        peak = max(peak, sim.cube_z())
    hold(TRAJ[279][:5], cl, hold_s)
    z_hold = sim.cube_z()
    tag = "✓ 抓住" if z_hold > 0.05 else "✗ 滑落"
    print(f"  下沉 {dz*1000:4.0f}mm: 下沉前 z={z_pre:.3f} 下沉后 z={z_down:.3f} "
          f"合爪实到 {s_closed*1000:4.1f}mm 峰值 {(peak-z0)*1000:+5.0f}mm "
          f"停 {hold_s:.0f}s 后 z={z_hold:.3f}  {tag}")
    return z_hold


if __name__ == "__main__":
    print("下沉量对夹持稳定性的影响（合爪 18mm）")
    for dz in (0.0, 0.005, 0.010, 0.014, 0.018):
        run(dz)
