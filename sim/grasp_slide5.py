"""夹住之后竖直抬起（手腕角度不动），看能不能带走。

依据：probe_grip_only 显示——在桌面上夹住后法向力稳定在 14 N、方块不歪，
说明握持本身没问题。示教的抬升段手腕在转，很可能是"转动把方块扭出去"。
所以这里把抬起改成：腕部 3 个关节角度冻结，只让末端竖直上移，带稳态误差补偿。
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
OPEN, CLOSE = 0.036, 0.018


def quat_rp(q):
    w, x, y, z = q
    return (np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))))


def normal_force(sim):
    m, d = sim.model, sim.data
    tot = 0.0
    for ci in range(d.ncon):
        c = d.contact[ci]
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
        if "cube" not in n1 + n2:
            continue
        f6 = np.zeros(6)
        mujoco.mj_contactForce(m, d, ci, f6)
        tot += abs(f6[0])
    return tot


def site_of(sim):
    sid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    return sim.data.site_xpos[sid].copy()


def move_site(sim, dp, arm, slide, rounds=6, tol=0.0015):
    """把末端按 dp 平移，腕部角度冻结（只动前 3 个关节），带稳态补偿。"""
    m, d = sim.model, sim.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    target = site_of(sim) + np.asarray(dp, float)
    arm = np.array(arm, float, copy=True)
    wrist = arm[3:5].copy()
    for _ in range(rounds):
        for _ in range(80):
            d.qpos[sim.qid[:5]] = np.deg2rad(arm)
            mujoco.mj_forward(m, d)
            err = target - d.site_xpos[sid]
            if np.linalg.norm(err) < 0.0006:
                break
            J = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, J, None, sid)
            J3 = J[:, :3]
            dq = J3.T @ np.linalg.solve(J3 @ J3.T + 2e-4 * np.eye(3), err)
            mx = np.abs(dq).max()
            if mx > 0.03:
                dq *= 0.03 / mx
            arm[:3] = arm[:3] + np.rad2deg(dq)
            arm[3:5] = wrist
        for _ in range(30):
            sim.cmd(arm, slide)
            sim.step()
        err = target - site_of(sim)
        if np.linalg.norm(err) < tol:
            break
        target = target + err
    return sim.state()[0]


def run(lift=0.10, hold_s=3.0, steps=10, verbose=True, scene=None):
    sim = SlideSim(scene or SCENES["task"])
    m, d = sim.model, sim.data
    sim.reset(TRAJ[0][:5], OPEN, [0.245, -0.195, 0.017])
    z0 = sim.cube_z()
    for i in range(232):
        sim.cmd(TRAJ[i][:5], OPEN)
        sim.step()
    arm = TRAJ[231][:5].copy()
    for _ in range(45):
        sim.cmd(arm, OPEN)
        sim.step()
    for k in range(1, 26):
        sim.cmd(arm, OPEN + (CLOSE - OPEN) * k / 25)
        sim.step()
    for _ in range(40):
        sim.cmd(arm, CLOSE)
        sim.step()
    f_before = normal_force(sim)

    # 竖直抬起：分 steps 段，每段后停一下
    trace = []
    for k in range(1, steps + 1):
        arm = move_site(sim, np.array([0, 0, lift / steps]), arm, CLOSE, rounds=3)
        for _ in range(10):
            sim.cmd(arm, CLOSE)
            sim.step()
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        adr = m.jnt_qposadr[j]
        trace.append((k * lift / steps, d.qpos[adr + 2], quat_rp(d.qpos[adr + 3:adr + 7]),
                      normal_force(sim)))
    for _ in range(int(hold_s * 30)):
        sim.cmd(arm, CLOSE)
        sim.step()
    z_hold = sim.cube_z()
    if verbose:
        print(f"抬起前法向力 {f_before:.1f}N")
        for h, z, r, f in trace:
            print(f"  抬 {h*1000:3.0f}mm -> 方块 z={z:.3f} 翻滚 {r:+5.1f}°  法向力 {f:5.1f}N")
        print(f"停 {hold_s:.0f}s 后 z={z_hold:.3f}  峰值 {(max(t[1] for t in trace)-z0)*1000:+.0f}mm  "
              + ("✓ 抓住了" if z_hold > 0.05 else "✗ 滑落"))
    return z_hold


if __name__ == "__main__":
    print("== 手腕冻结、竖直抬起 ==")
    run(lift=0.10)
