"""先停稳再合爪、合完再停稳再抬。

之前是"边动边合、边合边抬"，手臂的伺服稳态误差会让手腕持续微动，
抓住的方块被一起拖着走。这里把动作拆成"到位→停 1 秒→合爪→停 1 秒→抬起"。
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)


def run(open_mm=36.0, close_mm=20.0, settle_s=1.5, close_frames=25,
        lift_from=256, lift_to=280, hold_s=3.0, verbose=True, mu=None, condim=4):
    sim = SlideSim(SCENES["task"])
    if mu is not None:
        m = sim.model
        for g in range(m.ngeom):
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            if "gripper" in b or "moving_jaw" in b:
                m.geom_friction[g] = [mu, 0.01, 0.0001]
                m.geom_condim[g] = condim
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

    # 1) 接近到合爪前
    for i in range(232):
        sim.cmd(TRAJ[i][:5], op)
        sim.step()
        peak = max(peak, sim.cube_z())
    arm = TRAJ[231][:5]
    hold(arm, op, settle_s)                     # 停稳
    z_before = sim.cube_z()

    # 2) 合爪
    for k in range(1, close_frames + 1):
        hold(arm, op + (cl - op) * k / close_frames, 1 / 30)
    s_closed = float(sim.data.qpos[sim.qid[5]])
    z_closed = sim.cube_z()
    hold(arm, cl, settle_s)                     # 合完停稳
    z_after_settle = sim.cube_z()

    # 3) 抬起（沿用示教的抬升段）
    for i in range(lift_from, min(lift_to, len(TRAJ))):
        sim.cmd(TRAJ[i][:5], cl)
        sim.step()
        peak = max(peak, sim.cube_z())
    z_top = sim.cube_z()

    # 4) 停住看是否还夹着
    hold(TRAJ[min(lift_to, len(TRAJ)) - 1][:5], cl, hold_s)
    z_hold = sim.cube_z()

    if verbose:
        print(f"  开 {open_mm:.0f} 合 {close_mm:.0f}  停稳后 z={z_before:.3f}"
              f"  合爪实到 {s_closed*1000:.1f}mm  合完 z={z_closed:.3f}"
              f"  再停 {settle_s:.1f}s 后 z={z_after_settle:.3f}")
        print(f"  抬到 {z_top:.3f}（峰值 {(peak-z0)*1000:+.0f}mm），再停 {hold_s:.0f}s 后 z={z_hold:.3f}  "
              + ("✓ 抓住了" if z_hold > 0.05 else "✗ 滑落"))
    return peak - z0, z_top, z_hold


if __name__ == "__main__":
    for mu in (1.0, 2.0, 3.0, 5.0):
        print(f"== 爪面摩擦 {mu}（condim 6）==")
        run(close_mm=18.0, mu=mu, condim=6)
