"""找"刚好压住"的合爪量，以及爪面摩擦对保持的影响。

现象：合到 18mm 时爪子会持续往里挤（实测 21.1 → 18.0），方块被一点点蹭下去。
所以合爪目标要贴近"刚好接触"的那个值（约 21mm），只留一点点过盈。
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
OPEN = 0.036


def trial(close, mu=None, hold_s=3.0, verbose=False):
    sim = SlideSim(SCENES["task"])
    m = sim.model
    if mu is not None:
        for g in range(m.ngeom):
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            if "gripper" in b or "moving_jaw" in b:
                m.geom_friction[g] = [mu, 0.005, 0.0001]
                m.geom_condim[g] = 4
    sim.reset(TRAJ[0][:5], OPEN, [0.245, -0.195, 0.017])
    z0 = sim.cube_z()
    peak = z0
    for i in range(266):
        s = OPEN if i < 232 else (OPEN + (close - OPEN) * (i - 232) / 24 if i < 256 else close)
        sim.cmd(TRAJ[i][:5], s)
        sim.step()
        peak = max(peak, sim.cube_z())
    z_stop = sim.cube_z()
    s_now = float(sim.data.qpos[sim.qid[5]])
    for _ in range(int(hold_s * 30)):
        sim.cmd(TRAJ[265][:5], close)
        sim.step()
    z_hold = sim.cube_z()
    if verbose:
        print(f"    合到 {close*1000:.1f}mm -> 实到 {s_now*1000:.1f}mm  "
              f"停时 {z_stop:.3f}  停 {hold_s:.0f}s 后 {z_hold:.3f}")
    return peak - z0, z_stop, z_hold, s_now


print("合爪量(mm)  摩擦   峰值mm  停下   停3s后   结果")
best = None
for close in (0.019, 0.0195, 0.020, 0.0205, 0.021, 0.022):
    for mu in (None, 2.0):
        peak, zs, zh, sn = trial(close, mu)
        tag = "✓ 抓住" if zh > 0.05 else ("抬起但滑落" if peak > 0.04 else "没抓起来")
        print(f"  {close*1000:6.1f}  {('默认' if mu is None else f'{mu:.1f}'):>5}"
              f"{peak*1000:+8.0f}{zs:7.3f}{zh:8.3f}   {tag}")
        if best is None or zh > best[0]:
            best = (zh, close, mu)
print(f"\n最好：合 {best[1]*1000:.1f}mm 摩擦 {best[2]} -> 停住后 z={best[0]:.3f}")
