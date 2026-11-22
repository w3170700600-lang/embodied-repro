"""把"夹住"和"抬起"分开测：在桌面上夹住后停 4 秒，看力能不能维持、方块会不会歪。

如果桌面上夹得住，说明握持本身没问题，问题出在抬升动作；
如果桌面上就撑不住，说明握持几何本身有问题。
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
OPEN, CLOSE = 0.036, 0.018


def quat_to_rp(q):
    w, x, y, z = q
    return (np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))),
            np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))))


def n_force(sim):
    m, d = sim.model, sim.data
    tot = 0.0
    cnt = 0
    for ci in range(d.ncon):
        c = d.contact[ci]
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
        if "cube" not in n1 + n2:
            continue
        f6 = np.zeros(6)
        mujoco.mj_contactForce(m, d, ci, f6)
        tot += abs(f6[0])
        cnt += 1
    return tot, cnt


def run(skip_lift=True, hold_s=4.0):
    sim = SlideSim(SCENES["task"])
    m, d = sim.model, sim.data
    sim.reset(TRAJ[0][:5], OPEN, [0.245, -0.195, 0.017])
    for i in range(232):
        sim.cmd(TRAJ[i][:5], OPEN)
        sim.step()
    arm = TRAJ[231][:5].copy()
    for _ in range(45):                    # 停稳
        sim.cmd(arm, OPEN)
        sim.step()
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    adr = m.jnt_qposadr[j]
    c0 = d.qpos[adr:adr + 3].copy()
    r0, p0 = quat_to_rp(d.qpos[adr + 3:adr + 7])
    print(f"合爪前：方块 {np.round(c0,4)} 翻滚 {r0:.1f}° 俯仰 {p0:.1f}°")
    f0, k0 = n_force(sim)
    print(f"        接触 {k0} 个，法向力合计 {f0:.2f}N")

    for k in range(1, 26):
        sim.cmd(arm, OPEN + (CLOSE - OPEN) * k / 25)
        sim.step()

    tag = "（桌上保持）" if skip_lift else "（边抬边保持）"
    print(f"\n{tag}")
    print(f"{'t(s)':>5}{'方块z':>8}{'翻滚':>7}{'法向力':>8}{'slide':>8}{'接触数':>7}")
    for k in range(int(hold_s * 4) + 1):
        for _ in range(7):
            sim.cmd(arm, CLOSE)
            sim.step()
        cube = d.qpos[adr:adr + 3].copy()
        r, p = quat_to_rp(d.qpos[adr + 3:adr + 7])
        f, cnt = n_force(sim)
        print(f"{k*0.25:5.2f}{cube[2]:8.3f}{r:7.1f}{f:8.2f}"
              f"{d.qpos[sim.qid[5]]*1000:8.1f}{cnt:7d}")
        if skip_lift is False and k == 6:
            print("  —— 开始抬升 ——")
    return sim


if __name__ == "__main__":
    run(skip_lift=True)
