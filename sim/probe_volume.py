"""大范围体积扫描：腕部姿态固定，把方块摆到各处以"合到 0° 停在哪"为探针，
找出爪口真正的位置。

判据：命令合到 0°，若实际停在 >8°，说明方块挡在爪口里。
"""
import itertools

import mujoco
import numpy as np

from sort_env import SortEnv
from calib_pick2 import ik_pinch, OPEN, drive

PROBE_CLOSE = 0.0
WRIST = (70.0, 0.0)


def setup(env):
    """把手臂送到方块上方 6cm，腕部固定。"""
    blk = env.block_pos("red").copy()
    seed = np.array([0, 0, 0, WRIST[0], WRIST[1], OPEN])
    q, _ = ik_pinch(env, np.array([blk[0], blk[1], blk[2] + 0.06]), seed)
    q[3], q[4], q[5] = WRIST[0], WRIST[1], OPEN
    drive(env, q, ticks=80)
    return q


def main():
    env = SortEnv()
    env.reset(seed=0)
    m, d = env.model, env.data
    blk = env.block_pos("red").copy()
    q_hold = setup(env)
    site = env.data.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")].copy()
    print(f"到位 q={np.round(q_hold,1)}  site={np.round(site,4)}")
    print(f"方块 {np.round(blk,4)}\n")

    m.opt.gravity[:] = 0
    qadr = env.qadr["red"]

    def probe(p):
        env.set_action_deg(q_hold, clamp=False)
        d.qpos[env.qpos_ids] = np.deg2rad(q_hold)
        mujoco.mj_forward(m, d)

        def pin():
            d.qpos[qadr:qadr + 3] = p
            d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
            d.qvel[qadr:qadr + 6] = 0
        pin()
        q = q_hold.copy()
        q[5] = OPEN
        env.set_action_deg(q, clamp=False)
        for _ in range(14):
            env.step()
            pin()
        q[5] = PROBE_CLOSE
        env.set_action_deg(q, clamp=False)
        for _ in range(24):
            env.step()
            pin()
        return float(env.get_q_deg()[5])

    base = probe(site + np.array([0, 0, 0.6]))
    print(f"空探针基线 {base:.1f}°\n")

    XS = np.arange(site[0] - 0.08, site[0] + 0.081, 0.020)
    YS = np.arange(site[1] - 0.08, site[1] + 0.081, 0.020)
    ZS = (0.010, 0.030, 0.050, 0.070, 0.090)

    hits = []
    for z in ZS:
        print(f"--- z = {z*1000:.0f} mm")
        print(f"{'y\\x':>7}" + "".join(f"{x*1000:>6.0f}" for x in XS))
        for y in YS:
            row = ""
            for x in XS:
                ang = probe(np.array([x, y, z]))
                if ang > base + 8:
                    row += f"{ang:6.0f}"
                    hits.append((x, y, z, ang))
                else:
                    row += "     ."
            print(f"{y*1000:>7.0f}{row}")
        print()

    print(f"命中 {len(hits)}")
    if hits:
        H = np.array(hits)
        print(f"  合爪角 {H[:,3].min():.0f}~{H[:,3].max():.0f}°")
        for i, ax in enumerate("xyz"):
            print(f"  {ax}: {H[:,i].min()*1000:+.0f}~{H[:,i].max()*1000:+.0f}mm"
                  f"  中位 {np.median(H[:,i])*1000:+.0f}")
        best = H[np.argmax(H[:, 3])]
        print(f"  最佳点 ({best[0]*1000:+.0f},{best[1]*1000:+.0f},{best[2]*1000:+.0f})mm"
              f"  合爪 {best[3]:.0f}°")
        print(f"  相对站点 {np.round((best[:3]-site)*1000,0)} mm")


if __name__ == "__main__":
    main()
