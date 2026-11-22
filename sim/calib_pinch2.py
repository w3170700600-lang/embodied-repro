"""在真实抓取姿态下，扫水平面内的夹持区，得到精确的捏合点。

为什么不用网格/接触点：夹爪是弧形单指 + 短指，网格法容易误判（撞掌部也会"被挡住"）。
这里用固定姿态 + 钉住方块 + 合爪，纯物理判定，只在水平两轴上扫。
"""
import itertools

import mujoco
import numpy as np

from sort_env import SortEnv
from calib_pick2 import ik_pinch, OPEN, drive

Q_FIXED = None
WRIST = (70.0, 0.0)


def prep(env):
    """把手臂摆到"捏合点在方块上方 12cm"的悬停位，然后竖直下降到抓取高度。"""
    blk = env.block_pos("red").copy()
    seed = np.array([0, 0, 0, WRIST[0], WRIST[1], OPEN])
    q, _ = ik_pinch(env, np.array([blk[0], blk[1], blk[2] + 0.12]), seed)
    q[3], q[4], q[5] = WRIST[0], WRIST[1], OPEN
    drive(env, q, ticks=70)
    for i in range(1, 8):
        pt = np.array([blk[0], blk[1], blk[2] + 0.12 * (1 - i / 7)])
        q, _ = ik_pinch(env, pt, q)
        q[3], q[4], q[5] = WRIST[0], WRIST[1], OPEN
        drive(env, q, ticks=22, tol=0.8)
    return q


def main():
    env = SortEnv()
    env.reset(seed=0)
    m, d = env.model, env.data
    q_hold = prep(env)                      # 到位后的关节角
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    site = d.site_xpos[sid].copy()
    R = d.site_xmat[sid].reshape(3, 3)
    print(f"到位姿态 {np.round(q_hold,1)}")
    print(f"site {np.round(site,4)}  +x {np.round(R[:,0],2)} +y {np.round(R[:,1],2)} +z {np.round(R[:,2],2)}")

    # 把方块从场景里钉到测试位置（关重力）
    m.opt.gravity[:] = 0
    qadr = env.qadr["red"]

    def squeeze(cube_xyz, close=25.0):
        d.qpos[env.qpos_ids] = np.deg2rad(q_hold)
        d.ctrl[env.act_ids] = np.deg2rad(q_hold)
        mujoco.mj_forward(m, d)

        def pin():
            d.qpos[qadr:qadr + 3] = cube_xyz
            d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
            d.qvel[qadr:qadr + 6] = 0
        pin()
        # 注意：env.step() 内含 10 个子步，驱动器约 110 个子步（≈11 次 step）才收敛。
        # 之前用裸 mj_step 跑 40 次，读到的是"还在路上"的 44°，把整个扫描结果带偏了。
        q = q_hold.copy()
        q[5] = OPEN
        env.set_action_deg(q, clamp=False)
        for _ in range(12):
            env.step()
            pin()
        q[5] = close
        env.set_action_deg(q, clamp=False)
        for _ in range(20):
            env.step()
            pin()
        return float(env.get_q_deg()[5])

    base = squeeze(site + np.array([0, 0, 0.5]))
    print(f"空合爪 -> {base:.1f}°\n")

    # a = -3mm（方块中心大致在此高度），扫 b(沿+y) 与 c(沿+z)
    A = [-0.010, -0.003, 0.005]
    B = np.arange(-0.045, 0.016, 0.005)
    C = np.arange(-0.005, 0.056, 0.005)
    print(f"{'b\\c':>7}" + "".join(f"{c*1000:+6.0f}" for c in C))
    hits = []
    for a in A:
        print(f"\n--- a = {a*1000:+.0f} mm（沿手指轴，负=靠手腕）")
        for b in B:
            row = ""
            for c in C:
                p = site + a * R[:, 0] + b * R[:, 1] + c * R[:, 2]
                if p[2] < 0.004:
                    row += "     ."
                    continue
                ang = squeeze(p)
                if ang > 10:
                    row += f"{ang:6.0f}"
                    hits.append((a, b, c, ang))
                else:
                    row += "     -"
            print(f"{b*1000:+7.0f}{row}")

    print(f"\n命中 {len(hits)} 个")
    if hits:
        H = np.array(hits)
        # 取"塞得最深"的一批（合爪角最大）的中位作为捏合点
        thr = np.percentile(H[:, 3], 80)
        deep = H[H[:, 3] >= thr]
        off = np.array([np.median(deep[:, 0]), np.median(deep[:, 1]), np.median(deep[:, 2])])
        print(f"最深 {len(deep)} 个点的中位偏移: "
              f"[{off[0]*1000:+.1f}, {off[1]*1000:+.1f}, {off[2]*1000:+.1f}] mm (site 局部)")
        nz = np.linalg.norm(off)
        print(f"  模长 {nz*1000:.1f}mm")
        np.save("out/pinch_offset_site.npy", off)


if __name__ == "__main__":
    main()
