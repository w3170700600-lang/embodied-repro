"""照着回放里成功的那一帧做抓取（示教 + 平移）。

已知事实：ep12 轨迹回放、方块放在 (0.245, -0.195) 时，第 250 帧左右确实夹住了方块。
所以那一帧的姿态 q* 是"确定的合法抓取姿态"。对新位置的方块：
  site 目标 = 新方块位置 + (s* - b*)
用 q* 做初值、腕部角度固定，只解前 3 个关节，保证不跑到别的分支。
"""
import argparse

import mujoco
import numpy as np

from sort_env import SortEnv

TRAJ = "out/replay_ep12_q.npy"
F_STAR = 250
B_STAR = np.array([0.245, -0.195, 0.020])     # 回放成功时的方块位置
OPEN = 60.0
CLOSE = 13.0


def fk_site(env, q):
    m, d = env.model, env.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    d.qpos[env.qpos_ids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)
    return d.site_xpos[sid].copy()


def ik_site(env, target, seed, iters=250):
    m, d = env.model, env.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    q = np.array(seed, float, copy=True)
    lo = np.rad2deg(m.jnt_range[:3, 0])
    hi = np.rad2deg(m.jnt_range[:3, 1])
    tgt = np.asarray(target, float)
    e = 1.0
    for _ in range(iters):
        d.qpos[env.qpos_ids] = np.deg2rad(q)
        mujoco.mj_forward(m, d)
        err = tgt - d.site_xpos[sid]
        e = float(np.linalg.norm(err))
        if e < 0.0008:
            break
        J = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, J, None, sid)
        J3 = J[:, :3]
        dq = J3.T @ np.linalg.solve(J3 @ J3.T + 2e-4 * np.eye(3), err)
        mx = np.abs(dq).max()
        if mx > 0.06:
            dq *= 0.06 / mx
        q[:3] = np.clip(np.rad2deg(np.deg2rad(q[:3]) + dq), lo, hi)
    return q, e


def drive(env, q_target, ticks=50, tol=0.5):
    for _ in range(ticks):
        if np.abs(env.get_q_deg() - q_target).max() < tol:
            break
        env.set_action_deg(q_target)
        env.step()
    env.set_action_deg(q_target)
    env.step(3)


def pick(env, block_p, q_star, offset, verbose=True, close=None):
    """照抄 q* 的腕部角度，平移位置去抓 block_p。"""
    close = CLOSE if close is None else close
    env.reset(seed=0)
    b0 = env.block_pos("red").copy()
    wrist = q_star[3:5].copy()
    seed = q_star.copy()
    seed[5] = OPEN

    site_grasp = np.asarray(block_p, float) + offset
    # 1) 上方 10cm
    q_hover, e1 = ik_site(env, site_grasp + np.array([0, 0, 0.10]), seed)
    q_hover[3], q_hover[4], q_hover[5] = wrist[0], wrist[1], OPEN
    drive(env, q_hover, ticks=90)
    if verbose:
        print(f"  悬停 site {np.round(fk_site(env, env.get_q_deg()),4)} "
              f"目标 {np.round(site_grasp + np.array([0,0,0.10]),4)}  ik残差 {e1*1000:.1f}mm")
    # 2) 竖直下降（分段）
    q = env.get_q_deg().copy()
    for i in range(1, 9):
        tgt = site_grasp + np.array([0, 0, 0.10 * (1 - i / 8)])
        q, _ = ik_site(env, tgt, q)
        q[3], q[4], q[5] = wrist[0], wrist[1], OPEN
        drive(env, q, ticks=24, tol=0.6)
    moved = float(np.linalg.norm(env.block_pos("red")[:2] - b0[:2]))
    if verbose:
        print(f"  到位 site {np.round(fk_site(env, env.get_q_deg()),4)} "
              f"目标 {np.round(site_grasp,4)}  方块碰动 {moved*1000:.1f}mm")

    # 3) 合爪
    qc = env.get_q_deg().copy()
    qc[5] = close
    drive(env, qc, ticks=50)
    ang = float(env.get_q_deg()[5])
    if verbose:
        print(f"  合爪 -> {ang:.1f}°" + ("（被挡住，夹到东西）" if ang > close + 3 else "（没挡住）"))

    # 4) 抬起
    q = env.get_q_deg().copy()
    for i in range(1, 9):
        tgt = site_grasp + np.array([0, 0, 0.10 * i / 8])
        q, _ = ik_site(env, tgt, q)
        q[3], q[4], q[5] = wrist[0], wrist[1], close
        drive(env, q, ticks=24, tol=0.6)
    rose = float(env.block_pos("red")[2] - b0[2])
    if verbose:
        print(f"  抬起 {rose*1000:+.0f}mm  方块 {np.round(env.block_pos('red'),4)}")
    return rose, ang, moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=float, nargs=3, default=None,
                    help="测试用的方块位置 x y z；不给就用场景里红块的实际位置")
    a = ap.parse_args()

    traj = np.load(TRAJ).astype(float)
    q_star = traj[F_STAR].copy()
    q_star[5] = OPEN
    env = SortEnv()
    env.reset(seed=0)
    s_star = fk_site(env, q_star)
    offset = s_star - B_STAR
    print(f"示教帧 {F_STAR}: q*={np.round(q_star,1)}")
    print(f"  site* {np.round(s_star,4)}  方块* {np.round(B_STAR,4)}  offset {np.round(offset*1000,0)}mm\n")

    cases = []
    if a.block:
        cases.append(("指定位置", np.array(a.block)))
    else:
        cases.append(("示教原位(对照)", B_STAR))
        env.reset(seed=0)
        cases.append(("场景红块", env.block_pos("red").copy()))

    for name, p in cases:
        print(f"[{name}] 方块 {np.round(p,4)}")
        for close in (0.0, 3.0, 6.0, 9.0, 12.0):
            rose, ang, moved = pick(env, p, q_star, offset, verbose=False, close=close)
            print(f"  合爪{close:5.0f}° -> 实测{ang:5.1f}°  碰动{moved*1000:5.0f}mm"
                  f"  抬升{rose*1000:+6.0f}mm  " + ("✓" if rose > 0.04 else ""))
        print()


if __name__ == "__main__":
    main()
