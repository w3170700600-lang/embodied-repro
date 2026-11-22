"""用标定出的捏合点做真正的抓取：瞄捏合点而不是站点。

捏合点 = site + R @ (-0.003, -0.008, 0.020)   （由成功夹持帧实测，std < 3mm）
注意：早先按"接触点"量出 -60mm 是错的——方块当时撞的是掌部，不是爪垫。
"""
import argparse
import itertools

import mujoco
import numpy as np

from sort_env import SortEnv

PINCH_OFF = np.array([-0.003, -0.008, 0.020])   # site 局部坐标系，从真机成功夹持帧实测
OPEN = 75.0
CLOSE = 12.0      # 爪尖开口 0°=15.8mm、约 1.3mm/度；12° 约 31mm，正好夹 30mm 方块


def site_R(env, q):
    m, d = env.model, env.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    d.qpos[env.qpos_ids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)
    return d.site_xpos[sid].copy(), d.site_xmat[sid].reshape(3, 3)


def ik_pinch(env, pinch_target, seed, iters=300):
    """让捏合点贴到 pinch_target（用 3 自由度，腕部由 seed 决定）。"""
    m, d = env.model, env.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    q = np.array(seed, float, copy=True)
    lo = np.rad2deg(m.jnt_range[:3, 0])
    hi = np.rad2deg(m.jnt_range[:3, 1])
    tgt = np.asarray(pinch_target, float)
    errn = 1.0
    for _ in range(iters):
        d.qpos[env.qpos_ids] = np.deg2rad(q)
        mujoco.mj_forward(m, d)
        site = d.site_xpos[sid].copy()
        R = d.site_xmat[sid].reshape(3, 3)
        pinch = site + R @ PINCH_OFF
        err = tgt - pinch
        errn = float(np.linalg.norm(err))
        if errn < 0.001:
            break
        # 数值雅可比：捏合点位置对前 3 个关节
        J = np.zeros((3, 3))
        eps = 1e-4
        for j in range(3):
            q2 = q.copy()
            q2[j] += 0.5
            d.qpos[env.qpos_ids] = np.deg2rad(q2)
            mujoco.mj_forward(m, d)
            p2 = d.site_xpos[sid] + d.site_xmat[sid].reshape(3, 3) @ PINCH_OFF
            J[:, j] = (p2 - pinch) / np.deg2rad(0.5)
        dq = J.T @ np.linalg.solve(J @ J.T + 2e-5 * np.eye(3), err)
        mx = np.abs(dq).max()
        if mx > 0.12:
            dq *= 0.12 / mx
        q[:3] = np.clip(np.rad2deg(np.deg2rad(q[:3]) + dq), lo, hi)
    d.qpos[env.qpos_ids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)
    pinch = d.site_xpos[sid] + d.site_xmat[sid].reshape(3, 3) @ PINCH_OFF
    return q, float(np.linalg.norm(tgt - pinch))


def drive(env, q_target, ticks=30, tol=0.6):
    for _ in range(ticks):
        if np.abs(env.get_q_deg() - q_target).max() < tol:
            break
        env.set_action_deg(q_target)
        env.step()
    env.set_action_deg(q_target)
    for _ in range(3):
        env.step()


def pick(env, wrist, dx=0.0, dy=0.0, grasp_z=0.015, hover=0.12, close=CLOSE):
    env.reset(seed=0)
    blk0 = env.block_pos("red").copy()
    tgt = np.array([blk0[0] + dx, blk0[1] + dy, grasp_z])
    seed = np.array([0.0, 0.0, 0.0, wrist[0], wrist[1], OPEN])

    # 悬停在方块上方
    qh, e1 = ik_pinch(env, tgt + np.array([0, 0, hover]), seed)
    qh[3], qh[4], qh[5] = wrist[0], wrist[1], OPEN
    if e1 > 0.012:
        return dict(ok=False, why=f"悬停不可达 {e1*1000:.0f}mm")
    drive(env, qh, ticks=70)

    # 直线下降
    q = qh.copy()
    for i in range(1, 8):
        pt = tgt + np.array([0, 0, hover * (1 - i / 7)])
        q, _ = ik_pinch(env, pt, q)
        q[3], q[4], q[5] = wrist[0], wrist[1], OPEN
        drive(env, q, ticks=22, tol=0.8)
    moved = float(np.linalg.norm(env.block_pos("red")[:2] - blk0[:2]))

    qc = env.get_q_deg().copy()
    qc[5] = close
    drive(env, qc, ticks=40)
    ang = float(env.get_q_deg()[5])

    # 直线抬起
    q = env.get_q_deg().copy()
    for i in range(1, 7):
        pt = tgt + np.array([0, 0, hover * i / 6])
        q, _ = ik_pinch(env, pt, q)
        q[3], q[4], q[5] = wrist[0], wrist[1], close
        drive(env, q, ticks=22, tol=0.8)
    rose = float(env.block_pos("red")[2] - blk0[2])
    return dict(ok=rose > 0.04, rose=rose, ang=ang, moved=moved, why="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reach", action="store_true", help="只查可达性")
    ap.add_argument("--step", type=float, default=15.0)
    a = ap.parse_args()

    env = SortEnv()
    env.reset(seed=0)
    blk = env.block_pos("red").copy()
    print(f"红块 {np.round(blk,4)}  捏合点偏移 {PINCH_OFF}")

    WFS = np.arange(30, 111, a.step)
    WRS = np.arange(-40, 41, a.step * 1.5)

    if a.reach:
        print(f"\n{'wf':>6}{'wr':>6}{'悬停误差':>10}{'抓取位误差':>12}")
        for wf, wr in itertools.product(WFS, WRS):
            seed = np.array([0.0, 0.0, 0.0, wf, wr, OPEN])
            _, e1 = ik_pinch(env, np.array([blk[0], blk[1], blk[2] + 0.12]), seed)
            _, e2 = ik_pinch(env, np.array([blk[0], blk[1], blk[2]]), seed)
            flag = "  ✓" if max(e1, e2) < 0.012 else ""
            print(f"{wf:6.0f}{wr:+6.0f}{e1*1000:10.1f}{e2*1000:12.1f}{flag}")
        return

    print(f"\n{'wf':>6}{'wr':>6}{'碰动':>7}{'合爪':>7}{'抬升':>8}")
    wins = []
    for wf, wr in itertools.product(WFS, WRS):
        r = pick(env, (wf, wr))
        if not r.get("rose"):
            print(f"{wf:6.0f}{wr:+6.0f}   {r['why']}")
            continue
        tag = "  <<<" if r["ok"] else ""
        print(f"{wf:6.0f}{wr:+6.0f}{r['moved']*1000:7.0f}{r['ang']:7.1f}{r['rose']*1000:+8.0f}{tag}")
        if r["ok"]:
            wins.append((r["rose"], wf, wr, r["ang"], r["moved"]))
    print(f"\n成功 {len(wins)} 组")
    for w in sorted(wins, reverse=True)[:10]:
        print(f"  wf={w[1]:.0f} wr={w[2]:+.0f}  抬升{w[0]*1000:.0f}mm 合爪{w[3]:.0f}° 碰动{w[4]*1000:.0f}mm")


if __name__ == "__main__":
    main()
