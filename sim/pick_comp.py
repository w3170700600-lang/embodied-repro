"""带积分补偿的定位：位置伺服带负载会有稳态误差（实测 wrist_flex 差 10°、末端偏 27mm）。

做法：下发目标 -> 量实际到位 -> 把误差加回目标 -> 再下发，反复几轮。
到位的判据用"实测 site"，不用指令值。
"""
import numpy as np
import mujoco

from sort_env import SortEnv
from pick_demo import ik_site, drive, TRAJ, F_STAR

SID = None


def site_of(env):
    global SID
    if SID is None:
        SID = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    return env.data.site_xpos[SID].copy()


def goto_site(env, target, q_seed, wrist, grip, rounds=6, tol=0.002, verbose=False):
    """闭环把 site 移到 target（补偿伺服稳态误差）。"""
    tgt = np.asarray(target, float).copy()
    q = np.array(q_seed, float, copy=True)
    hist = []
    for r in range(rounds):
        q, _ = ik_site(env, tgt, q)
        q[3], q[4], q[5] = wrist[0], wrist[1], grip
        drive(env, q, ticks=40, tol=0.5)
        got = site_of(env)
        err = tgt - got
        hist.append(np.linalg.norm(err))
        if np.linalg.norm(err) < tol:
            break
        tgt = tgt + err              # 把稳态误差补进目标
        q = env.get_q_deg().copy()
    if verbose:
        print(f"    定位轮次 {len(hist)}  误差 {[round(h*1000,1) for h in hist]}mm")
    return env.get_q_deg().copy(), np.linalg.norm(err)


def pick(env, block_p, q_star, offset, pre=40.0, close=13.0, verbose=True):
    env.reset(seed=0)
    qadr = env.qadr["red"]
    env.data.qpos[qadr:qadr + 3] = block_p
    env.data.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
    env.data.qvel[qadr:qadr + 6] = 0
    mujoco.mj_forward(env.model, env.data)
    b0 = env.block_pos("red").copy()

    wrist = q_star[3:5].copy()
    site_tgt = b0 + ndoffset(offset)

    # 1) 上方 12cm 对准
    q, e1 = goto_site(env, site_tgt + np.array([0, 0, 0.12]), q_star, wrist, pre)
    # 2) 分段竖直下降
    for i in range(1, 9):
        t = site_tgt + np.array([0, 0, 0.12 * (1 - i / 8)])
        q, e2 = goto_site(env, t, q, wrist, pre, rounds=4, tol=0.0025)
    moved = float(np.linalg.norm(env.block_pos("red")[:2] - b0[:2]))

    # 3) 合爪
    qc = env.get_q_deg().copy()
    qc[5] = close
    drive(env, qc, ticks=50)
    ang = float(env.get_q_deg()[5])

    # 4) 竖直抬起
    q = env.get_q_deg().copy()
    for i in range(1, 9):
        t = site_tgt + np.array([0, 0, 0.12 * i / 8])
        q, _ = goto_site(env, t, q, wrist, close, rounds=4, tol=0.0025)
    rose = float(env.block_pos("red")[2] - b0[2])
    if verbose:
        print(f"  对准误差 {e1*1000:.1f}mm  碰动 {moved*1000:.1f}mm"
              f"  合爪 {ang:.1f}°{'(被挡)' if ang > close + 3 else ''}  抬升 {rose*1000:+.0f}mm")
    return rose, ang, moved


def ndoffset(off):
    return np.asarray(off, float)


def main():
    traj = np.load(TRAJ).astype(float)
    q_star = traj[F_STAR].copy()
    env = SortEnv()

    # 示教：site* 对应方块中心 (0.245,-0.195,0.015)
    s_star = None
    env.reset(seed=0)
    sid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    env.data.qpos[env.qpos_ids] = np.deg2rad(q_star)
    mujoco.mj_forward(env.model, env.data)
    s_star = env.data.site_xpos[sid].copy()
    B_STAR = np.array([0.245, -0.195, 0.015])
    off = s_star - B_STAR
    print(f"示教 site* {np.round(s_star,4)}  偏移 {np.round(off*1000,1)}mm\n")

    cases = [("示教原位", B_STAR),
             ("场景红块", None),
             ("示教位后移4cm", np.array([0.245, -0.235, 0.015])),
             ("示教位左移4cm", np.array([0.205, -0.195, 0.015]))]
    for name, p in cases:
        if p is None:
            env.reset(seed=0)
            p = env.block_pos("red").copy()
        q_star[5] = 40.0
        rose, ang, moved = pick(env, p, q_star, off)
        print(f"  [{name}] 方块 {np.round(p,3)}  =>  {'成功' if rose > 0.04 else '失败'}\n")


if __name__ == "__main__":
    main()
