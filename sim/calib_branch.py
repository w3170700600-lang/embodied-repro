"""用真机抓取姿态做初值（同一分支）再解位置，看能不能真正夹起方块。

关键发现：真机抓取姿态是 shoulder_lift=-47.6 / elbow=+31.6（肩低肘高），
而自由 IK 一直落到 +20/-1 这个分支。两个分支下爪口朝向差 180°，所以怎么调都夹不到。
"""
import numpy as np
import mujoco

from sort_env import SortEnv

DEMO_Q = np.array([25.1, -47.6, 31.6, 88.6, -12.3, 75.0])   # 真机夹持帧的臂形，夹爪改成张开
PINCH_OFF = np.array([-0.003, -0.008, 0.020])                # 由成功夹持帧实测
OPEN = 75.0
CLOSE = 25.0


def pinch_of(env, q):
    m, d = env.model, env.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    d.qpos[env.qpos_ids] = np.deg2rad(q)
    mujoco.mj_forward(m, d)
    return d.site_xpos[sid] + d.site_xmat[sid].reshape(3, 3) @ PINCH_OFF


def ik_pinch(env, target, seed, iters=400):
    m, d = env.model, env.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    q = np.array(seed, float, copy=True)
    lo = np.rad2deg(m.jnt_range[:3, 0])
    hi = np.rad2deg(m.jnt_range[:3, 1])
    tgt = np.asarray(target, float)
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
        J = np.zeros((3, 3))
        for j in range(3):
            q2 = q.copy()
            q2[j] += 0.5
            d.qpos[env.qpos_ids] = np.deg2rad(q2)
            mujoco.mj_forward(m, d)
            p2 = d.site_xpos[sid] + d.site_xmat[sid].reshape(3, 3) @ PINCH_OFF
            J[:, j] = (p2 - pinch) / np.deg2rad(0.5)
        dq = J.T @ np.linalg.solve(J @ J.T + 2e-6 * np.eye(3), err)
        mx = np.abs(dq).max()
        if mx > 0.1:
            dq *= 0.1 / mx
        q[:3] = np.clip(np.rad2deg(np.deg2rad(q[:3]) + dq), lo, hi)
    return q, errn


def drive(env, q_target, ticks=60, tol=0.8):
    for _ in range(ticks):
        if np.abs(env.get_q_deg() - q_target).max() < tol:
            break
        env.set_action_deg(q_target)
        env.step()
    env.set_action_deg(q_target)
    env.step(4)


def main():
    env = SortEnv()
    env.reset(seed=0)
    blk = env.block_pos("red").copy()
    print(f"红块 {np.round(blk,4)}")
    print(f"真机臂形 pinch 位置 {np.round(pinch_of(env, DEMO_Q),4)}")

    # 1) 只用真机臂形，把捏合点对到方块上，量残差
    q, err = ik_pinch(env, blk, DEMO_Q)
    print(f"IK 解 {np.round(q,2)} 残差 {err*1000:.1f}mm")

    # 2) 直接开过去（从初始位到目标位，中间的弧线可能扫到方块，所以先抬到高处再下降）
    q0 = np.array(env.get_q_deg())
    qh, e1 = ik_pinch(env, blk + np.array([0, 0, 0.13]), DEMO_Q)
    qh[5] = OPEN
    drive(env, qh, ticks=120)
    moved = np.linalg.norm(env.block_pos("red")[:2] - blk[:2])
    print(f"悬停残差 {e1*1000:.1f}mm 到位，方块被碰动 {moved*1000:.1f}mm")

    qq = qh.copy()
    for i in range(1, 11):
        p = blk + np.array([0, 0, 0.13 * (1 - i / 10)])
        qq, _ = ik_pinch(env, p, qq)
        qq[5] = OPEN
        drive(env, qq, ticks=25, tol=0.6)
    moved = np.linalg.norm(env.block_pos("red")[:2] - blk[:2])
    print(f"下降到抓取位，方块被碰动 {moved*1000:.1f}mm  实际关节 {np.round(env.get_q_deg(),1)}")

    # 3) 合爪
    qc = env.get_q_deg().copy()
    qc[5] = CLOSE
    drive(env, qc, ticks=40)
    ang = env.get_q_deg()[5]
    print(f"合爪 -> {ang:.1f}°" + ("（>30 说明被方块挡住=夹到了）" if ang > 30 else "（没夹到东西）"))

    # 4) 抬起
    qq = env.get_q_deg().copy()
    for i in range(1, 8):
        p = blk + np.array([0, 0, 0.13 * i / 7])
        qq, _ = ik_pinch(env, p, qq)
        qq[5] = CLOSE
        drive(env, qq, ticks=25, tol=0.6)
    b = env.block_pos("red")
    print(f"抬起后 方块 {np.round(b,4)}  抬升 {(b[2]-blk[2])*1000:+.0f}mm")


if __name__ == "__main__":
    main()
