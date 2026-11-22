"""重做爪垫：按"面接触"设计，而不是照抄原接触点。

原接触点在方块顶部（z=0.028）、相距 27.5 mm，直接照抄的结果是 0/49。
这里改成：
  - 爪垫高度取方块**中部**（z≈0.014），不在顶部
  - 合爪 13.3° 时两面相距 28 mm（对 30 mm 方块留 2 mm 干涉）
  - 板 14×14×2 mm，condim=6
输出 out/pads2.json，供 gripper_pads.py 使用。
"""
import json

import mujoco
import numpy as np

from sim_env import SO101Sim

TRAJ = "out/replay_ep12_q.npy"
FRAME = 250
PAD_HALF = (0.007, 0.007, 0.001)      # 14×14×2 mm
SEPARATION = 0.028                     # 合爪 13.3° 时两面间距（30mm 方块留 2mm 干涉）


def main():
    traj = np.load(TRAJ).astype(float)
    env = SO101Sim()
    env.reset(q_deg=traj[0], cube_xyz=[0.245, -0.195, 0.02])
    for i in range(FRAME + 1):
        env.set_action_deg(traj[i])
        env.step()
    m, d = env.model, env.data

    c = env.cube_pos().copy()
    # 闭合方向：两爪各自的接触点连线
    cf, cm = [], []
    for k in range(d.ncon):
        ct = d.contact[k]
        b1, b2 = m.geom_bodyid[ct.geom1], m.geom_bodyid[ct.geom2]
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
        if "cube" not in n1 + n2:
            continue
        if n1 == "gripper" or n2 == "gripper":
            cf.append(ct.pos)
        if n1 == "moving_jaw_so101_v1" or n2 == "moving_jaw_so101_v1":
            cm.append(ct.pos)
    if not cf or not cm:
        raise SystemExit("没采到接触点，无法确定闭合方向")
    cf = np.mean(cf, axis=0)
    cm = np.mean(cm, axis=0)
    n = cm - cf
    n /= np.linalg.norm(n)
    print(f"方块中心 {np.round(c,4)}")
    print(f"固定爪接触 {np.round(cf,4)}  活动爪接触 {np.round(cm,4)}")
    print(f"闭合方向 {np.round(n,3)}  原始间距 {np.linalg.norm(cm-cf)*1000:.1f}mm")

    out = {}
    for body, sign in (("gripper", -1), ("moving_jaw_so101_v1", +1)):
        pw = c + sign * (SEPARATION / 2) * n
        # 高度压到方块中部
        pw[2] = c[2]
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        bx, bR = d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3)
        p_local = bR.T @ (pw - bx)
        n_local = bR.T @ (sign * n)
        out[body] = dict(pos=p_local.tolist(), normal=n_local.tolist(),
                         world_pos=pw.tolist(), world_normal=(sign * n).tolist(),
                         n_samples=1, spread_mm=0.0)
        print(f"{body}: 世界 {np.round(pw,4)} 局部 {np.round(p_local,4)}")

    with open("out/pads2.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("已存 out/pads2.json")


if __name__ == "__main__":
    main()
