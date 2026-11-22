"""从示教的真实接触点反推爪垫（pad）位置，给两爪补上平的接触面。

根因：官方 MJCF 的爪片是弧形的，30mm 方块只能卡在一个很窄的楔口里，
实测定位容忍度只有 ±4mm，回放里方块抬到 101mm 也会掉。
补两块平面垫之后接触变成"面-面"，裕度应该显著变大。

输出：out/pads.json  每个爪垫的 (body, 局部位置, 局部四元数, 尺寸, 法向)
"""
import json

import mujoco
import numpy as np

from sim_env import SO101Sim

TRAJ = "out/replay_ep12_q.npy"
FRAMES = range(246, 259)          # 方块稳定被夹住的区段


def main():
    traj = np.load(TRAJ).astype(float)
    env = SO101Sim()
    env.reset(q_deg=traj[0], cube_xyz=[0.245, -0.195, 0.02])
    m, d = env.model, env.data

    bodies = {}
    for name in ("gripper", "moving_jaw_so101_v1"):
        bodies[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)] = name

    per_body = {n: {"pos": [], "nrm": []} for n in bodies.values()}
    for i, q in enumerate(traj):
        env.set_action_deg(q)
        env.step()
        if i not in FRAMES:
            continue
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
            if "cube" not in (n1 + n2):
                continue
            for b, other in ((b1, b2), (b2, b1)):
                if b in bodies:
                    per_body[bodies[b]]["pos"].append(c.pos.copy())
                    # contact frame 的 z 轴是第一个 geom 指向第二个 geom 的外法向
                    nrm = c.frame[:3].copy()
                    if m.geom_bodyid[c.geom2] != b:
                        nrm = -nrm
                    per_body[bodies[b]]["nrm"].append(nrm)

    out = {}
    for name, v in per_body.items():
        if not v["pos"]:
            print(f"{name}: 没采到接触")
            continue
        P = np.array(v["pos"])
        N = np.array(v["nrm"])
        # 用中位数抗噪（外侧几帧接触点会漂）
        pw = np.median(P, axis=0)
        nw = np.median(N, axis=0)
        nw /= np.linalg.norm(nw)

        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        # 世界 -> 该 body 的局部
        bx = d.xpos[bid].copy()
        bR = d.xmat[bid].reshape(3, 3)
        p_local = bR.T @ (pw - bx)
        n_local = bR.T @ nw

        out[name] = dict(pos=p_local.tolist(), normal=n_local.tolist(),
                         world_pos=pw.tolist(), world_normal=nw.tolist(),
                         n_samples=int(len(P)),
                         spread_mm=float(np.linalg.norm(P.std(axis=0)) * 1000))
        print(f"{name}: 接触 {len(P)} 个  世界点 {np.round(pw,4)}  局部 {np.round(p_local,4)}"
              f"  法向(世界) {np.round(nw,2)}  离散 {np.linalg.norm(P.std(axis=0))*1000:.1f}mm")

    with open("out/pads.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("\n已存 out/pads.json")


if __name__ == "__main__":
    main()
