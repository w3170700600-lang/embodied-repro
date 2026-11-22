"""按"接触位置错了"这个结论重做爪垫：放到方块**中部侧面**，不是顶棱。

数据依据（probe_contacts2）：原来 4 个承力接触全在方块顶面（相对中心 z=+15mm），
法向近水平 —— 等于用弧爪捏住顶棱，方块是从那条棱上吊着，一动就转出去。
所以爪垫要落在方块中部的两个侧面上，覆盖面够高（14mm），让接触变成"面-面"。

位置算法：取接触法向的水平分量 n_h，从方块中心沿 n_h 外移 15.5mm（方块半宽 15mm + 0.5mm），
高度取方块中心高度。再换算到各爪的局部坐标。
"""
import json

import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
OPEN, CLOSE = 0.036, 0.018
PAD_HALF = (0.007, 0.007, 0.001)     # 14 x 14 x 2 mm
OUT = "out/pads3.json"


def main():
    sim = SlideSim(SCENES["task"])
    m, d = sim.model, sim.data
    sim.reset(TRAJ[0][:5], OPEN, [0.245, -0.195, 0.017])
    for i in range(232):
        sim.cmd(TRAJ[i][:5], OPEN)
        sim.step()
    arm = TRAJ[231][:5].copy()
    for _ in range(45):
        sim.cmd(arm, OPEN)
        sim.step()
    for k in range(1, 26):
        sim.cmd(arm, OPEN + (CLOSE - OPEN) * k / 25)
        sim.step()
    for _ in range(40):
        sim.cmd(arm, CLOSE)
        sim.step()

    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    adr = m.jnt_qposadr[j]
    c = d.qpos[adr:adr + 3].copy()

    # 每个爪取一个代表性法向（力最大的那个接触）
    best = {}
    for ci in range(d.ncon):
        ct = d.contact[ci]
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[ct.geom1]) or "world"
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[ct.geom2]) or "world"
        if "cube" not in n1 + n2:
            continue
        other = n2 if "cube" in n1 else n1
        if other not in ("gripper", "moving_jaw_so101_v1"):
            continue
        f6 = np.zeros(6)
        mujoco.mj_contactForce(m, d, ci, f6)
        nrm = ct.frame[:3].copy()
        if "cube" in n2:
            nrm = -nrm
        if other not in best or abs(f6[0]) > best[other][0]:
            best[other] = (abs(f6[0]), nrm.copy(), ct.pos.copy())

    out = {}
    for body, (fmag, nrm, pt) in best.items():
        nh = np.array([nrm[0], nrm[1], 0.0])
        nh /= np.linalg.norm(nh)
        pad_w = c + nh * 0.0155
        pad_w[2] = c[2]
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        R = d.xmat[bid].reshape(3, 3)
        p_local = R.T @ (pad_w - d.xpos[bid])
        n_local = R.T @ nh
        out[body] = dict(pos=p_local.tolist(), normal=n_local.tolist())
        print(f"{body}: 受力 {fmag:.2f}N  法向 {np.round(nrm,2)}")
        print(f"   爪垫世界位置 {np.round(pad_w,4)}（方块中心 {np.round(c,4)}，高度取中部）")
        print(f"   局部坐标 {np.round(p_local,4)}  局部法向 {np.round(n_local,3)}")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"已存 {OUT}")


if __name__ == "__main__":
    main()
