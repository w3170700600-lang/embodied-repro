"""隔离测试：夹住之后直接给方块加一个向上的外力，看摩擦能挡住多少。

不涉及手臂运动，纯粹测"两块板 + 方块"之间的摩擦有没有生效。
"""
import json

import mujoco
import numpy as np

from grasp_slide import SlideSim

G = json.load(open("out/flat_grasp.json", encoding="utf-8"))
CUBE0, ARM0 = np.array(G["cube"]), np.array(G["arm_deg"])
CUBE_Q = np.array(G["cube_quat"])


def setup(close_mm=20.0, open_mm=32.0):
    sim = SlideSim("so101/scene_task_slide_flat.xml")
    m, d = sim.model, sim.data
    sim.reset(ARM0, open_mm / 1000.0, CUBE0.tolist(), cube_quat=CUBE_Q.tolist())
    for _ in range(60):
        sim.cmd(ARM0, open_mm / 1000.0)
        sim.step()
    for k in range(1, 26):
        sim.cmd(ARM0, (open_mm + (close_mm - open_mm) * k / 25) / 1000.0)
        sim.step()
    for _ in range(50):
        sim.cmd(ARM0, close_mm / 1000.0)
        sim.step()
    return sim, m, d


def cube_body(m):
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.startswith("cube"):
            return m.geom_bodyid[g]
    raise RuntimeError("找不到方块")


def main():
    print("夹住后给方块加上升外力，看 1 秒内的位移")
    print(" 外力N   法向合力   方块z    位移mm   判定")
    for fz in (0.0, 0.3, 0.5, 1.0, 2.0, 4.0):
        sim, m, d = setup()
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        a = m.jnt_qposadr[j]
        bid = cube_body(m)
        z0 = float(d.qpos[a + 2])
        fn = 0.0
        for _ in range(30):
            d.xfrc_applied[bid] = [0, 0, fz, 0, 0, 0]
            sim.cmd(ARM0, 0.020)
            sim.step()
            fn = 0.0
            for ci in range(d.ncon):
                c = d.contact[ci]
                b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
                b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
                if "cube" in b1 + b2 and "world" not in b1 + b2:
                    f6 = np.zeros(6)
                    mujoco.mj_contactForce(m, d, ci, f6)
                    fn += abs(f6[0])
        dz = float(d.qpos[a + 2]) - z0
        print(f" {fz:5.1f}   {fn:6.2f}N   {d.qpos[a+2]:.4f}  {dz*1000:+7.1f}  "
              + ("被挡住" if dz < 0.004 else "滑出"))


if __name__ == "__main__":
    main()
