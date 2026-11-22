"""诊断：抬升过程中，爪子到底转了多少、方块是"跟着转"还是"被甩掉"。"""
import json

import mujoco
import numpy as np

from grasp_slide import SlideSim
from grasp_slide5 import normal_force, quat_rp
from ik_tool import ToolIK

SCENE = "so101/scene_task_slide_flat.xml"
G = json.load(open("out/flat_grasp.json", encoding="utf-8"))
CUBE0, ARM0, SITE0, N = (np.array(G[k]) for k in ("cube", "arm_deg", "site", "n"))
CUBE_Q = np.array(G["cube_quat"])


def cube_state(sim):
    j = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    a = sim.model.jnt_qposadr[j]
    return sim.data.qpos[a:a + 3].copy(), sim.data.qpos[a + 3:a + 7].copy()


def cube_R(sim):
    _, q = cube_state(sim)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def plate_info(sim):
    m, d = sim.model, sim.data
    out = []
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not nm.startswith("plate_"):
            continue
        z = d.geom_xmat[g].reshape(3, 3)[:, 2]
        out.append((nm, d.geom_xpos[g] - z * m.geom_size[g][2], z))
    return out


def main(close_mm=20.0, open_mm=32.0):
    sim = SlideSim(SCENE)
    m, d = sim.model, sim.data
    ik = ToolIK(sim)
    _, R0 = ik.fk(ARM0, 0.0)
    R_target = R0.copy()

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

    site0 = d.site_xpos[ik.sid].copy()
    c0, _ = cube_state(sim)
    Rc0 = cube_R(sim)
    print(f"合爪后: 板缝 {abs(float((plate_info(sim)[0][1]-plate_info(sim)[1][1]) @ N))*1000:.1f}mm"
          f"  方块 {np.round(c0,4)}  力 {normal_force(sim):.1f}N")
    print("\n 抬(mm) 末端z   法向Σ  接触  方块z   方块转(相对)   爪+ x轴              爪+ z轴")
    for k in range(0, 13):
        if k > 0:
            tgt = site0 + np.array([0, 0, 0.012 + 0.008 * k])
            arm, err = ik.move(sim, tgt, R_target, close_mm / 1000.0, ticks=14, rounds=2)
            for _ in range(6):
                sim.cmd(arm, close_mm / 1000.0)
                sim.step()
        c, q = cube_state(sim)
        Rc = cube_R(sim)
        # 方块相对起始的转角
        dR = Rc0.T @ Rc
        ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        Rs = d.site_xmat[ik.sid].reshape(3, 3)
        ncon = sum(1 for ci in range(d.ncon)
                   if "cube" in ((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[d.contact[ci].geom1]) or '') +
                                 (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[d.contact[ci].geom2]) or '')))
        print(f"{(0 if k==0 else 12+8*k):5.0f}  {d.site_xpos[ik.sid][2]:.4f}  "
              f"{normal_force(sim):5.1f}N {ncon:4d}  {c[2]:.4f}  {ang:6.1f}°  "
              f"{np.round(Rs[:,0],2)}  {np.round(Rs[:,2],2)}")


if __name__ == "__main__":
    main()
