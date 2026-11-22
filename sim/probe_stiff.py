"""在**运行期**直接改接触刚度/迭代次数，看滑台抬升能不能带走方块。

（MjSpec 的 solref/solimp/noslip 写入没有生效，所以这里绕过它，直接改 model 字段——
先确认"改了到底有没有用"，有用再回头把参数写进 XML。）
"""
import json

import mujoco
import numpy as np

from grasp_slide import SlideSim

G = json.load(open("out/flat_grasp.json", encoding="utf-8"))
CUBE0, ARM0 = np.array(G["cube"]), np.array(G["arm_deg"])
CUBE_Q = np.array(G["cube_quat"])
SCENE = "so101/scene_task_slide_lift.xml"


def run(solref=None, solimp=None, noslip=0, impratio=10.0, cone=1,
        close_mm=20.0, lift_mm=60.0, rate=25.0, verbose=False):
    sim = SlideSim(SCENE)
    m, d = sim.model, sim.data
    m.opt.noslip_iterations = noslip
    m.opt.impratio = impratio
    m.opt.cone = cone
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.startswith("plate_"):
            if solref:
                m.geom_solref[g] = solref
            if solimp:
                m.geom_solimp[g] = solimp

    lj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "lift")
    la, ld = m.jnt_qposadr[lj], m.jnt_dofadr[lj]
    cj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    ca = m.jnt_qposadr[cj]

    def step(z):
        for _ in range(sim.sub):
            d.qpos[la] = z
            d.qvel[ld] = 0.0
            mujoco.mj_step(m, d)
        d.qpos[la] = z

    sim.reset(ARM0, 32.0 / 1000, CUBE0.tolist(), cube_quat=CUBE_Q.tolist())
    for _ in range(60):
        sim.cmd(ARM0, 0.032)
        step(0.0002)
    for k in range(1, 26):
        sim.cmd(ARM0, (32.0 + (close_mm - 32.0) * k / 25) / 1000)
        step(0.0002)
    for _ in range(50):
        sim.cmd(ARM0, close_mm / 1000)
        step(0.0002)

    z0 = float(d.qpos[ca + 2])
    n = max(1, int(lift_mm / rate * 30))
    for i in range(1, n + 1):
        sim.cmd(ARM0, close_mm / 1000)
        step(0.0002 + lift_mm / 1000 * i / n)
    z_end = float(d.qpos[ca + 2])
    for _ in range(60):
        sim.cmd(ARM0, close_mm / 1000)
        step(0.0002 + lift_mm / 1000)
    z_hold = float(d.qpos[ca + 2])
    if verbose:
        print(f"    升到顶 {z_end:.4f}  停 2s {z_hold:.4f}  起始 {z0:.4f}")
    return z_end - z0, z_hold - z0


CFGS = {
    "现状(solref 0.02, noslip 0)": {},
    "solref 0.004": {"solref": [0.004, 1.0]},
    "solref 0.002 + noslip 10": {"solref": [0.002, 1.0], "noslip": 10},
    "solref 0.004 + solimp 0.99/0.999 + noslip 10":
        {"solref": [0.004, 1.0], "solimp": [0.99, 0.999, 0.0001], "noslip": 10},
    "solref 0.001 + solimp 0.99/0.999 + noslip 20":
        {"solref": [0.001, 1.0], "solimp": [0.99, 0.999, 0.0001], "noslip": 20},
    "noslip 20 only": {"noslip": 20},
    "impratio 100 + noslip 10": {"impratio": 100.0, "noslip": 10},
}

if __name__ == "__main__":
    print("滑台抬升 60mm，看方块被带走多少")
    print(" 配置                                              升到顶   停2秒")
    for name, cfg in CFGS.items():
        ze, zh = run(**cfg)
        print(f" {name:46s} {ze*1000:+6.0f}mm {zh*1000:+6.0f}mm  "
              + ("✓" if zh > 0.05 else ""))
