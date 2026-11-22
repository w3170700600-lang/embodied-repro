"""找出"为什么 3.4N 法向只能提供 0.5N 摩擦"。

候选原因：
  · cone=pyramidal + impratio=1 —— 摩擦约束的阻抗比法向软，静摩擦上不去
  · noslip_iterations=0 —— MuJoCo 默认不做静摩擦迭代（只解滑动摩擦）
  · 接触 solref 太软（0.02s）—— 法向力还没建立就先滑了

做法：每改一组参数，就用"加向上外力、看能撑多大"来量摩擦额度。
"""
import json

import mujoco
import numpy as np

from grasp_slide import SlideSim

G = json.load(open("out/flat_grasp.json", encoding="utf-8"))
CUBE0, ARM0 = np.array(G["cube"]), np.array(G["arm_deg"])


def build():
    sim = SlideSim("so101/scene_task_slide_flat.xml")
    return sim


def grip(sim, close_mm=20.0, open_mm=32.0):
    m, d = sim.model, sim.data
    sim.reset(ARM0, open_mm / 1000.0, CUBE0.tolist())
    for _ in range(60):
        sim.cmd(ARM0, open_mm / 1000.0)
        sim.step()
    for k in range(1, 26):
        sim.cmd(ARM0, (open_mm + (close_mm - open_mm) * k / 25) / 1000.0)
        sim.step()
    for _ in range(50):
        sim.cmd(ARM0, close_mm / 1000.0)
        sim.step()
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    bid = None
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.startswith("cube"):
            bid = m.geom_bodyid[g]
            break
    return j, bid


def hold_force(sim, j, bid, fz):
    """给 fz 的向上力，1 秒后回位移（>4mm 视为滑出）。"""
    m, d = sim.model, sim.data
    a = m.jnt_qposadr[j]
    z0 = float(d.qpos[a + 2])
    for _ in range(30):
        d.xfrc_applied[bid] = [0, 0, fz, 0, 0, 0]
        sim.cmd(ARM0, 0.020)
        sim.step()
    return float(d.qpos[a + 2]) - z0


def limit_of(cfg, verbose=False):
    """二分找能撑住的极限外力。"""
    lo, hi = 0.0, 8.0
    for _ in range(5):
        mid = 0.5 * (lo + hi)
        sim = build()
        apply_cfg(sim, cfg)
        j, bid = grip(sim)
        if hold_force(sim, j, bid, mid) < 0.004:
            lo = mid
        else:
            hi = mid
    return lo


def apply_cfg(sim, cfg):
    m = sim.model
    for k, v in cfg.items():
        if k == "plate_solref":
            for g in range(m.ngeom):
                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if nm.startswith("plate_"):
                    m.geom_solref[g] = v
        else:
            setattr(m.opt, k, v)


CFGS = {
    "默认": {},
    "impratio=10": {"impratio": 10.0},
    "impratio=100": {"impratio": 100.0},
    "elliptic cone": {"cone": 1},
    "elliptic+impratio10": {"cone": 1, "impratio": 10.0},
    "noslip=10": {"noslip_iterations": 10},
    "noslip=10 + impratio=10": {"noslip_iterations": 10, "impratio": 10.0},
    "硬接触 solref 0.004": {"plate_solref": [0.004, 1.0]},
    "硬接触 + impratio=10": {"plate_solref": [0.004, 1.0], "impratio": 10.0},
}


if __name__ == "__main__":
    print("每组配置下，夹持能撑住的最大上升外力（方块自重 0.29N）")
    print(" 配置                        摩擦额度")
    for name, cfg in CFGS.items():
        f = limit_of(cfg)
        print(f" {name:26s}  {f:5.2f}N")
