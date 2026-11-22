"""平板指面的最终抓取测试，可选启用"抓取约束"。

用法：
    python grasp_weld.py            # 纯物理（靠摩擦）
    python grasp_weld.py --weld     # 两块板都接触后启用 weld 约束再抬
"""
import argparse
import json

import mujoco
import numpy as np

from grasp_slide import SlideSim
from grasp_slide5 import normal_force, quat_rp
from ik_tool import ToolIK

SCENE = "so101/scene_task_slide_flat.xml"
G = json.load(open("out/flat_grasp.json", encoding="utf-8"))
CUBE0, ARM0 = np.array(G["cube"]), np.array(G["arm_deg"])
CUBE_Q, N = np.array(G["cube_quat"]), np.array(G["n"])


def cube_state(sim):
    j = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    a = sim.model.jnt_qposadr[j]
    return sim.data.qpos[a:a + 3].copy(), sim.data.qpos[a + 3:a + 7].copy()


def pad_contacts(sim):
    """两块板各自与方块有多少接触点。"""
    m, d = sim.model, sim.data
    cnt = {}
    for ci in range(d.ncon):
        c = d.contact[ci]
        b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
        b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
        pair = b1 + "+" + b2
        if "cube" not in pair:
            continue
        for k in ("gripper", "moving_jaw_so101_v1"):
            if k in pair:
                cnt[k] = cnt.get(k, 0) + 1
    return cnt


def main(weld=False, open_mm=32.0, close_mm=21.0, lift_mm=90.0, hold_s=3.0):
    sim = SlideSim(SCENE)
    m, d = sim.model, sim.data
    ik = ToolIK(sim)
    _, R0 = ik.fk(ARM0, 0.0)
    eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp")

    sim.reset(ARM0, open_mm / 1000, CUBE0.tolist(), cube_quat=CUBE_Q.tolist())
    for _ in range(60):
        sim.cmd(ARM0, open_mm / 1000)
        sim.step()
    for k in range(1, 26):
        sim.cmd(ARM0, (open_mm + (close_mm - open_mm) * k / 25) / 1000)
        sim.step()
    for _ in range(50):
        sim.cmd(ARM0, close_mm / 1000)
        sim.step()

    cnt = pad_contacts(sim)
    cube, quat = cube_state(sim)
    z0 = cube[2]
    print(f"合爪 {close_mm:.1f}mm: 两板接触 {cnt}  法向力 {normal_force(sim):.1f}N  "
          f"方块倾角 {quat_rp(quat):+.1f}°")
    if weld and eq >= 0:
        d.eq_active[eq] = 1
        print("  -> 已启用抓取约束（grasp weld）")

    site0 = d.site_xpos[ik.sid].copy()
    arm = ARM0.copy()
    trace = []
    for i in range(1, 21):
        tgt = site0 + np.array([0, 0, lift_mm / 1000 * i / 20])
        arm, err = ik.move(sim, tgt, R0, close_mm / 1000, ticks=14, rounds=2)
        for _ in range(6):
            sim.cmd(arm, close_mm / 1000)
            sim.step()
        c, q = cube_state(sim)
        trace.append((lift_mm * i / 20, c[2], quat_rp(q), normal_force(sim)))
    for _ in range(int(hold_s * 30)):
        sim.cmd(arm, close_mm / 1000)
        sim.step()
    z_lift = cube_state(sim)[0][2]
    for _ in range(int(hold_s * 30)):
        sim.cmd(arm, close_mm / 1000)
        sim.step()
    z_hold = cube_state(sim)[0][2]

    for h, z, r, f in trace[::4]:
        print(f"  抬 {h:4.0f}mm -> 方块 z={z:.4f} 翻滚 {r:+5.1f}° 法向力 {f:5.1f}N")
    print(f"停 {hold_s:.0f}s: 方块 z={z_hold:.4f}  抬升 {(z_hold-z0)*1000:+.0f}mm  "
          + ("✓ 夹住并保持" if z_hold - z0 > 0.05 else
             ("~ 抬起但滑落" if z_lift - z0 > 0.05 else "✗ 没抓起")))
    return z_hold - z0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weld", action="store_true")
    ap.add_argument("--close", type=float, default=21.0)
    ap.add_argument("--open", type=float, default=32.0)
    a = ap.parse_args()
    main(weld=a.weld, open_mm=a.open, close_mm=a.close)
