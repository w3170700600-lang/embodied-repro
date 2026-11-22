"""平板指面的夹持验证：直接从抓取姿态开始，只测"夹 + 抬"。

为什么先跳过接近：回放式的接近会把方块扫走（第 200 帧时方块已被推开 17mm），
那是"接近轨迹"的问题，和"指面能不能夹住"是两件事。这里把手臂直接摆在
抓取姿态（qpos 置位，伺服原地保持，不动），只验证：
    合爪 →（方块被推 1mm 靠到固定爪）→ 竖直抬起 → 停 3 秒

如果这一步能夹住，再单独修接近轨迹。
"""
import argparse
import json

import mujoco
import numpy as np

from grasp_slide import SlideSim
from grasp_slide5 import move_site, normal_force, quat_rp

SCENE = "so101/scene_task_slide_flat.xml"
G = json.load(open("out/flat_grasp.json", encoding="utf-8"))
CUBE0 = np.array(G["cube"])
ARM0 = np.array(G["arm_deg"])
N = np.array(G["n"])


def cube_state(sim):
    j = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    a = sim.model.jnt_qposadr[j]
    return sim.data.qpos[a:a + 3].copy(), sim.data.qpos[a + 3:a + 7].copy()


def plate_faces(sim):
    m, d = sim.model, sim.data
    pts = []
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not nm.startswith("plate_"):
            continue
        z_dir = d.geom_xmat[g].reshape(3, 3)[:, 2]
        pts.append(d.geom_xpos[g] - z_dir * m.geom_size[g][2])
    return pts


def run(open_mm=32.0, close_mm=28.0, lift=0.10, hold_s=3.0, steps=10,
        mu=None, verbose=True):
    sim = SlideSim(SCENE)
    m, d = sim.model, sim.data
    if mu:
        for g in range(m.ngeom):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.startswith("plate_"):
                m.geom_friction[g] = [mu, 0.01, 0.001]

    sim.reset(ARM0, open_mm / 1000.0, CUBE0.tolist(), cube_quat=CUBE_Q.tolist())
    arm = ARM0.copy()
    for _ in range(60):                       # 原地稳定（不移动，只让伺服收敛）
        sim.cmd(arm, open_mm / 1000.0)
        sim.step()

    c0, q0 = cube_state(sim)
    pf = plate_faces(sim)
    if verbose:
        print(f"起始: 板缝 {abs(float((pf[0]-pf[1]) @ N))*1000:.1f}mm  "
              f"方块 {np.round(c0,4)}  倾角 {quat_rp(q0):+.1f}°  "
              f"方块碰动 {np.linalg.norm(c0[:2]-CUBE0[:2])*1000:.1f}mm")

    # 合爪
    for k in range(1, 26):
        sim.cmd(arm, (open_mm + (close_mm - open_mm) * k / 25) / 1000.0)
        sim.step()
    for _ in range(50):
        sim.cmd(arm, close_mm / 1000.0)
        sim.step()

    cube, quat = cube_state(sim)
    z0 = cube[2]
    slide_got = d.qpos[sim.qid[5]] * 1000
    fn = normal_force(sim)
    if verbose:
        print(f"合爪 {close_mm:.1f} -> 实际 {slide_got:.1f}mm  板缝 "
              f"{abs(float((plate_faces(sim)[0]-plate_faces(sim)[1]) @ N))*1000:.1f}mm  "
              f"法向力 {fn:.1f}N  方块倾角 {quat_rp(quat):+.1f}°  "
              f"碰动 {np.linalg.norm(cube[:2]-c0[:2])*1000:.1f}mm")
        for ci in range(d.ncon):
            c = d.contact[ci]
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
            if "cube" not in b1 + b2:
                continue
            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, ci, f6)
            print(f"   {b1}+{b2:26s} 相对中心 {np.round((c.pos-cube)*1000,1)} mm "
                  f"法向 {np.round(c.frame[:3],2)} {abs(f6[0]):.2f}N")

    trace = []
    for k in range(1, steps + 1):
        arm = move_site(sim, np.array([0, 0, lift / steps]), arm, close_mm / 1000.0, rounds=3)
        for _ in range(12):
            sim.cmd(arm, close_mm / 1000.0)
            sim.step()
        c, q = cube_state(sim)
        trace.append((k * lift / steps, c[2], quat_rp(q), normal_force(sim)))
    for _ in range(int(hold_s * 30)):
        sim.cmd(arm, close_mm / 1000.0)
        sim.step()
    z_hold = cube_state(sim)[0][2]
    peak = max(t[1] for t in trace)
    if verbose:
        for h, z, r, f in trace:
            print(f"  抬 {h*1000:4.0f}mm -> 方块 z={z:.3f} 翻滚 {r:+5.1f}°  法向力 {f:5.1f}N")
        print(f"停 {hold_s:.0f}s 后 z={z_hold:.3f}  峰值 {(peak-z0)*1000:+.0f}mm  "
              + ("✓ 空中保持" if z_hold - z0 > 0.05 else
                 ("~ 抬起但滑落" if peak - z0 > 0.05 else "✗ 没抓起")))
    return dict(peak=peak - z0, hold=z_hold - z0, force=fn, slide=slide_got,
                start=c0.copy())


def scan():
    print("平板指面（从抓取姿态起）合爪量扫描")
    print(" open  close  实际板缝  夹持力  峰值   停3秒")
    best = None
    # 注意：板缝宽度 = 40.1 - (open - slide)，不是 slide 本身。
    # 方块 30mm，所以"刚好贴上"大约在 slide = open - 10 附近。
    for open_mm, close_mm in ((32, 23), (32, 22), (32, 21.5), (32, 21), (32, 20),
                              (32, 19), (36, 21), (36, 20)):
        r = run(open_mm=open_mm, close_mm=close_mm, verbose=False)
        tag = "✓" if r["hold"] > 0.05 else ("~" if r["peak"] > 0.05 else ".")
        print(f" {open_mm:4.0f}  {close_mm:5.1f}   {r['slide']:6.1f}mm  {r['force']:6.1f}N"
              f"  {r['peak']*1000:+6.0f}mm {r['hold']*1000:+6.0f}mm  {tag}")
        if best is None or r["hold"] > best[1]["hold"]:
            best = ((open_mm, close_mm), r)
    print(f"\n最好: open={best[0][0]:.0f} close={best[0][1]:.1f} -> 保持 {best[1]['hold']*1000:+.0f}mm")
    return best[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", type=float, default=None)
    ap.add_argument("--close", type=float, default=None)
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--hold", type=float, default=3.0)
    a = ap.parse_args()
    if a.open is None:
        o, c = scan()
        print(f"\n== 详细看 open={o:.0f} close={c:.1f} ==")
        run(open_mm=o, close_mm=c, hold_s=a.hold)
    else:
        run(open_mm=a.open, close_mm=a.close, hold_s=a.hold, mu=a.mu)
