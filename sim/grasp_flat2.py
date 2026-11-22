"""平板指面 + 闭环对中下降的抓取。

为什么需要闭环对中
------------------
平板比爪片凸出，下降时只要横向偏 1mm 就会磕到方块顶面，方块被推歪后
平板就只能碰到它的顶棱 —— 又回到"线接触"。实测偏 3.4mm 时方块被推走 15mm、
倾斜 9.6°。

所以这里每一步都读"方块中心 vs 两块板缝中心"的偏差，把末端平移补掉，
保证下降全程方块都在板缝正中间（实测可收到 0.2mm 内）。

时序：回放前段 → 摆腕 → 抬到正上方 → 逐段竖直下降（每段对中）→ 合爪 → 竖直抬起 → 停 3 秒。
"""
import argparse
import json

import mujoco
import numpy as np

from grasp_slide import SlideSim
from grasp_slide5 import move_site, normal_force, quat_rp

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
SCENE = "so101/scene_task_slide_flat.xml"
G = json.load(open("out/flat_grasp.json", encoding="utf-8"))
CUBE0 = np.array(G["cube"])
SITE0 = np.array(G["site"])
ARM0 = np.array(G["arm_deg"])
N = np.array(G["n"])


def cube_state(sim):
    j = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    a = sim.model.jnt_qposadr[j]
    return sim.data.qpos[a:a + 3].copy(), sim.data.qpos[a + 3:a + 7].copy()


def plate_faces(sim):
    """两块板的**内表面**世界位置（板心 - 法向×半厚）。"""
    m, d = sim.model, sim.data
    pts = {}
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not nm.startswith("plate_"):
            continue
        z_dir = d.geom_xmat[g].reshape(3, 3)[:, 2]
        pts[nm] = d.geom_xpos[g] - z_dir * m.geom_size[g][2]
    return pts


def channel(sim):
    """返回 (板缝中心, 缝宽, 方块相对缝中心沿闭合轴的偏移)。"""
    pts = list(plate_faces(sim).values())
    mid = (pts[0] + pts[1]) / 2
    width = abs(float((pts[0] - pts[1]) @ N))
    cube, _ = cube_state(sim)
    off = float((cube - mid) @ N)
    return mid, width, off


def site_z(sim):
    sid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    return float(sim.data.site_xpos[sid][2])


def align(sim, arm, slide, n_iter=3, verbose=False):
    """沿闭合轴平移末端，让方块回到板缝正中。"""
    for _ in range(n_iter):
        mid, width, off = channel(sim)
        if abs(off) < 4e-4:
            break
        arm = move_site(sim, -N * off, arm, slide, rounds=2, tol=0.0012)
        if verbose:
            print(f"      对中: 偏移 {off*1000:+.1f}mm -> 补偿")
    return arm


def approach(sim, open_mm, hover=0.07, n_down=8, verbose=False, align_each=True):
    open_s = open_mm / 1000.0
    sim.reset(TRAJ[0][:5], open_s, CUBE0.tolist())
    for i in range(200):
        sim.cmd(TRAJ[i][:5], open_s)
        sim.step()

    arm = TRAJ[199][:5].copy()
    arm[3:5] = ARM0[3:5]
    for _ in range(40):
        sim.cmd(arm, open_s)
        sim.step()

    # 抬到方块正上方（沿 +z），再对中
    for _ in range(4):
        dz = (SITE0[2] + hover) - site_z(sim)
        if abs(dz) < 8e-4:
            break
        arm = move_site(sim, np.array([0, 0, dz]), arm, open_s, rounds=4, tol=0.0012)
    for _ in range(15):
        sim.cmd(arm, open_s)
        sim.step()
    arm = align(sim, arm, open_s, verbose=verbose)

    # 竖直下降，每段之后重新对中
    for k in range(1, n_down + 1):
        arm = move_site(sim, np.array([0, 0, -hover / n_down]), arm, open_s,
                        rounds=3, tol=0.0010)
        for _ in range(12):
            sim.cmd(arm, open_s)
            sim.step()
        if align_each:
            arm = align(sim, arm, open_s, n_iter=2, verbose=verbose)
    for _ in range(10):
        sim.cmd(arm, open_s)
        sim.step()
    return arm


def run(open_mm=32.0, close_mm=28.0, lift=0.10, hold_s=3.0, steps=10,
        hover=0.07, verbose=True, mu=None, n_down=8):
    sim = SlideSim(SCENE)
    m, d = sim.model, sim.data
    if mu:
        for g in range(m.ngeom):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.startswith("plate_"):
                m.geom_friction[g] = [mu, 0.01, 0.001]

    arm = approach(sim, open_mm, hover=hover, n_down=n_down)
    cube, quat = cube_state(sim)
    pushed = float(np.linalg.norm(cube[:2] - CUBE0[:2]))
    tilt = quat_rp(quat)
    mid, width, off = channel(sim)
    z_err = ((SITE0[2]) - site_z(sim)) * 1000                # 下降到位误差
    if verbose:
        print(f"  下降完成: 末端 z 误差 {z_err:+.1f}mm  板缝 {width*1000:.1f}mm  "
              f"方块偏心 {off*1000:+.1f}mm")
        print(f"  方块被碰动 {pushed:.1f}mm  倾角 {tilt:+.1f}°  位置 {np.round(cube,4)}")

    # 合爪
    for k in range(1, 26):
        s = open_mm + (close_mm - open_mm) * k / 25
        sim.cmd(arm, s / 1000.0)
        sim.step()
    for _ in range(40):
        sim.cmd(arm, close_mm / 1000.0)
        sim.step()

    cube, quat = cube_state(sim)
    z0 = cube[2]
    slide_got = d.qpos[sim.qid[5]] * 1000
    f_before = normal_force(sim)
    if verbose:
        print(f"  合爪 {close_mm:.1f}mm -> 实际 {slide_got:.1f}mm  "
              f"板缝 {channel(sim)[1]*1000:.1f}mm  法向力合计 {f_before:.1f}N  "
              f"方块倾角 {quat_rp(quat):+.1f}°")
        for ci in range(d.ncon):
            c = d.contact[ci]
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
            if "cube" not in b1 + b2:
                continue
            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, ci, f6)
            print(f"    {b1}+{b2:26s} 相对中心 {np.round((c.pos-cube)*1000,1)} mm "
                  f"法向 {np.round(c.frame[:3],2)}  {abs(f6[0]):.2f}N")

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
            print(f"    抬 {h*1000:3.0f}mm -> 方块 z={z:.3f} 翻滚 {r:+5.1f}°  法向力 {f:5.1f}N")
        print(f"  停 {hold_s:.0f}s 后 z={z_hold:.3f}  峰值 {(peak-z0)*1000:+.0f}mm  "
              + ("✓ 空中保持" if z_hold - z0 > 0.05 else
                 ("~ 抬起但滑落" if peak - z0 > 0.05 else "✗ 没抓起")))
    return dict(peak=peak - z0, hold=z_hold - z0, force=f_before, slide=slide_got,
                pushed=pushed, tilt=tilt)


def scan():
    print("平板指面 + 闭环对中：合爪量扫描")
    print(" open  close  实际  夹持力  碰动  倾角   峰值   停3秒")
    best = None
    for open_mm, close_mm in ((32, 29), (32, 28), (32, 27), (32, 26),
                              (30, 26), (30, 25), (28, 25), (28, 24)):
        r = run(open_mm=open_mm, close_mm=close_mm, verbose=False)
        tag = "✓" if r["hold"] > 0.05 else ("~" if r["peak"] > 0.05 else ".")
        print(f" {open_mm:4.0f}  {close_mm:5.1f}  {r['slide']:5.1f}  {r['force']:6.1f}N"
              f"  {r['pushed']:4.1f}mm {r['tilt']:+5.1f}°  {r['peak']*1000:+6.0f}mm"
              f"  {r['hold']*1000:+6.0f}mm  {tag}")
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
