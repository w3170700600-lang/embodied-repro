"""平板指面 + 姿态保持抬升：最终的夹持验证。

三处和之前不同
--------------
1. 手臂直接用抓取姿态置位（跳过接近，先只验证"夹 + 抬"）；
2. 抬升用 ToolIK 同时锁住"末端位置 + 工具 +x 朝向"，避免爪子边升边转；
3. 合爪量按"板缝 = 40.1 − (open − slide)"换算，不再拿 slide 直接当缝宽。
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
CUBE0 = np.array(G["cube"])
ARM0 = np.array(G["arm_deg"])
SITE0 = np.array(G["site"])
N = np.array(G["n"])
CUBE_Q = np.array(G["cube_quat"])


def cube_state(sim):
    j = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    a = sim.model.jnt_qposadr[j]
    return sim.data.qpos[a:a + 3].copy(), sim.data.qpos[a + 3:a + 7].copy()


def plate_gap(sim):
    m, d = sim.model, sim.data
    pts = []
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not nm.startswith("plate_"):
            continue
        z = d.geom_xmat[g].reshape(3, 3)[:, 2]
        pts.append(d.geom_xpos[g] - z * m.geom_size[g][2])
    return abs(float((pts[0] - pts[1]) @ N))


def grasp_frame_axis(sim, ik):
    """抓取姿态下工具 +x 的世界方向（两指方向）。"""
    _, R = ik.fk(ARM0, 0.0)
    return R.copy()


def run(open_mm=32.0, close_mm=19.0, lift=0.10, hold_s=3.0, steps=12,
        up_first=0.012, mu=None, verbose=True):
    sim = SlideSim(SCENE)
    m, d = sim.model, sim.data
    if mu:
        for g in range(m.ngeom):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.startswith("plate_"):
                m.geom_friction[g] = [mu, 0.01, 0.001]

    ik = ToolIK(sim)
    R_target = grasp_frame_axis(sim, ik)

    sim.reset(ARM0, open_mm / 1000.0, CUBE0.tolist(), cube_quat=CUBE_Q.tolist())
    for _ in range(60):
        sim.cmd(ARM0, open_mm / 1000.0)
        sim.step()
    c0, q0 = cube_state(sim)
    if verbose:
        print(f"起始: 板缝 {plate_gap(sim)*1000:.1f}mm  方块 z={c0[2]:.4f} "
              f"倾角 {quat_rp(q0):+.1f}°  碰动 {np.linalg.norm(c0[:2]-CUBE0[:2])*1000:.1f}mm")

    # 合爪
    for k in range(1, 26):
        sim.cmd(ARM0, (open_mm + (close_mm - open_mm) * k / 25) / 1000.0)
        sim.step()
    for _ in range(50):
        sim.cmd(ARM0, close_mm / 1000.0)
        sim.step()

    cube, quat = cube_state(sim)
    z0 = cube[2]
    fn = normal_force(sim)
    gap = plate_gap(sim)
    if verbose:
        print(f"合爪 {close_mm:.1f}: 板缝 {gap*1000:.1f}mm  法向力 {fn:.1f}N  "
              f"方块倾角 {quat_rp(quat):+.1f}°  slide {d.qpos[sim.qid[5]]*1000:.1f}mm")
        for ci in range(d.ncon):
            c = d.contact[ci]
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
            if "cube" not in b1 + b2:
                continue
            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, ci, f6)
            print(f"   {b1}+{b2:24s} 相对中心 {np.round((c.pos-cube)*1000,1)} mm "
                  f"{abs(f6[0]):.2f}N")

    site_now = d.site_xpos[ik.sid].copy()
    # 先竖直上移一小段脱离桌面（防止方块蹭桌）
    arm, err = ik.move(sim, site_now + np.array([0, 0, up_first]), R_target,
                       close_mm / 1000.0, ticks=18, rounds=3)
    if verbose:
        print(f"  脱离桌面 {up_first*1000:.0f}mm -> 定位误差 {err*1000:.1f}mm  "
              f"方块 z={cube_state(sim)[0][2]:.4f}")

    trace = []
    for k in range(1, steps + 1):
        tgt = site_now + np.array([0, 0, up_first + lift * k / steps])
        arm, err = ik.move(sim, tgt, R_target, close_mm / 1000.0, ticks=16, rounds=2)
        for _ in range(8):
            sim.cmd(arm, close_mm / 1000.0)
            sim.step()
        c, q = cube_state(sim)
        trace.append((up_first + lift * k / steps, c[2], quat_rp(q), normal_force(sim), err))
    for _ in range(int(hold_s * 30)):
        sim.cmd(arm, close_mm / 1000.0)
        sim.step()
    z_hold = cube_state(sim)[0][2]
    peak = max(t[1] for t in trace)
    if verbose:
        for h, z, r, f, e in trace:
            print(f"  抬 {h*1000:4.0f}mm -> 方块 z={z:.3f} 翻滚 {r:+5.1f}°  "
                  f"法向力 {f:5.1f}N  定位误差 {e*1000:.1f}mm")
        print(f"停 {hold_s:.0f}s 后 z={z_hold:.3f}  峰值 {(peak-z0)*1000:+.0f}mm  "
              + ("✓ 空中保持" if z_hold - z0 > 0.05 else
                 ("~ 抬起但滑落" if peak - z0 > 0.05 else "✗ 没抓起")))
    return dict(peak=peak - z0, hold=z_hold - z0, force=fn, gap=gap)


def scan():
    print("平板指面 + 姿态保持抬升")
    print(" close  板缝  夹持力   峰值   停3秒")
    best = None
    for close_mm in (23.0, 22.0, 21.0, 20.0, 19.0, 18.0):
        r = run(close_mm=close_mm, verbose=False)
        tag = "✓" if r["hold"] > 0.05 else ("~" if r["peak"] > 0.05 else ".")
        print(f" {close_mm:5.1f}  {r['gap']*1000:5.1f}  {r['force']:6.1f}N"
              f"  {r['peak']*1000:+6.0f}mm {r['hold']*1000:+6.0f}mm  {tag}")
        if best is None or r["hold"] > best[1]["hold"]:
            best = (close_mm, r)
    print(f"\n最好: close={best[0]:.1f} -> 保持 {best[1]['hold']*1000:+.0f}mm")
    return best[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--close", type=float, default=None)
    ap.add_argument("--open", type=float, default=32.0)
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--hold", type=float, default=3.0)
    a = ap.parse_args()
    if a.close is None:
        c = scan()
        print(f"\n== 详细看 close={c:.1f} ==")
        run(close_mm=c, open_mm=a.open, hold_s=a.hold)
    else:
        run(close_mm=a.close, open_mm=a.open, hold_s=a.hold, mu=a.mu)
