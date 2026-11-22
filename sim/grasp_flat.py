"""平板指面的抓取测试。

和 grasp_slide5 的区别：合爪量可扫（平板贴面后"刚好接触"的 slide 值变了），
并且会打印接触点分布——用来确认接触真的落在方块**侧面**而不是顶棱。
"""
import argparse

import mujoco
import numpy as np

from grasp_slide import SlideSim
from grasp_slide5 import move_site, normal_force, quat_rp

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
CUBE = [0.245, -0.195, 0.017]
SCENE = "so101/scene_task_slide_flat.xml"


def cube_pos(sim):
    j = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    a = sim.model.jnt_qposadr[j]
    return sim.data.qpos[a:a + 3].copy(), sim.data.qpos[a + 3:a + 7].copy()


def contacts(sim, cube):
    """列出方块与两爪的接触：位置（相对方块中心）、法向、法向力。"""
    m, d = sim.model, sim.data
    rows = []
    for ci in range(d.ncon):
        c = d.contact[ci]
        b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
        b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
        pair = f"{b1}+{b2}"
        if "cube" not in pair:
            continue
        f6 = np.zeros(6)
        mujoco.mj_contactForce(m, d, ci, f6)
        rows.append((pair, (c.pos - cube) * 1000, c.frame[:3].copy(), abs(f6[0])))
    return rows


def reach_grasp(sim, open_mm, close_from=232, steps=25, settle=45):
    """回放到抓取位并合爪（合到 open_mm 指定的值）。"""
    sim.reset(TRAJ[0][:5], open_mm / 1000.0, CUBE)
    for i in range(close_from):
        sim.cmd(TRAJ[i][:5], open_mm / 1000.0)
        sim.step()
    arm = TRAJ[close_from - 1][:5].copy()
    for _ in range(settle):                 # 先停稳（示教里也有这个停顿）
        sim.cmd(arm, open_mm / 1000.0)
        sim.step()
    for k in range(1, steps + 1):
        sim.cmd(arm, open_mm / 1000.0)      # 目标就是 open_mm，下面再单独合爪
        sim.step()
    return arm


def run(open_mm=36.0, close_mm=22.0, lift=0.10, hold_s=3.0, steps=8, verbose=True):
    sim = SlideSim(SCENE)
    m, d = sim.model, sim.data
    arm = reach_grasp(sim, open_mm)
    # 合爪
    for k in range(1, 26):
        s = open_mm + (close_mm - open_mm) * k / 25
        sim.cmd(arm, s / 1000.0)
        sim.step()
    for _ in range(40):
        sim.cmd(arm, close_mm / 1000.0)
        sim.step()
    cube, quat = cube_pos(sim)
    z0 = cube[2]
    slide_got = d.qpos[sim.qid[5]] * 1000
    f_before = normal_force(sim)
    cls = contacts(sim, cube)
    if verbose:
        print(f"  合爪指令 {close_mm:.1f}mm -> 实际 {slide_got:.1f}mm   法向力合计 {f_before:.1f}N")
        print(f"  方块 {np.round(cube,4)}  接触 {len(cls)} 个")
        for pair, rel, nrm, f in cls:
            print(f"    {pair:30s} 相对中心 {np.round(rel,1)} mm  法向 {np.round(nrm,2)}  力 {f:.2f}N")

    trace = []
    for k in range(1, steps + 1):
        arm = move_site(sim, np.array([0, 0, lift / steps]), arm, close_mm / 1000.0, rounds=3)
        for _ in range(10):
            sim.cmd(arm, close_mm / 1000.0)
            sim.step()
        c, q = cube_pos(sim)
        trace.append((k * lift / steps, c[2], quat_rp(q), normal_force(sim)))
    for _ in range(int(hold_s * 30)):
        sim.cmd(arm, close_mm / 1000.0)
        sim.step()
    z_hold = cube_pos(sim)[0][2]
    peak = max(t[1] for t in trace)
    if verbose:
        for h, z, r, f in trace:
            print(f"    抬 {h*1000:3.0f}mm -> 方块 z={z:.3f} 翻滚 {r:+5.1f}°  法向力 {f:5.1f}N")
        print(f"  停 {hold_s:.0f}s 后 z={z_hold:.3f}   峰值抬升 {(peak-z0)*1000:+.0f}mm   "
              + ("✓ 空中保持" if z_hold - z0 > 0.05 else ("~ 抬起但滑落" if peak - z0 > 0.05 else "✗ 没抓起")))
    return dict(peak=peak - z0, hold=z_hold - z0, force=f_before, slide=slide_got)


def scan():
    print("合爪量扫描（平板指面）")
    print(" close  实际slide  夹持法向力  峰值抬升  停3秒后")
    best = None
    for close in (23.0, 22.0, 21.0, 20.0, 19.0, 18.0, 17.0):
        r = run(close_mm=close, verbose=False)
        tag = "✓" if r["hold"] > 0.05 else ("~" if r["peak"] > 0.05 else ".")
        print(f" {close:5.1f}  {r['slide']:8.1f}   {r['force']:8.1f}N  "
              f"{r['peak']*1000:+7.0f}mm  {r['hold']*1000:+7.0f}mm  {tag}")
        if best is None or r["hold"] > best[1]["hold"]:
            best = (close, r)
    print(f"\n最好的一组: 合爪 {best[0]:.1f}mm -> 保持 {best[1]['hold']*1000:+.0f}mm")
    return best[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--close", type=float, default=None)
    ap.add_argument("--hold", type=float, default=3.0)
    a = ap.parse_args()
    if a.close is None:
        b = scan()
        print(f"\n== 详细看合爪 {b:.1f}mm 这一组 ==")
        run(close_mm=b, hold_s=a.hold)
    else:
        run(close_mm=a.close, hold_s=a.hold)
