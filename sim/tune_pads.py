"""爪垫参数扫描：重建设置 + 测 7×7 定位容忍度，找最好的一组。

用法：python tune_pads.py
"""
import json
import subprocess
import sys

import mujoco
import numpy as np

from sim_env import SO101Sim

TRAJ = "out/replay_ep12_q.npy"
BASE = np.array([0.245, -0.195])


def rebuild(sep, pad_half, out_scene, src="so101/scene_task.xml"):
    """按给定间距/尺寸重建带爪垫的场景。"""
    import probe_pads2 as P
    env = SO101Sim()
    traj = np.load(TRAJ).astype(float)
    env.reset(q_deg=traj[0], cube_xyz=[0.245, -0.195, 0.02])
    for i in range(P.FRAME + 1):
        env.set_action_deg(traj[i])
        env.step()
    m, d = env.model, env.data
    c = env.cube_pos().copy()
    cf, cm = [], []
    for k in range(d.ncon):
        ct = d.contact[k]
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[ct.geom1]) or ""
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[ct.geom2]) or ""
        if "cube" not in n1 + n2:
            continue
        if n1 == "gripper" or n2 == "gripper":
            cf.append(ct.pos)
        if n1 == "moving_jaw_so101_v1" or n2 == "moving_jaw_so101_v1":
            cm.append(ct.pos)
    cf, cm = np.mean(cf, axis=0), np.mean(cm, axis=0)
    n = cm - cf
    n /= np.linalg.norm(n)
    out = {}
    for body, sign in (("gripper", -1), ("moving_jaw_so101_v1", +1)):
        pw = c + sign * (sep / 2) * n
        pw[2] = c[2]
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        bR = d.xmat[bid].reshape(3, 3)
        out[body] = dict(pos=(bR.T @ (pw - d.xpos[bid])).tolist(),
                         normal=(bR.T @ (sign * n)).tolist())
    with open("out/pads_tmp.json", "w", encoding="utf-8") as f:
        json.dump(out, f)

    # 用 MjSpec 生成场景
    spec = mujoco.MjSpec.from_file(src)
    for body_name, info in out.items():
        b = [x for x in spec.bodies if x.name == body_name][0]
        p = np.array(info["pos"], float)
        nn = np.array(info["normal"], float)
        nn /= np.linalg.norm(nn)
        from gripper_pads import quat_from_z
        g = b.add_geom()
        g.name = f"pad_{body_name}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [pad_half, pad_half, 0.001]
        g.pos = (p + nn * 0.001).tolist()
        g.quat = quat_from_z(nn).tolist()
        g.condim = 6
        g.friction = [1.5, 0.005, 0.0001]
        g.rgba = [0.15, 0.75, 0.95, 1.0]
    spec.compile()
    spec.to_file(out_scene)
    return out_scene


def score(scene, traj, span=0.012, step=0.004):
    ok = 0
    tot = 0
    for dx in np.arange(-span, span + 1e-9, step):
        for dy in np.arange(-span, span + 1e-9, step):
            e = SO101Sim(scene=scene)
            b = BASE + np.array([dx, dy])
            e.reset(q_deg=traj[0], cube_xyz=[b[0], b[1], 0.02])
            zs = []
            for q in traj:
                e.set_action_deg(q)
                e.step()
                zs.append(e.cube_pos()[2])
            ok += (max(zs) - 0.02) > 0.04
            tot += 1
    return ok, tot


def main():
    traj = np.load(TRAJ).astype(float)
    print(f"{'间距mm':>7}{'板半长mm':>9}{'成功':>7}")
    best = None
    for sep in (0.016, 0.018, 0.020, 0.022, 0.024, 0.026):
        for ph in (0.006, 0.007):
            scene = f"so101/_tune_{int(sep*1000)}_{int(ph*1000)}.xml"
            rebuild(sep, ph, scene)
            ok, tot = score(scene, traj)
            print(f"{sep*1000:7.0f}{ph*1000:9.0f}{ok:5d}/{tot}")
            if best is None or ok > best[0]:
                best = (ok, sep, ph, scene)
    print(f"\n最佳: 间距 {best[1]*1000:.0f}mm 板半长 {best[2]*1000:.0f}mm -> {best[0]}/49")


if __name__ == "__main__":
    main()
