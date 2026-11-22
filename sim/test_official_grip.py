# -*- coding: utf-8 -*-
"""官方 Menagerie hinge 夹爪的夹持能力测试。

把方块放在爪尖正中（相对 gripperframe 站点），合爪→抬臂，扫几个偏移看能否夹住。
跑法：D:/mujoco-env/Scripts/python.exe test_official_grip.py
"""
import numpy as np
import mujoco

SCENE = "so101/scene_grip_official.xml"
DATA = "out/vla_sim_dataset/ep002.npz"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def run(m, d, arm_deg, offset, open_ang=1.5, close_ang=0.05, verbose=False):
    def qa(n):
        return m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]

    def ci(n):
        return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)

    mujoco.mj_resetData(m, d)
    for n, v in zip(ARM, arm_deg):
        d.qpos[qa(n)] = np.deg2rad(v)
    d.qpos[qa("gripper")] = open_ang
    mujoco.mj_forward(m, d)

    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    tip = d.site_xpos[sid].copy()
    cj = qa("block_free")
    d.qpos[cj:cj + 3] = tip + np.asarray(offset)
    d.qpos[cj + 3:cj + 7] = [1, 0, 0, 0]
    d.qvel[cj:cj + 6] = 0
    mujoco.mj_forward(m, d)
    z0 = d.qpos[cj + 2]

    for _ in range(60):
        d.ctrl[ci("gripper")] = open_ang
        for k, nm in enumerate(ARM):
            d.ctrl[ci(nm)] = np.deg2rad(arm_deg[k])
        mujoco.mj_step(m, d)

    for _ in range(150):
        d.ctrl[ci("gripper")] = close_ang
        for k, nm in enumerate(ARM):
            d.ctrl[ci(nm)] = np.deg2rad(arm_deg[k])
        mujoco.mj_step(m, d)
    z_closed = d.qpos[cj + 2]

    lifted = np.array(arm_deg, float).copy()
    lifted[1] += 15.0
    for _ in range(180):
        d.ctrl[ci("gripper")] = close_ang
        for k, nm in enumerate(ARM):
            d.ctrl[ci(nm)] = np.deg2rad(lifted[k])
        mujoco.mj_step(m, d)
    z_lift = d.qpos[cj + 2]
    if verbose:
        print("    z0=%.3f closed=%.3f lift=%.3f" % (z0, z_closed, z_lift))
    return z_lift - z0


def main():
    z = np.load(DATA)
    states = z["states"]
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)

    arm_deg = states[250][:5]
    print("臂姿(deg):", np.round(arm_deg, 1), "  夹爪关节范围:", m.jnt_range[
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")])

    best = (-1, None)
    for dz in (0.0, -0.005, -0.010, -0.015):
        for dy in (-0.004, 0.0, 0.004):
            off = (0.0, dy, dz)
            rise = run(m, d, arm_deg, off)
            print("  offset dy=%+.0fmm dz=%+.0fmm -> 抬升 %+.1fmm" %
                  (dy * 1000, dz * 1000, rise * 1000))
            if rise > best[0]:
                best = (rise, off)
    print("\n最佳: offset %s 抬升 %.1fmm  %s" % (
        best[1], best[0] * 1000, "✓ 能夹住" if best[0] > 0.04 else "✗ 夹不住"))


if __name__ == "__main__":
    main()
