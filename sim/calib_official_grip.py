# -*- coding: utf-8 -*-
"""官方 hinge 夹爪：用数值 IK 把"指面中点"对到方块中心，再合爪抬臂测夹持。

跑法：D:/mujoco-env/Scripts/python.exe calib_official_grip.py
"""
import numpy as np
import mujoco

SCENE = "so101/scene_sort_official.xml"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
CUBE_HALF = 0.015


class Rig:
    def __init__(self, scene=SCENE):
        self.m = mujoco.MjModel.from_xml_path(scene)
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = 1.0 / (30 * 10)
        gd = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n)
        # 只用两侧真正的指面碰撞体（避开底座大 box）
        self.pads_f = [gd("fixed_jaw_box7")]
        self.pads_m = [gd("moving_jaw_box3")]
        self.qa = {n: self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                   for n in ARM + ["gripper"]}
        self.ci = {n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                   for n in ARM + ["gripper"]}
        self.cube = self.m.jnt_qposadr[mujoco.mj_name2id(
            self.m, mujoco.mjtObj.mjOBJ_JOINT, "block_green_free")]

    def set_arm(self, deg):
        for n, v in zip(ARM, deg):
            self.d.qpos[self.qa[n]] = np.deg2rad(v)

    def pad_mid(self):
        pf = np.mean([self.d.geom_xpos[i] for i in self.pads_f], axis=0)
        pm = np.mean([self.d.geom_xpos[i] for i in self.pads_m], axis=0)
        return (pf + pm) / 2

    def ik_to(self, target, iters=200, gain=0.6):
        """数值 IK：让指面中点到达 target（不动 gripper 关节）。"""
        deg = np.rad2deg([self.d.qpos[self.qa[n]] for n in ARM])
        for _ in range(iters):
            self.set_arm(deg)
            mujoco.mj_forward(self.m, self.d)
            e = target - self.pad_mid()
            if np.linalg.norm(e) < 0.0015:
                break
            J = np.zeros((3, 5))
            for k in range(5):
                probe = deg.copy()
                probe[k] += 0.5
                self.set_arm(probe)
                mujoco.mj_forward(self.m, self.d)
                J[:, k] = (self.pad_mid() - (target - e)) / np.deg2rad(0.5)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), e) * gain
            deg = deg + np.rad2deg(dq)
            for k in range(5):
                jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, ARM[k])
                lo, hi = self.m.jnt_range[jid]
                deg[k] = np.clip(deg[k], np.rad2deg(lo) + 1, np.rad2deg(hi) - 1)
        self.set_arm(deg)
        mujoco.mj_forward(self.m, self.d)
        return deg, np.linalg.norm(target - self.pad_mid())


def main():
    rig = Rig()
    for cube_xy in [(0.245, -0.195), (0.26, -0.19), (0.225, -0.21)]:
        print("\n=== 方块位置 %s" % (cube_xy,))
        best = (-9, None)
        for z_pad in (0.022, 0.027, 0.032):
            for close in (0.16, 0.20, 0.24):
                mujoco.mj_resetData(rig.m, rig.d)
                rig.d.qpos[rig.qa["gripper"]] = 1.5
                rig.d.qpos[rig.cube:rig.cube + 3] = [cube_xy[0], cube_xy[1], CUBE_HALF]
                rig.d.qpos[rig.cube + 3:rig.cube + 7] = [1, 0, 0, 0]
                mujoco.mj_forward(rig.m, rig.d)
                start = np.array([40.0, 50.0, -44.0, 82.0, -12.0])
                rig.set_arm(start)
                mujoco.mj_forward(rig.m, rig.d)
                deg, err = rig.ik_to(np.array([cube_xy[0], cube_xy[1], z_pad]))
                if err > 0.006:
                    continue
                z0 = rig.d.qpos[rig.cube + 2]
                for _ in range(120):     # 合爪
                    rig.d.ctrl[rig.ci["gripper"]] = close
                    for n, v in zip(ARM, deg):
                        rig.d.ctrl[rig.ci[n]] = np.deg2rad(v)
                    mujoco.mj_step(rig.m, rig.d)
                zc = rig.d.qpos[rig.cube + 2]
                up = deg.copy()
                up[1] += 16.0
                for _ in range(200):
                    rig.d.ctrl[rig.ci["gripper"]] = close
                    for n, v in zip(ARM, up):
                        rig.d.ctrl[rig.ci[n]] = np.deg2rad(v)
                    mujoco.mj_step(rig.m, rig.d)
                rise = rig.d.qpos[rig.cube + 2] - z0
                print("  指面z=%.0f close=%.2f ikerr=%.1fmm -> 抬升 %.0fmm" % (
                    z_pad * 1000, close, err * 1000, rise * 1000))
                if rise > best[0]:
                    best = (rise, (z_pad, close))
        if best[1]:
            print("  最佳: 指面z=%.0fmm close=%.2f 抬升 %.0fmm %s" % (
                best[1][0] * 1000, best[1][1], best[0] * 1000,
                "✓" if best[0] > 0.04 else "✗"))


if __name__ == "__main__":
    main()
