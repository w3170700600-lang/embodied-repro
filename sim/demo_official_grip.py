# -*- coding: utf-8 -*-
"""官方 hinge 夹爪的形态演示：下探 → 合爪 → 张开，双视角（3/4 + 俯视）。

只为看建模效果，不做抬升搬运（夹持物理仍在标定）。
跑法：D:/mujoco-env/Scripts/python.exe demo_official_grip.py
"""
import os
import shutil
import subprocess
import tempfile

import cv2
import mujoco
import numpy as np

import calib_official_grip as C

FFMPEG = r"D:\tools\ffmpeg\bin\ffmpeg.exe"
OUT = "out/官方夹爪_开合演示.mp4"
FPS = 30
CUBE_XY = (0.26, -0.15)


class Rig2(C.Rig):
    def __init__(self):
        super().__init__()
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

    def pad_mid(self):
        return self.d.site_xpos[self.sid].copy()


def render(ren, d, lookat, dist, az, el):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth, cam.elevation = az, el
    ren.update_scene(d, camera=cam)
    return ren.render()


def main():
    rig = Rig2()
    m, d = rig.m, rig.d

    mujoco.mj_resetData(m, d)
    d.qpos[rig.qa["gripper"]] = 1.5
    d.qpos[rig.cube:rig.cube + 3] = [CUBE_XY[0], CUBE_XY[1], 0.015]
    d.qpos[rig.cube + 3:rig.cube + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    rig.set_arm(np.array([40.0, 50.0, -44.0, 82.0, -12.0]))
    mujoco.mj_forward(m, d)
    deg, err = rig.ik_to(np.array([CUBE_XY[0], CUBE_XY[1], 0.010]))
    print("ikerr %.1fmm" % (err * 1000))

    ren = mujoco.Renderer(m, 480, 480)
    look = [CUBE_XY[0], CUBE_XY[1], 0.035]
    tmpd = tempfile.mkdtemp(prefix="officialgrip_")

    frames = []
    # 1) 张开 45 帧
    for _ in range(45):
        d.ctrl[rig.ci["gripper"]] = 1.5
        for n, v in zip(C.ARM, deg):
            d.ctrl[rig.ci[n]] = np.deg2rad(v)
        mujoco.mj_step(m, d)
        frames.append(("open", 1.5))
    # 2) 合爪 60 帧
    for i in range(60):
        ang = 1.5 + (0.0 - 1.5) * (i + 1) / 60.0
        d.ctrl[rig.ci["gripper"]] = ang
        for n, v in zip(C.ARM, deg):
            d.ctrl[rig.ci[n]] = np.deg2rad(v)
        mujoco.mj_step(m, d)
        frames.append(("close", ang))
    # 3) 闭合保持 30 帧
    for _ in range(30):
        d.ctrl[rig.ci["gripper"]] = 0.0
        for n, v in zip(C.ARM, deg):
            d.ctrl[rig.ci[n]] = np.deg2rad(v)
        mujoco.mj_step(m, d)
        frames.append(("hold", 0.0))

    # 重放（按记录的 ctrl 序列无法回退状态，改为按同一序列重算并逐帧渲染）
    mujoco.mj_resetData(m, d)
    d.qpos[rig.qa["gripper"]] = 1.5
    d.qpos[rig.cube:rig.cube + 3] = [CUBE_XY[0], CUBE_XY[1], 0.015]
    d.qpos[rig.cube + 3:rig.cube + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)

    for i, (phase, ang) in enumerate(frames):
        d.ctrl[rig.ci["gripper"]] = ang
        for n, v in zip(C.ARM, deg):
            d.ctrl[rig.ci[n]] = np.deg2rad(v)
        mujoco.mj_step(m, d)
        a = render(ren, d, look, 0.22, 205, -18)
        b = render(ren, d, look, 0.30, 90, -88)
        cv2.putText(a, "3/4 view | jaw %.0f deg" % np.rad2deg(d.qpos[rig.qa["gripper"]]),
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(b, "top view", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(os.path.join(tmpd, "f%05d.png" % i),
                    cv2.cvtColor(np.hstack([a, b]), cv2.COLOR_RGB2BGR))

    r = subprocess.run([FFMPEG, "-y", "-framerate", str(FPS),
                        "-i", os.path.join(tmpd, "f%05d.png"),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
                        "-pix_fmt", "yuv420p", OUT],
                       capture_output=True, text=True)
    shutil.rmtree(tmpd, ignore_errors=True)
    print("完成:", OUT if r.returncode == 0 else r.stderr[-300:])


if __name__ == "__main__":
    main()
