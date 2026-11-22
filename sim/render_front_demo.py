# -*- coding: utf-8 -*-
"""回放已录示教数据，用"俯视 + 正面(对齐真机第三人称机位)"双机位渲染对比视频。

真机线是 observation.images.front（640x480 固定第三人称相机），本脚本在
MuJoCo 里复刻同款机位：桌子正前方、约 30° 俯角、框住整条臂 + 工作区。

跑法（先预览机位再出片）：
    D:/smolvla-env/Scripts/python.exe render_front_demo.py --preview
    D:/smolvla-env/Scripts/python.exe render_front_demo.py --ep 2
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile

import cv2
import mujoco
import numpy as np

import retarget as R
from grasp_slide import SlideSim
from random_sort import ORDER, PARK, qadr, set_block

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "so101/scene_sort_cube30.xml")
SRC = os.path.join(HERE, "out", "vla_sim_dataset")
FFMPEG = r"D:\tools\ffmpeg\bin\ffmpeg.exe"
FPS = 30

R.SCENE = "so101/scene_task_grip6.xml"

# 正面机位（对齐真机：正前方固定，看到整条臂 + 方块区 + 盒子行）
FRONT = dict(lookat=[0.24, -0.12, 0.02], distance=0.60,
             azimuth=140, elevation=-22)
TOP = dict(lookat=[0.24, -0.15, 0.0], distance=0.55,
           azimuth=90, elevation=-90)
VW, VH = 640, 480


def render(sim, ren, params):
    mujoco.mj_forward(sim.model, sim.data)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = params["lookat"]
    cam.distance = params["distance"]
    cam.azimuth = params["azimuth"]
    cam.elevation = params["elevation"]
    ren.update_scene(sim.data, camera=cam)
    return ren.render()


def label(img, txt):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=2)
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()

    z = np.load(os.path.join(SRC, "ep%03d.npz" % a.ep))
    meta = json.load(open(os.path.join(SRC, "meta.json"), encoding="utf-8"))
    color = next(e["color"] for e in meta["episodes"] if e["id"] == a.ep)
    states = z["states"]
    T = len(states)
    print("ep%03d %s %d 帧" % (a.ep, color, T))

    sim = SlideSim(SCENE, cube_joint="block_%s_free" % color)
    ren = mujoco.Renderer(sim.model, VH, VW)
    m, d = sim.model, sim.data

    # 复现初始状态：臂到首帧关节，方块放回首帧记录位置，其余停靠
    mujoco.mj_resetData(m, d)
    s0 = states[0]
    d.qpos[sim.qid[:5]] = np.deg2rad(s0[:5])
    d.ctrl[sim.cid[:5]] = np.deg2rad(s0[:5])
    d.qpos[sim.qid[5]] = s0[5] / 1000.0
    d.ctrl[sim.cid[5]] = s0[5] / 1000.0
    ca = qadr(m, color)
    d.qpos[ca:ca + 3] = s0[6:9]
    d.qpos[ca + 3:ca + 7] = [1, 0, 0, 0]
    for c in ORDER:
        if c != color:
            set_block(sim, c, None, parked=True)
    mujoco.mj_forward(m, d)

    if a.preview:
        top = label(render(sim, ren, TOP), "TOP (training view)")
        front = label(render(sim, ren, FRONT), "FRONT (real-robot aligned)")
        both = np.vstack([top, front])
        cv2.imwrite(os.path.join(HERE, "out", "front_preview.png"),
                    cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
        print("预览 -> out/front_preview.png")
        return

    tmpd = tempfile.mkdtemp(prefix="frontdemo_")
    sid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    for i in range(T):
        s = states[i]
        sim.cmd(s[:5], s[5] / 1000.0)
        sim.step()
        top = label(render(sim, ren, TOP), "TOP view | EP%03d %s | %d/%d"
                    % (a.ep, color, i + 1, T))
        front = label(render(sim, ren, FRONT), "FRONT view (real-robot aligned)")

        # 画中画：跟随夹爪的特写，让开合看清
        gp = sim.data.site_xpos[sid].copy()
        close = render(sim, ren, dict(lookat=gp + np.array([0, 0, 0.025]),
                                      distance=0.22, azimuth=135, elevation=-12))
        close = cv2.resize(close, (240, 180), interpolation=cv2.INTER_AREA)
        cv2.rectangle(close, (0, 0), (239, 179), (255, 255, 255), 1)
        cv2.putText(close, "gripper close-up", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        front[VH - 186:VH - 6, VW - 246:VW - 6] = close

        cv2.putText(top, "gripper fix v4", (VW - 150, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(tmpd, "f%05d.png" % i),
                    cv2.cvtColor(np.vstack([top, front]), cv2.COLOR_RGB2BGR))

    out = os.path.join(HERE, "out", "示教_正面机位_ep%03d_%s_v5.mp4" % (a.ep, color))
    r = subprocess.run(
        [FFMPEG, "-y", "-framerate", str(FPS),
         "-i", os.path.join(tmpd, "f%05d.png"),
         "-c:v", "libx264", "-preset", "fast", "-crf", "23",
         "-pix_fmt", "yuv420p", out],
        capture_output=True, text=True)
    shutil.rmtree(tmpd, ignore_errors=True)
    if r.returncode == 0:
        print("完成:", out, "%.1fMB" % (os.path.getsize(out) / 1048576))
    else:
        print("ffmpeg 失败:", r.stderr[-400:])


if __name__ == "__main__":
    main()
