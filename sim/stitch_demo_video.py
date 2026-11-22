# -*- coding: utf-8 -*-
"""把 VLA 示教数据集 npz 里的相机图像拼成示教视频（喂给 VLA 的第一人称画面）。

帧由 OpenCV 标注并导出 PNG，最终用系统 ffmpeg 编码 h264。

D:/smolvla-env/Scripts/python.exe stitch_demo_video.py
"""
import json
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

SRC = r"C:\Users\86188\WorkBuddy\2026-11-05-15-07-48\mujoco-sim\out\vla_sim_dataset"
DST = r"C:\Users\86188\WorkBuddy\2026-11-05-15-07-48\mujoco-sim\out"
FFMPEG = r"D:\tools\ffmpeg\bin\ffmpeg.exe"
FPS = 30
SCALE = 4  # 96 -> 384

meta = json.load(open(os.path.join(SRC, "meta.json"), encoding="utf-8"))
picked = {}
for e in meta["episodes"]:
    picked.setdefault(e["color"], e)

for color, e in picked.items():
    ep_id = e["id"]
    z = np.load(os.path.join(SRC, "ep%03d.npz" % ep_id))
    imgs = z["images"]
    T = len(imgs)
    out_path = os.path.join(DST, "示教_%s_ep%03d.mp4" % (color, ep_id))
    W, H = imgs[0].shape[1] * SCALE, imgs[0].shape[0] * SCALE

    tmpd = tempfile.mkdtemp(prefix="demo_%s_" % color)
    for i in range(T):
        frame = cv2.cvtColor(imgs[i], cv2.COLOR_RGB2BGR)
        frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_NEAREST)
        state = z["states"][i] if "states" in z else None
        txt = "EP%03d %s cube -> %s bin | frame %d/%d" % (
            ep_id, color.upper(), color, i + 1, T)
        if state is not None and len(state) >= 6:
            txt += " | gripper %.2fmm" % state[5]
        cv2.rectangle(frame, (0, 0), (W, 34), (0, 0, 0), -1)
        cv2.putText(frame, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(tmpd, "f%05d.png" % i), frame)

    r = subprocess.run(
        [FFMPEG, "-y", "-framerate", str(FPS),
         "-i", os.path.join(tmpd, "f%05d.png"),
         "-c:v", "libx264", "-preset", "fast", "-crf", "23",
         "-pix_fmt", "yuv420p", out_path],
        capture_output=True, text=True)
    shutil.rmtree(tmpd, ignore_errors=True)
    if r.returncode == 0:
        print("完成:", out_path, "%d 帧" % T, "%.1fMB" % (
            os.path.getsize(out_path) / 1048576))
    else:
        print("ffmpeg 失败:", r.stderr[-500:])
