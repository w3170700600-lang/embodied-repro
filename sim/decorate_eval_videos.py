# -*- coding: utf-8 -*-
"""给评测视频加统一的标题条与结论条，便于并排对比。

左侧顶部写「方案 · 条件」，底部写结论与关键指标；成功绿、失败橙。
"""
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = "D:/tools/ffmpeg/bin/ffmpeg.exe"
FONT = "C:/Windows/Fonts/simhei.ttf"
FPS = 30


def cn(img, xy, text, size, color):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(xy, text, font=ImageFont.truetype(FONT, size),
                             fill=color[::-1])
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def decorate(src, dst, title, verdict, ok, metrics):
    cap = cv2.VideoCapture(src)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    bar_t, bar_b = 46, 42
    out_h = h + bar_t + bar_b
    tmp = dst + ".avi"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (w, out_h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        canvas = np.full((out_h, w, 3), 22, np.uint8)
        canvas[bar_t:bar_t + h] = frame
        canvas = cn(canvas, (14, 8), title, 22, (235, 235, 235))
        col = (120, 255, 120) if ok else (80, 200, 255)
        canvas = cn(canvas, (14, bar_t + h + 6), verdict, 22, col)
        canvas = cn(canvas, (w - 300, bar_t + h + 6), metrics, 19, (170, 175, 180))
        vw.write(canvas)
    cap.release()
    vw.release()
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", tmp,
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", dst],
                   capture_output=True)
    os.remove(tmp)
    print("done ->", dst)


if __name__ == "__main__":
    jobs = [
        ("out/评测_真机噪声15_成功.mp4", "out/评测1_真机噪声_成功.mp4",
         "混合方案 · 传感器噪声 σ=15（典型真机水平）",
         "结果：抓取并放入红盒　√", True, "落盒偏差 9.7mm · 感知 0.7mm"),
        ("out/评测_极端噪声25_成功.mp4", "out/评测2_极端噪声_成功.mp4",
         "混合方案 · 传感器噪声 σ=25（极端）",
         "结果：抓取并放入红盒　√", True, "落盒偏差 15.8mm · 感知 1.2mm"),
        ("out/评测_纯VLA对照_失败.mp4", "out/评测3_纯VLA对照_失败.mp4",
         "纯 VLA 对照 · 关闭感知接管",
         "结果：方块留在桌上　×", False, "落盒偏差 106.0mm"),
    ]
    for src, dst, t, v, ok, m in jobs:
        if not os.path.exists(src):
            print("skip", src)
            continue
        decorate(src, dst, t, v, ok, m)
