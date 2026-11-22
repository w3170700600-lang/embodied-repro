# -*- coding: utf-8 -*-
"""采集分类搬运视频：红/绿/蓝各一集 + 三宫格合集。

机位用 `front`（正面第三人称，与真机一致），720×720。
顶部叠中文任务说明，右下角叠当集指标（合爪推移 / 落盒偏差）。

用法：
  D:/mujoco-env/Scripts/python.exe make_sort_videos.py            # 三个单集
  D:/mujoco-env/Scripts/python.exe make_sort_videos.py --grid     # 额外拼三宫格
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from phys_demo import FFMPEG, run

CN = {"red": "红色", "green": "绿色", "blue": "蓝色"}
FONT = "C:/Windows/Fonts/simhei.ttf"
SIZE = 720


_LUT = np.array([min(255, int(255 * (i / 255.0) ** 0.80)) for i in range(256)], np.uint8)


def cn(img, xy, text, size=22, color=(255, 255, 255)):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(xy, text, font=ImageFont.truetype(FONT, size),
                             fill=color[::-1])
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def render_one(color, seed, out, tag=None):
    """跑一集并编码。tag 用来在画面上标第几集。"""
    tmp = tempfile.mkdtemp(prefix="sortvid_")
    fi = [0]

    def sink(img):
        bgr = cv2.LUT(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), _LUT)
        h, w = bgr.shape[:2]
        cv2.rectangle(bgr, (0, 0), (w, 46), (22, 24, 28), -1)
        bgr = cn(bgr, (14, 8), "任务：把%s方块放进%s盒子" % (CN[color], CN[color]), 21)
        if tag:
            bgr = cn(bgr, (w - 96, 10), tag, 18, (150, 160, 170))
        cv2.rectangle(bgr, (0, h - 34), (w, h), (22, 24, 28), -1)
        bgr = cn(bgr, (14, h - 30), "物理引擎真实接触 · 正面第三人称机位", 15, (140, 150, 160))
        cv2.imwrite(os.path.join(tmp, "f%05d.png" % fi[0]), bgr)
        fi[0] += 1

    res = run(color, seed, on_frame=sink, render_hw=(SIZE, SIZE))
    subprocess.run([FFMPEG, "-y", "-framerate", "30", "-i", os.path.join(tmp, "f%05d.png"),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                    "-pix_fmt", "yuv420p", out], capture_output=True, text=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return res, fi[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()

    os.makedirs("out", exist_ok=True)
    plan = [("red", 7), ("green", 11), ("blue", 17)]
    outs, info = [], []
    for color, seed in plan:
        out = "out/分类搬运_%s.mp4" % CN[color]
        res, n = render_one(color, seed, out)
        ok = res["ok"]
        print("%-6s seed=%-3d %s  推移 %4.1fmm 落盒偏差 %4.1fmm  %d 帧" %
              (CN[color], seed, "通过" if ok else "失败(" + res["reason"] + ")",
               res["grasp_push_mm"], res["bin_err_mm"], n), flush=True)
        outs.append(out)
        info.append((color, ok, res))

    if a.grid:
        # 三宫格：三集并排。时长不同就按最短截断（每集动作节奏一致，差别很小）
        grid = "out/分类搬运_三色合集.mp4"
        cmd = [FFMPEG, "-y"]
        for o in outs:
            cmd += ["-i", o]
        cmd += ["-filter_complex",
                "[0:v][1:v][2:v]hstack=inputs=3[v]", "-map", "[v]",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                "-pix_fmt", "yuv420p", grid]
        subprocess.run(cmd, capture_output=True, text=True)
        print("合集 ->", grid, flush=True)

    for color, ok, res in info:
        print("%-4s %s" % (CN[color], "✓" if ok else "✗ " + res["reason"]))


if __name__ == "__main__":
    main()
