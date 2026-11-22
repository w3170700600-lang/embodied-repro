# -*- coding: utf-8 -*-
"""全关节示教视频：官方 MJCF 模型 + 真机第三人称机位（场景里的 front 相机）。

数据来源：out/vla_sim_dataset/epNNN.npz（5 臂关节 + 夹爪 + 方块位置逐帧精确回放，
不跑物理，纯可视化）。夹爪开合按 slide(mm)→hinge(rad) 标定映射。

跑法：D:/mujoco-env/Scripts/python.exe demo_all_joints.py --ep 2
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import mujoco
import numpy as np

SCENE = "so101/scene_sort_official.xml"
SRC = "out/vla_sim_dataset"
FFMPEG = r"D:\tools\ffmpeg\bin\FFMPEG"
FFMPEG = r"D:\tools\ffmpeg\bin\ffmpeg.exe"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
COLOR_ZH = {"red": "红", "green": "绿", "blue": "蓝"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=2)
    a = ap.parse_args()

    z = np.load(os.path.join(SRC, "ep%03d.npz" % a.ep))
    st = z["states"]
    T = len(st)
    import json
    meta = json.load(open(os.path.join(SRC, "meta.json"), encoding="utf-8"))
    color = next(e["color"] for e in meta["episodes"] if e["id"] == a.ep)

    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    qa = {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
          for n in ARM + ["gripper"]}
    cq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % color)]
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    ren = mujoco.Renderer(m, 480, 640)

    tmpd = tempfile.mkdtemp(prefix="alljoints_")
    for i in range(T):
        s = st[i]
        for n, v in zip(ARM, s[:5]):
            d.qpos[qa[n]] = np.deg2rad(v)
        # slide(mm) -> hinge(rad)：slide 16mm≈夹住30mm方块(0.19rad)，60mm≈全开(1.6rad)
        slide = s[5] / 1000.0
        d.qpos[qa["gripper"]] = float(np.clip(
            0.19 + (slide - 0.016) * (1.60 - 0.19) / (0.060 - 0.016), -0.17, 1.745))
        d.qpos[cq:cq + 3] = s[6:9]
        d.qpos[cq + 3:cq + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        # 其余两块停靠到远处，避免挡视线
        for c in ("red", "green", "blue"):
            if c == color:
                continue
            j = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
            d.qpos[j:j + 3] = [0.45 + 0.05 * ("red green blue".split().index(c)), 0.16, 0.015]
            mujoco.mj_forward(m, d)

        ren.update_scene(d, camera=cam)
        img = ren.render().copy()
        cv2.rectangle(img, (0, 0), (640, 30), (0, 0, 0), -1)
        cv2.putText(img, "SO-101 official MJCF | EP%03d %s cube | frame %d/%d | real-robot camera"
                    % (a.ep, COLOR_ZH.get(color, color), i + 1, T),
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(tmpd, "f%05d.png" % i),
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    out = os.path.join("out", "示教_全关节_真机视角_ep%03d.mp4" % a.ep)
    r = subprocess.run([FFMPEG, "-y", "-framerate", "30",
                        "-i", os.path.join(tmpd, "f%05d.png"),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "21",
                        "-pix_fmt", "yuv420p", out],
                       capture_output=True, text=True)
    shutil.rmtree(tmpd, ignore_errors=True)
    if r.returncode == 0:
        print("完成:", out, "%.1fMB" % (os.path.getsize(out) / 1048576))
    else:
        print("ffmpeg 失败:", r.stderr[-300:])


if __name__ == "__main__":
    main()
