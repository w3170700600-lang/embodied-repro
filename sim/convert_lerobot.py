# -*- coding: utf-8 -*-
"""vla_sim npz → LeRobotDataset v3（特征名对齐真机 ckpt：observation.images.camera1）。

在本地跑（smolvla-env 与 A4000 同为 lerobot 0.6.1），产物直接可上传 A4000 训练。

跑法：
    D:/smolvla-env/Scripts/python.exe convert_lerobot.py
"""
import glob
import json
import os

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

SRC = r"C:\Users\86188\WorkBuddy\2026-11-05-15-07-48\mujoco-sim\out\vla_sim_dataset"
DST = r"C:\Users\86188\WorkBuddy\2026-11-05-15-07-48\mujoco-sim\out\vla_sim_ds"
FPS = 30

features = {
    "observation.images.camera1": {
        "dtype": "video",
        "shape": [96, 96, 3],
        "names": ["height", "width", "channels"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": [6],
        "names": ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                  "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"],
    },
    "action": {
        "dtype": "float32",
        "shape": [6],
        "names": ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                  "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"],
    },
}

meta = json.load(open(os.path.join(SRC, "meta.json"), encoding="utf-8"))
color_by_id = {e["id"]: e["color"] for e in meta["episodes"]}

if os.path.exists(DST):
    import shutil
    shutil.rmtree(DST)

ds = LeRobotDataset.create(
    repo_id="local/vla_sim",
    fps=FPS,
    root=DST,
    robot_type="so101_sim",
    use_videos=True,
    image_writer_threads=4,
    video_backend="pyav",
    features=features,
)

files = sorted(glob.glob(os.path.join(SRC, "ep*.npz")))
print("输入演示:", len(files))
total = 0
for f in files:
    ep_id = int(os.path.basename(f)[2:5])
    z = np.load(f)
    color = color_by_id.get(ep_id, "red")
    task = f"pick up the {color} cube and put it into the {color} bin"
    imgs = z["images"]
    states = z["states"][:, :6]
    acts = z["actions"]
    T = len(imgs)
    for i in range(T - 1):
        ds.add_frame({
            "observation.images.camera1": imgs[i],
            "observation.state": states[i].astype(np.float32),
            "action": acts[i + 1].astype(np.float32),
            "task": task,
        })
    ds.save_episode()
    total += T - 1
    print("  ep%03d %s %d 帧" % (ep_id, color, T - 1), flush=True)

ds.finalize()
print("完成:", DST)
print("总帧数:", ds.meta.total_frames, " 总集数:", ds.meta.total_episodes)
