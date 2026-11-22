# -*- coding: utf-8 -*-
"""out/phys_ds192（物理示教 npz）→ LeRobotDataset v3。

与旧版 convert_lerobot.py 的差异：
  - 图像 192×192（真机第三人称机位）
  - observation.state 只取前 6 维（臂5 + 夹爪），**不含方块坐标**
    （真机上拿不到方块真值，带着它训练会造成 sim2real 失配；方块坐标留在 npz 里备用）
  - 语言指令沿用采集时写入的 task（"put the RED cube into the RED box"）

跑法：D:/smolvla-env/Scripts/python.exe convert_phys_lerobot.py
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
from lerobot.configs import RGBEncoderConfig
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = r"C:\Users\86188\WorkBuddy\2026-11-05-15-07-48\mujoco-sim\out"
FPS = 30

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.join(ROOT, "phys_ds192"))
ap.add_argument("--dst", default=os.path.join(ROOT, "phys_lerobot"))
ap.add_argument("--repo-id", default="local/phys_sort")
# 只保留指定抓取策略的集。实测：补偿组的"方块位置→下探姿态"映射被打散
# （pan 残差 sd 6.0° vs 普通组 0.1°），混在一起训会让策略学到模糊的中间值。
ap.add_argument("--only-plan", default="", help="只保留 plan 以此开头的集，如 普通；空=全部")
ap.add_argument("--img", type=int, default=0, help="图像边长，0=从首个 npz 自动探测")
ap.add_argument("--vcodec", default="h264", help="h264 快得多；av1 在 512 上会卡死")
args = ap.parse_args()

SRC, DST = args.src, args.dst
# 中文参数经 shell 传递容易被编码搞坏，允许用 ASCII 别名
PLAN_ALIAS = {"normal": "普通", "comp": "补偿", "all": ""}
only_plan = PLAN_ALIAS.get(args.only_plan, args.only_plan)
ep_plan = {}
mp = os.path.join(SRC, "meta.json")
if os.path.exists(mp):
    for e in json.load(open(mp, encoding="utf-8"))["episodes"]:
        ep_plan[e["id"]] = e.get("plan", "")

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]

_probe = sorted(glob.glob(os.path.join(SRC, "ep*.npz")))[0]
IMG = args.img or int(np.load(_probe)["images"].shape[1])
print("图像边长:", IMG)

features = {
    "observation.images.camera1": {
        "dtype": "video",
        "shape": [IMG, IMG, 3],
        "names": ["height", "width", "channels"],
    },
    "observation.state": {"dtype": "float32", "shape": [6], "names": JOINTS},
    "action": {"dtype": "float32", "shape": [6], "names": JOINTS},
}

if os.path.exists(DST):
    shutil.rmtree(DST)

ds = LeRobotDataset.create(
    repo_id=args.repo_id,
    fps=FPS,
    root=DST,
    robot_type="so101_sim",
    use_videos=True,
    image_writer_threads=1,
    video_backend="pyav",
    rgb_encoder=RGBEncoderConfig(vcodec=args.vcodec, pix_fmt="yuv420p", crf=23, preset="ultrafast"),
    features=features,
)

files = sorted(glob.glob(os.path.join(SRC, "ep*.npz")))
skipped = []
if only_plan:
    keep = []
    for f in files:
        eid = int(os.path.basename(f)[2:5])
        if ep_plan.get(eid, "").startswith(only_plan):
            keep.append(f)
        else:
            skipped.append(eid)
    print("按 plan='%s' 过滤：保留 %d 集，跳过 %d 集" % (only_plan, len(keep), len(skipped)))
    files = keep

print("输入演示:", len(files))
total = 0
for f in files:
    ep_id = int(os.path.basename(f)[2:5])
    z = np.load(f)
    imgs, states, acts = z["images"], z["states"], z["actions"]
    task = str(z["task"])
    T = len(imgs)
    for i in range(T - 1):
        ds.add_frame({
            "observation.images.camera1": imgs[i],
            "observation.state": states[i, :6].astype(np.float32),
            "action": acts[i + 1].astype(np.float32),
            "task": task,
        })
    ds.save_episode()
    total += T - 1
    if len(files) and (ep_id % 10 == 0):
        print("  ep%03d 已转，累计 %d 帧" % (ep_id, total), flush=True)

ds.finalize()
print("完成:", DST)
print("总帧数:", ds.meta.total_frames, " 总集数:", ds.meta.total_episodes)
print("特征:", list(ds.meta.features.keys()))
