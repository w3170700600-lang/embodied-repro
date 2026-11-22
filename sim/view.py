# -*- coding: utf-8 -*-
"""开一个 MuJoCo 自带的交互窗口，用鼠标转视角看机器人。

用法（在 mujoco-sim 目录下）：
    D:/mujoco-env/Scripts/python.exe view.py                     # 单方块场景
    D:/mujoco-env/Scripts/python.exe view.py --scene sort        # 分类场景（3 方块 + 3 盒）
    D:/mujoco-env/Scripts/python.exe view.py --scene sort-pad    # 分类场景 + 平面爪垫
    D:/mujoco-env/Scripts/python.exe view.py --pose "5,-101,90,73,-16,60"

鼠标：左键拖动=转视角，右键拖动=平移，滚轮=缩放，Esc 关闭。
需要桌面会话（纯 SSH 无窗口时用不了，改用 render 存图）。
"""
import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

SCENES = {
    "task": ("so101/scene_task.xml", "单方块"),
    "task-pad": ("so101/scene_task_pad.xml", "单方块 + 平面爪垫"),
    "sort": ("so101/scene_sort.xml", "分类搬取（3 方块 + 3 盒）"),
    "sort-pad": ("so101/scene_sort_pad.xml", "分类搬取 + 平面爪垫"),
    "task-slide": ("so101/scene_task_slide.xml", "单方块 + 平动夹爪"),
    "sort-slide": ("so101/scene_sort_slide.xml", "分类搬取 + 平动夹爪"),
}
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="task", choices=sorted(SCENES),
                help="看哪个场景，默认 task")
ap.add_argument("--pose", default=None, help="6 个关节角（度），逗号分隔")
ap.add_argument("--list", action="store_true", help="只列出可选场景")
args = ap.parse_args()

if args.list:
    for k, (f, desc) in SCENES.items():
        print(f"  {k:9s} {desc:26s} ({f})")
    raise SystemExit(0)

rel, desc = SCENES[args.scene]
full = os.path.join(HERE, rel)
if not os.path.exists(full):
    raise SystemExit(f"场景不存在：{full}\n先跑 build_scene.py 生成")

model = mujoco.MjModel.from_xml_path(full)
data = mujoco.MjData(model)
print(f"场景 {args.scene}（{desc}）: nq={model.nq} nu={model.nu} ngeom={model.ngeom}")

if args.pose:
    q = np.array([float(x) for x in args.pose.split(",")], float)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
    is_slide = model.jnt_type[gid] == mujoco.mjtJoint.mjJNT_SLIDE
    for i, n in enumerate(JOINTS):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        # 平动夹爪的第 6 个数是"毫米"，其余 5 个是"度"
        val = q[i] / 1000.0 if (is_slide and n == "gripper") else np.deg2rad(q[i])
        data.qpos[model.jnt_qposadr[jid]] = val
        data.ctrl[aid] = val
    mujoco.mj_forward(model, data)
    print("设定姿态", np.round(q, 1), "（平动夹爪第 6 个数按毫米）" if is_slide else "")

print("打开交互窗口（Esc 退出）...")
with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0.2, -0.17, 0.04]
    viewer.cam.distance = 0.75
    viewer.cam.azimuth = 150
    viewer.cam.elevation = -18
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(1 / 60)
print("已关闭")
