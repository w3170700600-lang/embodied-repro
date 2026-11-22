# -*- coding: utf-8 -*-
"""自动抓取（实时窗口版）：和 simulate 面板同一套 viewer，但由脚本驱动。

simulate 面板里的滑条只能手动拖，没有脚本入口。这个脚本用的是 MuJoCo 的
被动 viewer（launch_passive）——窗口长得一样，但每一步都由 Python 下发，
所以你可以在窗口里实时看见"伸过去 → 合爪 → 抬起来"。

用法（在 mujoco-sim 目录下）：
    D:/mujoco-env/Scripts/python.exe auto_grasp.py                    # 带爪垫场景，自动抓
    D:/mujoco-env/Scripts/python.exe auto_grasp.py --scene task       # 原爪片（会滑落，作对比）
    D:/mujoco-env/Scripts/python.exe auto_grasp.py --block 0.239 -0.195
    D:/mujoco-env/Scripts/python.exe auto_grasp.py --headless         # 不开窗，只报结果
    D:/mujoco-env/Scripts/python.exe auto_grasp.py --video out/auto_grasp.mp4

窗口操作：左键拖动=转视角，右键拖动=平移，滚轮=缩放，Esc 关闭。
"""
import argparse
import os
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRAJ = os.path.join(HERE, "out", "replay_ep12_q.npy")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")

SCENES = {
    "task-pad": "so101/scene_task_pad.xml",
    "task": "so101/scene_task.xml",
    "sort-pad": "so101/scene_sort_pad.xml",
    "sort": "so101/scene_sort.xml",
}

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="task-pad", choices=sorted(SCENES))
ap.add_argument("--block", nargs=2, type=float, default=[0.239, -0.195],
                help="方块摆放位置 x y（米），默认是标定出的最佳点")
ap.add_argument("--block-z", type=float, default=0.017, help="方块初始高度")
ap.add_argument("--fps", type=float, default=30.0, help="播放帧率")
ap.add_argument("--hold", type=float, default=2.0, help="抓完停住多少秒再关窗")
ap.add_argument("--stop-at", type=int, default=274,
                help="回放到第几帧就停（示教后段手臂回位会松爪，默认 266 即抬到最高处停住；0=完整回放）")
ap.add_argument("--headless", action="store_true", help="不开窗口，只跑并报结果")
ap.add_argument("--video", default=None, help="同时录制到 mp4")
ap.add_argument("--fps-record", type=float, default=30.0)
args = ap.parse_args()

if not os.path.exists(TRAJ):
    raise SystemExit(f"缺少示教轨迹 {TRAJ}（先跑 replay_demo.py 生成）")
traj = np.load(TRAJ).astype(float)

model = mujoco.MjModel.from_xml_path(os.path.join(HERE, SCENES[args.scene]))
data = mujoco.MjData(model)
# 每个"轨迹帧"要让仿真前进 1/fps 秒；模型自己的 timestep 是 1/300，
# 所以要跑 10 个子步才对得上（少跑会让动作严重滞后，实测抓不起来）。
SUBSTEPS = max(1, round(1.0 / (args.fps * model.opt.timestep)))
print(f"场景 {args.scene}  nq={model.nq} nu={model.nu}  "
      f"timestep={model.opt.timestep*1000:.1f}ms  每帧 {SUBSTEPS} 子步")

qpos_id = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
           for n in JOINTS]
ctrl_id = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS]

# 方块摆到指定位置（注意：三块场景里这个 freejoint 叫 block_*_free，不叫 cube_free）
cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
if cid >= 0:
    adr = model.jnt_qposadr[cid]
    data.qpos[adr:adr + 3] = [args.block[0], args.block[1], args.block_z]
    data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
else:
    print("提示：这个场景没有 cube_free（分类场景），方块保留随机位置")

# 摆到示教起始姿态
data.qpos[qpos_id] = np.deg2rad(traj[0])
data.ctrl[ctrl_id] = np.deg2rad(traj[0])
mujoco.mj_forward(model, data)


def cube_z():
    cid2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    if cid2 < 0:
        return float("nan")
    a = model.jnt_qposadr[cid2]
    return float(data.qpos[a + 2])


z0 = cube_z()
writer = None
if args.video:
    import cv2
    os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
    writer = cv2.VideoWriter(args.video, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps_record, (640, 480))
    renderer = mujoco.Renderer(model, height=480, width=640)

print(f"方块初始 z={z0:.3f} m，开始回放示教轨迹（{len(traj)} 帧）...")

peak = z0


def run_loop(viewer=None):
    global peak
    n = len(traj) if args.stop_at <= 0 else min(args.stop_at, len(traj))
    for i in range(n):
        data.ctrl[ctrl_id] = np.deg2rad(traj[i])
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)
        peak = max(peak, cube_z())
        if writer is not None and i % 2 == 0:
            renderer.update_scene(data, camera="front")
            writer.write(renderer.render()[:, :, ::-1])
        if viewer is not None:
            if not viewer.is_running():
                return False
            viewer.sync()
            time.sleep(1 / args.fps)
        if i % 60 == 0:
            print(f"  帧 {i:3d}/{n}  方块 z={cube_z():.3f}")
    return True


def hold_still(seconds):
    """停住不动，看抓稳没有（继续步进物理，夹爪保持最后的指令）。"""
    for _ in range(int(seconds * args.fps)):
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)


if args.headless:
    run_loop(None)
    z_at_stop = cube_z()
    print(f"停住 {args.hold:.0f} 秒看是否抓稳 ...")
    hold_still(args.hold)
else:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.2, -0.17, 0.05]
        viewer.cam.distance = 0.75
        viewer.cam.azimuth = 150
        viewer.cam.elevation = -18
        viewer.sync()
        time.sleep(0.5)
        alive = run_loop(viewer)
        z_at_stop = cube_z()
        print(f"\n抬升 {peak - z0:+.0f} mm，停住 {args.hold:.0f} 秒（Esc 可提前退出）")
        t_end = time.time() + args.hold
        while alive and viewer.is_running() and time.time() < t_end:
            for _ in range(SUBSTEPS):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(1 / 60)

if writer is not None:
    writer.release()
    print(f"视频已存 {args.video}")

print(f"结果：方块 z {z0:.3f} -> {cube_z():.3f}，峰值 {peak:.3f}"
      f"（抬升 {(peak - z0) * 1000:+.0f} mm）")
print(f"停下时 z={z_at_stop:.3f}，停住后 z={cube_z():.3f}")
if peak - z0 > 0.04 and cube_z() - z0 > 0.03:
    print("判定：抓起来了，而且停住之后还在手里")
elif peak - z0 > 0.04:
    print("判定：抬起来了，但停住之后滑落 —— 这是爪型几何的限制，见 README「已知问题」")
    print("      不是脚本问题：二次收紧到 5.7°（被方块挡住）也留不住，方块会沿爪面滑下去")
else:
    print("判定：没抓起来（试试 --block 换个位置，或看 README 的容忍域）")
