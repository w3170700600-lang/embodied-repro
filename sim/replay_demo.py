# -*- coding: utf-8 -*-
"""把真机某一段遥操作示范的关节轨迹，搬进 MuJoCo 回放。

这是验证仿真场景是否"物理上对得上真机"最直接的办法：
    如果方块被夹起来，说明仿真里的桌子高度、方块位置、夹爪几何都和真机一致；
    如果夹空/穿模，说明哪里对不上，需要调。

用法：
    D:/mujoco-env/Scripts/python.exe replay_demo.py
    D:/mujoco-env/Scripts/python.exe replay_demo.py --q out/replay_ep12_q.npy --video
"""
import argparse
import glob
import os

import cv2
import numpy as np

from sim_env import SO101Sim

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", default=None, help="(N,6) 关节角 npy，单位度；不给就自动找 out/ 里的")
    ap.add_argument("--video", action="store_true", help="边回放边录 mp4")
    ap.add_argument("--speed", type=float, default=1.0, help="回放速度倍率")
    args = ap.parse_args()

    qpath = args.q
    if qpath is None:
        cands = sorted(glob.glob(os.path.join(OUT, "replay_*_q.npy")))
        if not cands:
            raise SystemExit("没找到 out/replay_*_q.npy，先用真实数据集导一段出来")
        qpath = cands[0]
    traj = np.load(qpath).astype(float)
    print(f"回放轨迹 {os.path.basename(qpath)}：{traj.shape[0]} 帧 ≈ {traj.shape[0]/30:.1f}s")

    env = SO101Sim()
    calib = os.path.join(OUT, "cube_xy_calib.npy")
    xy = np.load(calib) if os.path.exists(calib) else np.array([0.245, -0.195])
    env.reset(q_deg=traj[0], cube_xyz=[float(xy[0]), float(xy[1]), 0.02])
    print(f"起始：捏合点 {np.round(env.tip_pos(),3)}  方块 {np.round(env.cube_pos(),3)}")

    writer = None
    if args.video:
        os.makedirs(OUT, exist_ok=True)
        vpath = os.path.join(OUT, "sim_replay.mp4")
        writer = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), 30, (env.width, env.height))
        print("录制 ->", vpath)

    cube_z0 = env.cube_pos()[2]
    zs, tips = [], []
    step_every = max(int(round(1 / args.speed)), 1)
    for i in range(0, len(traj), 1):
        env.set_action_deg(traj[i], clamp=True)
        env.step()
        zs.append(env.cube_pos()[2])
        tips.append(env.tip_pos()[2])
        if writer is not None and i % step_every == 0:
            img = env.render()
            writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if i % 30 == 0:
            print(f"  t={i/30:5.1f}s  方块z={env.cube_pos()[2]:.3f}  捏合点z={env.tip_pos()[2]:.3f}")

    if writer is not None:
        writer.release()

    zs = np.array(zs)
    lift = zs.max() - cube_z0
    hold = int((zs > cube_z0 + 0.05).sum())
    print(f"\n方块最高 z={zs.max():.3f} m，抬升 {lift*1000:.0f} mm，"
          f"高于 5cm 持续 {hold} 帧（{hold/30:.2f}s），末态 z={zs[-1]:.3f}")
    if lift > 0.05:
        print(">> 仿真里把方块夹起来了：场景几何与真机一致，可以用")
    else:
        print(">> 没夹起来：需要检查方块位置 / 夹爪几何 / 高度")

    img = env.render()
    cv2.imwrite(os.path.join(OUT, "replay_last.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("末帧已存 out/replay_last.png")
    env.close()


if __name__ == "__main__":
    main()
