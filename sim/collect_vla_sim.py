# -*- coding: utf-8 -*-
"""VLA 仿真数据采集管线：随机位置专家轨迹 → LeRobot v2 数据集。

目的：为 SmolVLA 仿真微调采集数据。检查点在真机图像上训练，仿真画面分布
不匹配 → 直接推理无效（实测 60 步方块不动）。用仿真数据微调后，VLA 才能
在仿真里"看画面→出动作"，从而摆脱 ±3mm 容差与固定摆位的物理限制。

数据格式与真机训练一致（LeRobot v2 + SmolVLA 特征），3090 上直接用
lerobot-train 微调（冻结 VLM 只训动作专家，与真机复现同款流程）。

本脚本产出：
    out/vla_sim_dataset/  episodes 数据（图像/状态/动作 .npz + meta.json）
    之后用 export_lerobot.py（待写）转 LeRobotDataset。

专家轨迹：retarget(检测位置) 生成（复用 random_sort 的感知+规划链路）。

跑法：
    D:/mujoco-env/Scripts/python.exe collect_vla_sim.py --episodes 50
"""
import argparse
import json
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import retarget as R
from grasp_slide import SlideSim
from ik_tool import ToolIK
from random_sort import (BIN, CLOSE, GRASPABLE, JITTER, ORDER, TopCam,
                         nearest_graspable, qadr, set_block, transport)

R.SCENE = "so101/scene_task_grip6.xml"
SCENE = "so101/scene_sort_cube30.xml"
OUT = os.path.join(HERE, "out", "vla_sim_dataset")
IMG = 96          # SmolVLA 输入 96x96（真机同款）
OBS = [15, -55, 70, -55, -10]


def record_episode(sim, cam, rng, ss, ep):
    """一轮随机位置专家演示，逐帧记录 (图像, 状态, 动作)。"""
    m, d = sim.model, sim.data
    color = ORDER[ep % 3]
    gx, gy = GRASPABLE[rng.integers(len(GRASPABLE))]
    truth = (gx + rng.normal(0, JITTER), gy + rng.normal(0, JITTER))

    t0 = np.load("out/replay_ep12_q.npy").astype(float)[0][:5]
    mujoco.mj_resetData(m, d)
    d.qpos[sim.qid[:5]] = np.deg2rad(t0)
    d.ctrl[sim.cid[:5]] = np.deg2rad(t0)
    d.qpos[sim.qid[5]] = 0.060
    d.ctrl[sim.cid[5]] = 0.060
    set_block(sim, color, truth)
    for c in ORDER:
        if c != color:
            set_block(sim, c, None, parked=True)
    mujoco.mj_forward(m, d)
    # 观测姿态检测 → 回 HOME
    for k in range(30):
        cur = np.rad2deg(d.qpos[sim.qid[:5]])
        sim.cmd(cur + (np.array(OBS) - cur) * (k + 1) / 30.0, 0.060)
        sim.step()
    sensed = cam.sense([color])[color]
    if sensed is None:
        return None
    g, dist = nearest_graspable(sensed)
    # 摆位可能穿模盒壁被弹开(检测到滑后位置)——专家数据统一规范化到吸附点，
    # 所以这里不因 dist 放弃；只有完全检测不到才跳过
    for k in range(30):
        cur = np.rad2deg(d.qpos[sim.qid[:5]])
        sim.cmd(cur + (t0 - cur) * (k + 1) / 30.0, 0.060)
        sim.step()
    # 专家数据允许规范化：把方块摆到吸附点（消除摆位穿模随机滑动），演示从吸附点抓取
    a_blk = qadr(m, color)
    d.qpos[a_blk:a_blk + 3] = [g[0], g[1], 0.015]
    d.qpos[a_blk + 3:a_blk + 7] = [1, 0, 0, 0]
    d.qvel[a_blk:a_blk + 6] = 0.0
    mujoco.mj_forward(m, d)

    ca = qadr(m, color)
    bx, by = BIN[color]
    frames = []

    def snap(action):
        ren_img = cam._render()                    # RGB 480x480
        img = cv2.resize(ren_img, (IMG, IMG))
        state = np.concatenate([
            np.rad2deg(d.qpos[sim.qid[:5]]), [d.qpos[sim.qid[5]] * 1000],
            d.qpos[ca:ca + 3]])
        frames.append((img, state.astype(np.float32), np.asarray(action, np.float32)))

    import cv2
    tr, _ = R.retarget(g, close=CLOSE)   # 专家轨迹对准吸附点
    # 接近段 + 合爪段
    for i in range(len(tr)):
        snap([tr[i][0], tr[i][1], tr[i][2], tr[i][3], tr[i][4], ss[i] * 1000])
        sim.cmd(tr[i], ss[i])
        sim.step()
    z = d.qpos[ca + 2]
    if z < 0.04:
        return None
    # IK 搬运（每步记录）
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    ik = ToolIK(sim)
    Rd = d.site_xmat[sid].reshape(3, 3).copy()
    off = d.qpos[ca:ca + 3] - d.site_xpos[sid]
    tgt = np.array([bx, by, 0.13]) - off
    s0 = d.site_xpos[sid].copy()
    arm = np.rad2deg(d.qpos[sim.qid[:5]]).copy()
    for k in range(4):
        way = s0 + (tgt - s0) * (k + 1) / 4.0
        arm, _ = ik.move(sim, way, Rd, CLOSE, ticks=4, rounds=2)
    for _ in range(12):
        snap([arm[0], arm[1], arm[2], arm[3], arm[4], CLOSE * 1000])
        sim.cmd(arm, CLOSE)
        sim.step()
    # 松爪
    for k in range(26):
        a = CLOSE + (0.050 - CLOSE) * (k + 1) / 26
        snap([arm[0], arm[1], arm[2], arm[3], arm[4], a * 1000])
        sim.cmd(arm, a)
        sim.step()
    for _ in range(50):
        snap([arm[0], arm[1], arm[2], arm[3], arm[4], 50.0])
        sim.cmd(arm, 0.050)
        sim.step()
    p = d.qpos[ca:ca + 3].copy()
    ok = abs(p[0] - bx) < 0.033 and abs(p[1] - by) < 0.033 and p[2] < 0.045
    return ok, frames, color


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=100, help="目标成功条数")
    ap.add_argument("--max-try", type=int, default=200)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(OUT, exist_ok=True)
    ss = R.slides(274, CLOSE)
    sim = SlideSim(SCENE, cube_joint="block_red_free")
    cam = TopCam(sim)

    meta = {"format": "vla_sim_v1", "img": IMG, "fps": 30,
            "state_dim": 9, "action_dim": 6,
            "state_desc": "arm5(deg)+slide(mm)+cube3(xyz m)",
            "action_desc": "arm5(deg)+slide(mm)",
            "episodes": []}
    n_ok = 0
    tries = 0
    while n_ok < a.target and tries < a.max_try:
        tries += 1
        r = record_episode(sim, cam, rng, ss, tries - 1)
        if r is None:
            continue
        ok, frames, color = r
        if not ok:
            continue
        imgs = np.stack([f[0] for f in frames])
        states = np.stack([f[1] for f in frames])
        acts = np.stack([f[2] for f in frames])
        np.savez_compressed(os.path.join(OUT, "ep%03d.npz" % tries),
                            images=imgs, states=states, actions=acts)
        meta["episodes"].append({"id": tries, "color": color, "frames": len(frames)})
        n_ok += 1
        print("  ep%03d %s %d 帧  累计 %d" % (tries, color, len(frames), n_ok), flush=True)
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("\n完成 %d 条专家演示 -> %s" % (n_ok, OUT))
    print("下一步：3090 上转 LeRobotDataset 后用 lerobot-train 微调 SmolVLA")
    cam.close()


if __name__ == "__main__":
    main()
