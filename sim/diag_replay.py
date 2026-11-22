# -*- coding: utf-8 -*-
"""诊断：从数据集某集的真实方块位置出发，跑策略闭环，看能否复现。

目的：区分两种失败
  (a) 连训练过的布局都抓不到  → 闭环观测/执行与训练不一致（环境 bug）
  (b) 训练布局能抓到、新布局抓不到 → 泛化不足（需要更多数据）

跑法：
  HF_HUB_OFFLINE=1 D:/smolvla-env/Scripts/python.exe diag_replay.py --ckpt <dir> --eps 1 2 3
"""
import argparse
import json
import os

import cv2
import mujoco
import numpy as np
import torch

from demo_multi import BIN, COLORS, CUBE_HALF
from demo_smooth import Robot
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla import SmolVLAPolicy

ROOT = r"C:\Users\86188\WorkBuddy\2026-11-05-15-07-48\mujoco-sim"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IMG = 192
STEPS_PER_ACTION = 17
MAX_STEPS = 190
REST = np.zeros(5)
OPEN = 0.90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eps", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()

    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}

    policy = SmolVLAPolicy.from_pretrained(a.ckpt).to("cuda").eval()
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=a.ckpt)
    ren = mujoco.Renderer(m, 240, 320)

    meta = {e["id"]: e for e in json.load(
        open(os.path.join(ROOT, "out", "phys_ds192", "meta.json"), encoding="utf-8"))["episodes"]}

    n_ok = 0
    for eid in a.eps:
        z = np.load(os.path.join(ROOT, "out", "phys_ds192", "ep%03d.npz" % eid))
        st0 = z["states"][0]
        color = meta[eid]["color"]
        cube0 = st0[6:9].copy()

        mujoco.mj_resetData(m, d)
        for c in COLORS:
            if c != color:                      # 其余两块挪远，隔离"选色"
                p = [0.55, 0.10 + 0.06 * COLORS.index(c), CUBE_HALF]
            else:
                p = [cube0[0], cube0[1], CUBE_HALF]
            d.qpos[qj[c]:qj[c] + 3] = p
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        r.set_arm(REST)
        d.qpos[r.qa["gripper"]] = OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)

        task = "put the %s cube into the %s box" % (color.upper(), color.upper())
        bx, by = BIN[color]
        policy.reset()

        zmax, grasp_at = 0.0, None
        for step in range(MAX_STEPS):
            ren.update_scene(d, camera=r.cam)
            img = ren.render().copy()
            small = cv2.resize(img[:, (img.shape[1] - 240) // 2:(img.shape[1] + 240) // 2],
                               (IMG, IMG), interpolation=cv2.INTER_AREA)
            im = torch.from_numpy(small).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            st = np.concatenate([np.rad2deg([d.qpos[r.qa[n]] for n in ARM]),
                                 [np.rad2deg(d.qpos[r.qa["gripper"]])]]).astype(np.float32)
            obs = {"observation.images.camera1": im.to("cuda"),
                   "observation.state": torch.from_numpy(st).unsqueeze(0).to("cuda"),
                   "task": [task]}
            with torch.inference_mode():
                act = post(policy.select_action(pre(obs)))
            av = np.asarray(act).reshape(-1)[:6]
            for j, n in enumerate(ARM):
                d.ctrl[cj[n]] = np.deg2rad(float(av[j]))
            d.ctrl[cj["gripper"]] = np.deg2rad(float(av[5]))
            for _ in range(STEPS_PER_ACTION):
                mujoco.mj_step(m, d)

            cz = d.qpos[qj[color] + 2]
            if cz > zmax and cz > CUBE_HALF + 0.005:
                zmax = cz
            if grasp_at is None and np.rad2deg(d.qpos[r.qa["gripper"]]) < 5:
                grasp_at = r.pinch().copy()
            if a.trace and step % 20 == 0:
                pc = r.pinch()
                print("    t=%3d 夹持点(%.3f,%.3f) 方块z=%.3f 爪%5.1f°"
                      % (step, pc[0], pc[1], cz, np.rad2deg(d.qpos[r.qa["gripper"]])), flush=True)

        fin = d.qpos[qj[color]:qj[color] + 3].copy()
        err = float(np.hypot(fin[0] - bx, fin[1] - by))
        ok = err < 0.035 and fin[2] > 0.010
        n_ok += ok
        dg = ("" if grasp_at is None else
              "合爪点距方块%.0fmm" % (np.hypot(grasp_at[0] - cube0[0], grasp_at[1] - cube0[1]) * 1000))
        print("ep%03d %-5s 方块(%.3f,%.3f) 抬到z=%.0fmm %s 落盒%.0fmm %s %s"
              % (eid, color, cube0[0], cube0[1], (zmax - CUBE_HALF) * 1000,
                 "✓" if zmax > CUBE_HALF + 0.05 else "✗", err * 1000,
                 "✓" if ok else "✗", dg), flush=True)

    ren.close()
    print("\n训练布局复现：%d/%d" % (n_ok, len(a.eps)))


if __name__ == "__main__":
    main()
