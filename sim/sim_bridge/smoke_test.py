# -*- coding: utf-8 -*-
"""单进程 smoke test：直接加载策略并推理，验证 bridge 核心逻辑。

不走 socket，一次跑完，专门暴露「模型加载 / 预处理 / 三相机」这类问题。
跑法（必须用 smolvla-env）：
    D:\\smolvla-env\\Scripts\\python.exe sim_bridge\\smoke_test.py
"""
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from policy_server import CKPT, load_policy

DEVICE = "cuda"
IMG_H = IMG_W = 256
STATE = np.array([42.3, 43.0, -35.8, 78.8, -10.7, 32.0], np.float32)


def make_obs(cams):
    """按给定相机列表构造 obs；图像用带一点结构的假图，避免全是常量。"""
    import torch
    obs = {}
    for i, name in enumerate(cams):
        img = np.zeros((IMG_H, IMG_W, 3), np.uint8)
        img[:, :] = (90 + i * 20, 120, 140)
        img[80:180, 100:160] = (30, 200, 60)  # 假的绿色方块
        obs[f"observation.images.camera{i + 1}"] = img
    obs["observation.state"] = STATE.copy()
    return obs


def run_one(policy, pre, post, cams, label):
    from lerobot.policies.utils import prepare_observation_for_inference
    import torch

    obs = make_obs(cams)
    try:
        t0 = time.time()
        x = prepare_observation_for_inference(obs, policy.config.device,
                                              task="Grab the green cube",
                                              robot_type="so101_follower")
        x = pre(x)
        with torch.no_grad():
            chunk = policy.predict_action_chunk(x)
        chunk = post(chunk)
        arr = chunk.squeeze(0).cpu().numpy()
        ms = (time.time() - t0) * 1000
        print(f"[{label}] OK  {ms:.0f}ms  chunk {arr.shape}  首步 {np.round(arr[0], 2)}",
              flush=True)
        return True
    except Exception as e:
        print(f"[{label}] FAIL  {type(e).__name__}: {e}", flush=True)
        return False


def main():
    import torch
    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"device={DEVICE}", flush=True)
    policy, pre, post = load_policy(CKPT, DEVICE)
    policy.config.n_action_steps = 20
    policy.config.num_steps = 10
    print(f"输入相机 keys = {list(policy.config.input_features.keys())}", flush=True)
    print(f"empty_cameras = {policy.config.empty_cameras}", flush=True)

    # 先按 server 现在的写法：只给 camera1
    ok1 = run_one(policy, pre, post, ["camera1"], "单相机(camera1)")
    # 再按 config 声明：给全 3 个相机
    ok3 = run_one(policy, pre, post, ["camera1", "camera2", "camera3"], "三相机")

    if not ok1 and ok3:
        print("\n>>> 结论：必须提供全部 3 个相机，需修改 policy_server.infer 补齐相机。",
              flush=True)
    elif ok1:
        print("\n>>> 结论：单相机即可，现有 policy_server.infer 可用。", flush=True)
    else:
        print("\n>>> 结论：两种都失败，需进一步排查预处理。", flush=True)


if __name__ == "__main__":
    main()
