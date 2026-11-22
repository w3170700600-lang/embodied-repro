# -*- coding: utf-8 -*-
"""SmolVLA 策略服务：跑在带 torch 的环境里，通过本地 TCP 给仿真供动作。

为什么拆成独立进程
------------------
    仿真环境 D:\\mujoco-env    有 mujoco，没有 torch
    策略环境 D:\\smolvla-env   有 torch/lerobot，没有 mujoco（也不能装，会动到跑真机的环境）
两个环境互不污染，中间用一条本地 socket 传"图像 + 关节角 → 动作块"。

协议（都是小端）：
    请求  = [4B 头长度][头 JSON][图像 H*W*3 字节]
            头 JSON: {"state":[6],"h":480,"w":640,"task":"...","n":50}
    响应  = [4B 长度][JSON]   {"actions":[[6],...],"ms":312.5}

跑法（必须用 smolvla-env）：
    D:\\smolvla-env\\Scripts\\python.exe sim_bridge\\policy_server.py --port 5555
"""
import argparse
import json
import os
import socket
import struct
import sys
import time

import numpy as np
import torch

# 离线：这台机器访问 huggingface.co 会被拒绝，缺 chat_template.jinja 时会空等 30 秒
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

CKPT = "D:/smolvla-ckpt/pretrained_model"


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("客户端断开")
        buf.extend(chunk)
    return bytes(buf)


def load_policy(ckpt, device):
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    t0 = time.time()
    print(f"加载检查点 {ckpt} …", flush=True)
    policy = SmolVLAPolicy.from_pretrained(ckpt, local_files_only=True, device=device)
    policy.eval()
    print("构建预处理管线 …", flush=True)
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=ckpt,
        preprocessor_overrides={
            "device_processor": {"device": device},
            # 我们直接产 camera1 这个名字；这条 rename 留空即可
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    print(f"策略加载完成 {time.time()-t0:.1f}s  chunk={policy.config.chunk_size} "
          f"n_action={policy.config.n_action_steps} num_steps={policy.config.num_steps} "
          f"device={device}", flush=True)
    return policy, pre, post


@torch.no_grad()
def infer(policy, pre, post, state, image, task, n):
    from lerobot.policies.utils import prepare_observation_for_inference

    obs = {
        "observation.images.camera1": image,          # (H, W, 3) uint8
        "observation.state": state.astype(np.float32),  # (6,)
    }
    obs = prepare_observation_for_inference(obs, policy.config.device, task=task,
                                            robot_type="so101_follower")
    obs = pre(obs)
    chunk = policy.predict_action_chunk(obs)          # (1, chunk, 6)
    chunk = post(chunk)
    return chunk.squeeze(0).cpu().numpy()[:n].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-action", type=int, default=20,
                    help="一次执行多少步就重新看一眼（真机部署用的是 20）")
    ap.add_argument("--num-steps", type=int, default=10, help="去噪步数")
    a = ap.parse_args()

    policy, pre, post = load_policy(a.ckpt, a.device)
    policy.config.n_action_steps = a.n_action
    policy.config.num_steps = a.num_steps
    print(f"推理配置：chunk {policy.config.chunk_size} / 执行 {a.n_action} / 去噪 {a.num_steps} 步",
          flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.port))
    srv.listen(1)
    print(f"监听 127.0.0.1:{a.port}，等仿真连进来 …", flush=True)

    while True:
        conn, addr = srv.accept()
        print(f"连接 {addr}")
        try:
            while True:
                hlen = struct.unpack("<I", recv_exact(conn, 4))[0]
                head = json.loads(recv_exact(conn, hlen).decode("utf-8"))
                h, w = head["h"], head["w"]
                img = np.frombuffer(recv_exact(conn, h * w * 3), np.uint8).reshape(h, w, 3)
                state = np.asarray(head["state"], np.float32)

                t0 = time.time()
                actions = infer(policy, pre, post, state, img,
                                head.get("task", "Grab the green cube"),
                                head.get("n", 20))
                ms = (time.time() - t0) * 1000
                payload = json.dumps({"actions": actions.tolist(), "ms": ms}).encode("utf-8")
                conn.sendall(struct.pack("<I", len(payload)) + payload)
                print(f"  推理 {ms:5.0f}ms  chunk {len(actions)}  "
                      f"首步 {np.round(actions[0], 1)}", flush=True)
        except (ConnectionError, struct.error) as e:
            print(f"断开：{e}")
        finally:
            conn.close()


if __name__ == "__main__":
    sys.exit(main())
