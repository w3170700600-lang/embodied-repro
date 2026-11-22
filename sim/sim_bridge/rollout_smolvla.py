# -*- coding: utf-8 -*-
"""SmolVLA 闭环接入示例: 仿真画面 -> 策略服务 -> 动作块 -> 驱动 SO-101.

默认自己用 subprocess 拉起 policy_server, 跑完自动清理; 也可 --external-server 只做客户端。

跑法(用 mujoco-env, 它只需要 numpy/mujoco/cv2, 不需要 torch):
    D:/mujoco-env/Scripts/python.exe sim_bridge/rollout_smolvla.py --steps 200

注意(sim-to-real): 这个检查点是在真机图像上训练的, 仿真渲染的画面分布完全不同,
所以本脚本的价值是"接口 + 部署链路打通", 不保证真能把方块抓起来。域随机化/在仿真
里微调之后才谈得上成功率。真正要复现抓取, 用 auto_grasp_flat.py 的示教轨迹。
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
for d in (SIM, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

PY = "D:/smolvla-env/Scripts/python.exe"
SERVER = os.path.join(HERE, "policy_server.py")


def wait_port(port, timeout=150.0):
    import socket
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def start_server(port):
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    log = open(os.path.join(HERE, "server_rollout.log"), "w", encoding="utf-8")
    cmd = [PY, SERVER, "--port", str(port), "--device", "cuda",
           "--n-action", "20", "--num-steps", "10"]
    proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5558)
    ap.add_argument("--steps", type=int, default=200, help="总执行多少仿真步(30Hz)")
    ap.add_argument("--task", default="Grab the green cube")
    ap.add_argument("--external-server", action="store_true", help="server 已在外部启动")
    ap.add_argument("--video", default="", help="保存 mp4 路径(可选)")
    ap.add_argument("--no-render", action="store_true", help="不渲染画面(更快, 但策略只能靠 state)")
    a = ap.parse_args()

    proc = log = None
    if not a.external_server:
        proc, log = start_server(a.port)
    try:
        if not wait_port(a.port):
            raise RuntimeError("策略服务未在 150s 内就绪, 看 server_rollout.log")
        print("策略服务就绪", flush=True)

        from policy_client import PolicyClient
        from sim_env import SO101Sim
        cli = PolicyClient(port=a.port, timeout=60.0)
        env = SO101Sim()
        env.reset()
        for _ in range(60):                    # 让方块落到桌面站稳
            env.set_action_deg(env.get_q_deg())
            env.step()

        writer = None
        if a.video:
            import cv2
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(a.video, fourcc, 30.0, (env.width, env.height))
            print("录像:", a.video, flush=True)

        done = 0
        last_ms = 0.0
        try:
            while done < a.steps:
                state = env.get_q_deg()
                img = None if a.no_render else env.render()
                actions, ms = cli.act(img if img is not None else np.zeros((480, 640, 3), np.uint8),
                                      state, task=a.task, n=20)
                last_ms = ms
                print("step %3d  推理 %.0fms  方块 %s" %
                      (done, ms, np.round(env.cube_pos(), 3)), flush=True)
                for act in actions:            # 每个动作走一步(30Hz), 内部已按 10° 限幅
                    if done >= a.steps:
                        break
                    env.set_action_deg(act)
                    env.step()
                    done += 1
                    if writer is not None:
                        writer.write(env.render()[:, :, ::-1])
        finally:
            if writer is not None:
                writer.release()
            cli.close()
            env.close()

        print("", flush=True)
        print("完成 %d 步, 末次推理 %.0fms, 方块终位置 %s" %
              (done, last_ms, np.round(env.cube_pos(), 3)), flush=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            print("server 已清理", flush=True)
        if log is not None:
            log.close()


if __name__ == "__main__":
    main()
