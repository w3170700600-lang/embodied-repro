# -*- coding: utf-8 -*-
"""闭环评测：把训练好的 SmolVLA 检查点放回 MuJoCo 物理仿真里跑，统计成功率。

流程：随机三块布局 → front 相机 192×192 观测 → 策略出动作 → 物理步进 → 判定是否入盒。

跑法：
  D:/mujoco-env/Scripts/python.exe eval_policy_sim.py --ckpt D:/lerobot-work/physvla_012000/pretrained_model --n 20
注：需要 mujoco + torch(CUDA)；用 D:/mujoco-env（它装了 mujoco 和 torch）跑不了 lerobot，
    所以这个脚本用 D:/smolvla-env，并在里面补 mujoco（见 README 说明）。
"""
import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from demo_multi import BIN, COLORS, CUBE_HALF
from demo_smooth import Robot

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
REST = np.zeros(5)
STEPS_PER_ACTION = 17        # 34ms @ 2ms = 30fps，与训练时一致
IMG = 512


def build_obs(sim, img_rgb, task):
    import torch
    im = torch.from_numpy(img_rgb.copy()).permute(2, 0, 1).float() / 255.0
    st = np.concatenate([
        np.rad2deg([sim.d.qpos[sim.qa[n]] for n in ARM]),
        [np.rad2deg(sim.d.qpos[sim.qa["gripper"]])]]).astype(np.float32)
    return {
        "observation.images.camera1": im.unsqueeze(0),
        "observation.state": torch.from_numpy(st).unsqueeze(0),
        "task": [task],
    }


def run_episode(policy, pre, post, target, seed, render_dir=None, trace=False, chunk1=False, single=False):
    import cv2
    import mujoco
    import torch

    rng = random.Random(seed)
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}

    # 随机布局（必须与采集完全同分布：采集时 AREA 过滤掉了 y < -0.170 的点）
    import demo_multi as DM
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]
    pts = DM.sample_layout(rng)
    assign = dict(zip(rng.sample(COLORS, 3), pts))
    mujoco.mj_resetData(m, d)
    for c in COLORS:
        if single and c != target:
            pos = [0.55, 0.10 + 0.06 * COLORS.index(c), CUBE_HALF]
        else:
            pos = [assign[c][0], assign[c][1], CUBE_HALF]
        d.qpos[qj[c]:qj[c] + 3] = pos
        d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
    r.set_arm(REST)
    d.qpos[r.qa["gripper"]] = 0.90
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    task = "put the %s cube into the %s box" % (target.upper(), target.upper())
    ren = mujoco.Renderer(m, 512, 512)
    bx, by = BIN[target]

    # 逐 episode 清空动作队列（官方接口是 policy.reset()，直接置 _queues=None 会崩）
    policy.reset()

    frames = []
    for step in range(160):          # 160×34ms ≈ 5.4s
        ren.update_scene(d, camera=r.cam)
        img = ren.render().copy()
        small = img if img.shape[0] == IMG else cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)
        obs = build_obs(r, small, task)
        obs = pre(obs)
        if chunk1:
            # 每步重规划：只用最新预测的第一个动作，彻底避开 50 步开环
            with torch.inference_mode():
                chunk = policy.predict_action_chunk(obs)
            act = post(chunk[:, 0, :])
        else:
            with torch.inference_mode():
                act = policy.select_action(obs)
            act = post(act)
        a = np.asarray(act).reshape(-1)[:6]
        for j, n in enumerate(ARM):
            d.ctrl[cj[n]] = np.deg2rad(float(a[j]))
        d.ctrl[cj["gripper"]] = np.deg2rad(float(a[5]))   # 第6维是"度"，执行器要弧度
        for _ in range(STEPS_PER_ACTION):
            mujoco.mj_step(m, d)
        if trace and (step % 8 == 0 or step < 3):
            q = np.rad2deg([d.qpos[r.qa[n]] for n in ARM])
            cp = d.qpos[qj[target]:qj[target] + 3]
            pc = r.pinch()
            dd = {c: np.hypot(pc[0] - d.qpos[qj[c]], pc[1] - d.qpos[qj[c] + 1]) * 1000
                  for c in COLORS}
            print("  t=%3d 夹持点(%.3f,%.3f) 距红%.0f 绿%.0f 蓝%.0f | 爪%5.1f° 方块z=%.3f"
                  % (step, pc[0], pc[1], dd["red"], dd["green"], dd["blue"],
                     np.rad2deg(d.qpos[r.qa["gripper"]]), cp[2]), flush=True)
        if render_dir:
            frames.append(img)

    ren.close()
    fin = d.qpos[qj[target]:qj[target] + 3].copy()
    err = float(np.hypot(fin[0] - bx, fin[1] - by))
    ok = err < 0.035 and fin[2] > 0.010
    if render_dir and frames:
        import cv2 as _cv
        for i, f in enumerate(frames[::6]):
            _cv.imwrite(os.path.join(render_dir, "ep%03d_f%03d.png" % (seed % 1000, i)),
                        _cv.cvtColor(f, _cv.COLOR_RGB2BGR))
    return {"ok": ok, "bin_err_mm": err * 1000, "cube": fin.tolist(), "assign": assign}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--render-dir", default=None)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--replan", type=int, default=0, help="n_action_steps，0=用配置默认")
    ap.add_argument("--chunk1", action="store_true", help="每步重规划（只取预测的第一个动作）")
    ap.add_argument("--single", action="store_true", help="场上只留目标方块（排除选色）")
    a = ap.parse_args()

    import torch
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(a.ckpt).to(a.device).eval()
    if a.replan > 0:
        policy.config.n_action_steps = a.replan
        print("  动作分块改为每 %d 步重规划" % a.replan)
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=a.ckpt)
    print("策略已加载:", a.ckpt, " device:", a.device, flush=True)

    if a.render_dir:
        os.makedirs(a.render_dir, exist_ok=True)

    rows = []
    for i in range(a.n):
        tgt = COLORS[i % 3]
        try:
            res = run_episode(policy, pre, post, tgt, a.seed0 + i, a.render_dir, a.trace, a.chunk1, a.single)
        except Exception as e:
            print("%2d %-5s 异常: %s" % (i + 1, tgt, repr(e)[:120]), flush=True)
            rows.append({"ok": False, "reason": "exception"})
            continue
        rows.append(res)
        print("%2d %-5s %s  落盒偏差 %5.1fmm"
              % (i + 1, tgt, "✓" if res["ok"] else "✗", res["bin_err_mm"]), flush=True)

    n_ok = sum(1 for r in rows if r.get("ok"))
    print("\n==== 成功率 %d/%d = %.0f%% ====" % (n_ok, len(rows), 100 * n_ok / max(len(rows), 1)))
    ok_err = [r["bin_err_mm"] for r in rows if r.get("ok")]
    if ok_err:
        print("成功样本落盒偏差 中位 %.1fmm 最大 %.1fmm" % (np.median(ok_err), max(ok_err)))
    json.dump(rows, open(os.path.join(a.render_dir or ".", "eval_result.json"), "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
