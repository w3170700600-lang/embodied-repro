# -*- coding: utf-8 -*-
"""物理示教采集：每集 = 三块同场、按颜色选一块、真接触抓取 → 入同色盒。

记录内容（每集一个 npz）：
  images  (T,96,96,3) uint8   第三人称 front 相机（640x480 居中裁方 → 96）
  states  (T,9)      float32  [arm5(deg), gripper(deg), cube_xyz(m)]
  actions (T,6)      float32  [arm5(deg), gripper(deg)]  —— 下发的目标值
  task    str                  "put the RED cube into the RED box"

用法：
  python collect_phys.py --n 1 --preview     # 采 1 集并打印样例
  python collect_phys.py --n 100 --out out/phys_ds
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from demo_multi import COLORS
from phys_demo import run_retry

IMG = 512
SIDE = 512         # 渲染即 512x512，不裁不缩


def proc_img(img):
    """640x480 → 居中裁 480x480 → 96x96。"""
    h, w = img.shape[:2]
    x0 = (w - SIDE) // 2
    sq = img[:, x0:x0 + SIDE]
    return cv2.resize(sq, (IMG, IMG), interpolation=cv2.INTER_AREA)


def collect_one(target, seed, normal_only=False):
    frames, states, actions = [], [], []
    last = [-1]

    def on_step(idx, img, st, ac):
        if idx <= last[0]:          # 重试换了策略，step 归零 → 清空上一次的数据
            frames.clear(); states.clear(); actions.clear()
        last[0] = idx
        frames.append(proc_img(img))
        states.append(st)
        actions.append(ac)

    res = run_retry(target, seed, on_step=on_step, normal_only=normal_only)
    if not res["ok"]:
        return None, res
    return {
        "images": np.stack(frames).astype(np.uint8),
        "states": np.stack(states).astype(np.float32),
        "actions": np.stack(actions).astype(np.float32),
        "task": "put the %s cube into the %s box" % (target.upper(), target.upper()),
    }, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=2000)
    ap.add_argument("--out", default="out/phys_ds512")
    ap.add_argument("--start-id", type=int, default=1)
    ap.add_argument("--normal-only", action="store_true",
                    help="只用无补偿策略（数据单峰，A 阶段根治用）")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    # 分批采集时要接续已有的 meta（否则每批都会把前一批的记录冲掉）
    mp = os.path.join(a.out, "meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp, encoding="utf-8"))
        print("接续已有 meta：已有 %d 集" % len(meta.get("episodes", [])))
    else:
        meta = {"format": "vla_sim_phys_v1", "img": IMG, "fps": 30,
            "state_dim": 9, "action_dim": 6,
            "state_desc": "arm5(deg)+gripper(deg)+cube_xyz(m)",
            "action_desc": "arm5(deg)+gripper(deg)",
            "camera": "front (real-robot aligned, third person)",
            "episodes": []}

    kept, tried, t0 = 0, 0, time.time()
    while kept < a.n:
        tgt = COLORS[(a.start_id + kept - 1) % 3]
        seed = a.seed0 + tried
        tried += 1
        ep, res = collect_one(tgt, seed, a.normal_only)
        if ep is None:
            print("  seed %d %-5s 失败(%s)，重采" % (seed, tgt, res["reason"]), flush=True)
            if tried > a.n * 6:
                print("失败过多，停止"); break
            continue

        eid = a.start_id + kept
        path = os.path.join(a.out, "ep%03d.npz" % eid)
        np.savez_compressed(path, **ep)
        meta["episodes"].append({
            "id": eid, "color": tgt, "seed": seed, "frames": int(ep["images"].shape[0]),
            "task": ep["task"], "contacts": res["contacts"],
            "push_mm": round(res["grasp_push_mm"], 1),
            "lift_mm": round(res["lift_mm"], 1),
            "bin_err_mm": round(res["bin_err_mm"], 1),
            "plan": res.get("plan", "-"), "attempt": res.get("attempt", 1)})
        kept += 1
        print("ep%03d %-5s seed=%-5d %3d 帧  %s 推移%.1fmm 抬升%.0fmm 落盒%.1fmm"
              % (eid, tgt, seed, ep["images"].shape[0], res.get("plan", "-"),
                 res["grasp_push_mm"], res["lift_mm"], res["bin_err_mm"]), flush=True)

    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n采到 %d 集，尝试 %d 次，用时 %.1f 分钟 → %s"
          % (kept, tried, (time.time() - t0) / 60, a.out))

    if a.preview and kept:
        print("\n==== 样例数据（ep001）====")
        for k in ("images", "states", "actions"):
            arr = ep[k]
            print("%-8s shape=%s dtype=%s  min=%.2f max=%.2f"
                  % (k, arr.shape, arr.dtype, float(arr.min()), float(arr.max())))
        print("task:", ep["task"])
        print("\nstates 前 3 帧 / 后 3 帧：")
        print("  [arm1..5(deg) | gripper(deg) | cube x,y,z]")
        for i in list(range(3)) + list(range(-3, 0)):
            st = ep["states"][i]
            print("   f%-4d %s | cube (%.3f,%.3f,%.3f)"
                  % (i, np.round(st[:6], 1), st[6], st[7], st[8]))
        print("\nactions 前 3 帧 / 后 3 帧：")
        print("  [arm1..5(deg) | gripper(deg)]")
        for i in list(range(3)) + list(range(-3, 0)):
            print("   f%-4d %s" % (i, np.round(ep["actions"][i], 1)))
        print("\nstates/actions 逐维范围：")
        print("  state min %s" % np.round(ep["states"].min(0), 1))
        print("  state max %s" % np.round(ep["states"].max(0), 1))
        print("  act   min %s" % np.round(ep["actions"].min(0), 1))
        print("  act   max %s" % np.round(ep["actions"].max(0), 1))

        n = ep["images"].shape[0]
        idx = [0, n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5, n - 1]
        tiles = [cv2.resize(ep["images"][i], (240, 240), interpolation=cv2.INTER_NEAREST) for i in idx]
        grid = np.hstack(tiles)
        cv2.imwrite(os.path.join("out", "_sample_frames.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print("\n样例帧已存 out/_sample_frames.png（6 帧，96→240 放大）")


if __name__ == "__main__":
    main()
