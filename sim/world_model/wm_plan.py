# -*- coding: utf-8 -*-
"""用世界模型预演筛候选：给同一初始态下的若干候选动作，先预演结局，再用真值对账。

这是世界模型"参与决策"的最小闭环：
    候选动作 ──世界模型预演──> 预测结局 ──排序/挑选──> 只把最好的交给 MuJoCo
最后用 MuJoCo 把每个候选都真跑一遍，检查"预演的排序"和"真值的排序"是否一致
（Spearman 秩相关 + top-1 是否命中）。相关高才说明它能用来筛。

跑法：
    D://mujoco-env//Scripts//python.exe world_model/wm_plan.py
    D://mujoco-env//Scripts//python.exe world_model/wm_plan.py --offsets -10,-5,0,5,10 --steps 70
"""
import argparse
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for d in (ROOT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

import auto_grasp_flat as A
from grasp_slide import SlideSim
from wm_model import WorldModel, CUBE_P
from wm_preview import dof_ids, read_state, build_actions, make_start


def spearman(x, y):
    """秩相关，手写避免 scipy 依赖。"""
    def rank(v):
        v = np.asarray(v, float)
        order = v.argsort()
        r = np.empty_like(order, float)
        r[order] = np.arange(len(v), dtype=float)
        return r
    rx, ry = rank(x) - rank(x).mean(), rank(y) - rank(y).mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 1e-9 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=70, help="预演步数（短窗口才可信）")
    ap.add_argument("--offsets", default="-8,-4,0,4,8",
                    help="候选：shoulder_pan 水平偏置(度)，逗号分隔")
    ap.add_argument("--close-mm", type=float, default=18.0)
    a = ap.parse_args()
    offsets = [float(x) for x in a.offsets.split(",")]

    sim = SlideSim(A.SCENE)
    dofs = dof_ids(sim)
    wm = WorldModel()

    rows = []
    for off in offsets:
        s0, _ = make_start(sim, dofs)            # 每个候选都从同一初始态起跳
        acts = build_actions(a.steps, a.close_mm).copy()
        acts[:, 0] += off                        # 只动 shoulder_pan（水平推挤）

        pred = wm.rollout(s0, acts)              # 世界模型：预演
        xy0 = s0[CUBE_P][:2]
        d_pred = float(np.linalg.norm(pred[-1, CUBE_P][:2] - xy0))

        for i in range(len(acts)):               # MuJoCo：真跑
            sim.cmd(acts[i, :5], float(acts[i, 5]))
            sim.step()
        d_true = float(np.linalg.norm(read_state(sim, dofs)[CUBE_P][:2] - xy0))
        rows.append((off, d_pred, d_true))

    sim = None
    print("候选(水平偏置)   预测位移      真实位移")
    for off, dp, dt in rows:
        print("  %+7.1f°   %8.1f mm  %8.1f mm" % (off, dp * 1000, dt * 1000))

    preds = [r[1] for r in rows]
    truths = [r[2] for r in rows]
    rho = spearman(preds, truths)
    i_pred = int(np.argmax(preds))
    i_true = int(np.argmax(truths))
    hit = rows[i_pred][0] == rows[i_true][0]
    print("\nSpearman 秩相关 %.3f" % rho)
    print("预演推得最远 %+.1f° / 真值推得最远 %+.1f°  -> %s" %
          (rows[i_pred][0], rows[i_true][0], "命中" if hit else "未命中"))
    print("预测跨度 %.1f mm，真实跨度 %.1f mm" %
          ((max(preds) - min(preds)) * 1000, (max(truths) - min(truths)) * 1000))

    if rho >= 0.8 and hit:
        print("\n>>> 可用来筛：预演排序与真值基本一致。", flush=True)
    elif rho >= 0.5:
        print("\n>>> 弱可用：排序大致对，但别只信 top-1。", flush=True)
    else:
        print("\n>>> 暂不可用于细粒度筛选：预演分辨不出候选优劣。", flush=True)


if __name__ == "__main__":
    main()
