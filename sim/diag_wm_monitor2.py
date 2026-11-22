# -*- coding: utf-8 -*-
"""统计验证：世界模型的"预测误差"能否作为抓取失败的早期信号。

判据思路：沿真实轨迹滚动预测 25 步（100ms），取全程最大预测误差
（或合爪阶段的最大误差）作为异常分数。分数越高越可能失败。

为什么只看合爪阶段：下探段是自由空间，预测误差恒定在 0.4mm，没有信息；
真正出问题是在爪指接触方块、方块被推走的时候。

产出：阈值扫描表（准确率 / 召回 / 误报）+ 成功与失败两组的分数分布。
"""
import random

import mujoco
import numpy as np

from demo_multi import COLORS, CUBE_HALF, sample_layout
from demo_smooth import HOME, Robot, ease
from diag_wm_monitor import record_trial
from world_model.wm18 import WorldModel18

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
OPEN, SHUT = 0.55, -0.10
HORIZON = 25
STEP_SKIP = 4        # 每 4 个记录点做一次预测（=16ms），够密且快


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    dj = {c: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    PARK = {c: (0.55, 0.10 + 0.06 * i) for i, c in enumerate(COLORS)}
    wm = WorldModel18("world_model/model_hinge2.npz")

    import demo_multi as DM
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]

    rows = []
    n = 60
    for ep in range(n):
        rng = random.Random(9200 + ep)
        tgt = COLORS[ep % 3]
        lay = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))
        if rng.random() < 0.4:
            dx = dy = 0.0
        else:
            dx, dy = rng.uniform(-0.011, 0.011), rng.uniform(-0.011, 0.011)
        mujoco.mj_resetData(m, d)
        for c in COLORS:
            d.qpos[qj[c]:qj[c] + 3] = [lay[c][0], lay[c][1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        tg = np.array([lay[tgt][0] + dx, lay[tgt][1] + dy, CUBE_HALF])
        S, A, tag, z = record_trial(r, d, m, cj, qj[tgt], dj[tgt], tg)

        # 只评"合爪段及之后"（tag>=1），并累计误差
        errs_close, errs_all = [], []
        for i in range(0, len(S) - HORIZON - 1, STEP_SKIP):
            pred = wm.rollout(S[i], A[i:i + HORIZON])[-1]
            e = float(np.linalg.norm(pred[12:15] - S[i + HORIZON][12:15]) * 1000)
            errs_all.append(e)
            if tag[i] >= 1:
                errs_close.append(e)
        ok = z > CUBE_HALF + 0.02
        rows.append((ok, float(np.hypot(dx, dy) * 1000),
                     max(errs_all), np.percentile(errs_all, 90),
                     max(errs_close) if errs_close else 0.0,
                     np.percentile(errs_close, 90) if errs_close else 0.0))
        if (ep + 1) % 9 == 0:
            print("  已测 %d/%d" % (ep + 1, n), flush=True)

    ok = np.array([x[0] for x in rows])
    mx = np.array([x[2] for x in rows])
    p90 = np.array([x[3] for x in rows])
    cp90 = np.array([x[5] for x in rows])
    print("\n=== %d 集（成功 %d / 失败 %d）===" % (len(rows), ok.sum(), (~ok).sum()))
    print("  成功组：max误差 中位 %5.1f p90 %5.1f | 合爪段 p90 中位 %4.1f p90 %4.1f"
          % (np.median(mx[ok]), np.percentile(mx[ok], 90), np.median(cp90[ok]), np.percentile(cp90[ok], 90)))
    print("  失败组：max误差 中位 %5.1f p90 %5.1f | 合爪段 p90 中位 %4.1f p90 %4.1f"
          % (np.median(mx[~ok]) if (~ok).any() else -1, np.percentile(mx[~ok], 90) if (~ok).any() else -1,
             np.median(cp90[~ok]) if (~ok).any() else -1, np.percentile(cp90[~ok], 90) if (~ok).any() else -1))

    for nm, feat, ths in (("全程 max 误差", mx, (6, 8, 10, 12, 15, 20)),
                          ("合爪段 p90 误差", cp90, (1.5, 2.0, 2.5, 3.0, 3.5, 4.0))):
        print("\n=== 判据：%s ===" % nm)
        print("  %-8s %-8s %-12s %-8s" % ("阈值", "准确率", "召回", "误报"))
        best = None
        for th in ths:
            pred_bad = feat > th
            acc = (pred_bad == (~ok)).mean()
            rec = pred_bad[~ok].mean() if (~ok).any() else 0
            fp = pred_bad[ok].mean() if ok.any() else 0
            print("  %-8.1f %-8.0f%% %-12.0f%% %-8.0f%%" % (th, acc * 100, rec * 100, fp * 100))
            if best is None or acc > best[1]:
                best = (th, acc)
        print("  → 最佳阈值 %.1f，准确率 %.0f%%" % (best[0], best[1] * 100))


if __name__ == "__main__":
    main()
