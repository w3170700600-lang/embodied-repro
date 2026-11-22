# -*- coding: utf-8 -*-
"""部分可观测下，WM 与经典估计器的正面比较。

这是"世界模型到底值不值"的核心问题，而且能做得干净：
  动作全已知（控制器下发的目标），但**观测稀疏**（每隔 N 步才看一次相机）。
  间隙里要估计方块在哪，三种做法：
    · 零阶保持（ZOH）：假设它没动 —— 最笨但常用的基线
    · 线性外推（LV）：用最后一次观测到的速度外推
    · 世界模型：用 (状态, 动作) 递推
  如果 WM 赢不了这两种经典估计器，那"部分可观测"也救不了它。

数据直接用 out/wm_explore/explore.npz（200 集随机动作，4ms/步），
不需要跑仿真，几秒出结果。
"""
import numpy as np

from world_model.wm18 import WorldModel18

DATA = "out/wm_explore/explore.npz"


def main():
    z = np.load(DATA)
    S, A, E = z["states"], z["actions"], z["episode"]
    wm = WorldModel18("world_model/model_hinge2.npz")
    dt = float(z["dt"])

    print("观测间隔 → 三种估计器的位置误差（mm，方块水平位置）")
    print("  %-10s %-14s %-14s %-14s %s" % ("间隔(ms)", "零阶保持", "线性外推", "世界模型", "WM 是否最优"))
    for gap in (5, 10, 20, 40, 80):
        e_zoh, e_lv, e_wm = [], [], []
        for ep in np.unique(E)[:40]:                     # 用 40 集，够统计
            idx = np.where(E == ep)[0]
            if len(idx) < gap + 40:
                continue
            for start in range(0, len(idx) - gap - 1, 7):
                i0 = idx[start]
                i1 = idx[start + gap]
                s0, s1 = S[i0].astype(np.float64), S[i1].astype(np.float64)
                # 只统计"方块确实在动"的片段，否则两个基线误差恒为 0，比较没意义
                if np.linalg.norm(s1[12:15] - s0[12:15]) < 0.0015:
                    continue
                acts = A[i0:i0 + gap]

                # 零阶保持
                p_zoh = s0[12:15]
                # 线性外推
                p_lv = s0[12:15] + s0[15:18] * dt * gap
                # 世界模型
                s = s0.copy()
                for a in acts:
                    s = wm.step(s, a)
                p_wm = s[12:15]

                true = s1[12:15]
                e_zoh.append(np.linalg.norm(p_zoh - true) * 1000)
                e_lv.append(np.linalg.norm(p_lv - true) * 1000)
                e_wm.append(np.linalg.norm(p_wm - true) * 1000)

        if len(e_wm) < 20:
            print("  %-10.0f 样本不足（%d）" % (gap * dt * 1000, len(e_wm)))
            continue
        mz, ml, mw = np.median(e_zoh), np.median(e_lv), np.median(e_wm)
        best = "✓" if mw < min(mz, ml) else ("≈" if mw < min(mz, ml) * 1.15 else "✗")
        print("  %-10.0f %-14.2f %-14.2f %-14.2f %s" % (gap * dt * 1000, mz, ml, mw, best))

    # 再看"多模态"场景：动作突变（接触/撞击）——线性外推会崩，WM 应该更好
    print("\n只看动作剧烈变化的片段（|Δ动作| 前 20%），这类片段才是 WM 的机会：")
    dA = np.linalg.norm(np.diff(A, axis=0), axis=1)
    thr = np.percentile(dA, 80)
    print("  %-10s %-14s %-14s %-14s" % ("间隔(ms)", "零阶保持", "线性外推", "世界模型"))
    for gap in (10, 20, 40):
        e_zoh, e_lv, e_wm = [], [], []
        for ep in np.unique(E)[:40]:
            idx = np.where(E == ep)[0]
            for start in range(0, len(idx) - gap - 1, 3):
                i0 = idx[start]
                if i0 + gap >= len(A) or dA[min(i0, len(dA) - 1)] < thr:
                    continue
                i1 = idx[start + gap]
                s0, s1 = S[i0].astype(np.float64), S[i1].astype(np.float64)
                if np.linalg.norm(s1[12:15] - s0[12:15]) < 0.0015:
                    continue
                p_zoh = s0[12:15]
                p_lv = s0[12:15] + s0[15:18] * dt * gap
                s = s0.copy()
                for a in A[i0:i0 + gap]:
                    s = wm.step(s, a)
                true = s1[12:15]
                e_zoh.append(np.linalg.norm(p_zoh - true) * 1000)
                e_lv.append(np.linalg.norm(p_lv - true) * 1000)
                e_wm.append(np.linalg.norm(s[12:15] - true) * 1000)
        if not e_wm:
            continue
        print("  %-10.0f %-14.2f %-14.2f %-14.2f"
              % (gap * dt * 1000, np.median(e_zoh), np.median(e_lv), np.median(e_wm)))


if __name__ == "__main__":
    main()
