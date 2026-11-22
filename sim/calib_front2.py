# -*- coding: utf-8 -*-
"""前视相机颜色定位：加密网格 + 离群剔除的二次标定（每色一套）。

第一版用 7×5 网格，红/绿/蓝留出误差中位 0.7/1.2/2.2mm，但最大到 27mm——
离群点会直接把抓取搞砸（实测绿块 13.9mm 误差导致抓空）。
这里加密到 9×7 并做"拟合-剔除-重拟合"，把最大误差压下来。

跑法：D:/mujoco-env/Scripts/python.exe calib_front2.py
"""
import numpy as np
import mujoco

import calib_front as CAL
from demo_multi import COLORS
from demo_smooth import Robot

# 网格必须比工作区大一圈：实测工作区边缘点（y≈−0.165）恰好落在旧网格边界上，
# 二次曲面在边界处变成外推，误差从 1mm 涨到 14–16mm，直接导致抓空。
xs = np.round(np.arange(0.200, 0.3205, 0.015), 3)
ys = np.round(np.arange(-0.170, -0.0895, 0.0133), 3)
phi = lambda px, py: np.array([1.0, px, py, px * px, px * py, py * py])


def fit_robust(A, W, rounds=3):
    keep = np.ones(len(A), bool)
    coef = None
    for _ in range(rounds):
        coef, *_ = np.linalg.lstsq(A[keep], W[keep], rcond=None)
        res = np.hypot(*(A @ coef - W).T) * 1000
        thr = max(np.median(res[keep]) * 2.5, 4.0)
        keep = res <= thr
    return coef, keep, res


def main():
    r = Robot()
    m, d = r.m, r.d
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    ren = mujoco.Renderer(m, 512, 512)
    print("网格 %d × %d = %d 点/色" % (len(xs), len(ys), len(xs) * len(ys)))

    for color in COLORS:
        P, W = [], []
        for y in ys:
            for x in xs:
                CAL.render_target(r, qj, color, (x, y))
                ren.update_scene(d, camera=r.cam)
                cands = CAL.candidates(ren.render().copy(), color)
                if not cands:
                    continue
                # 标定时只有一个同色方块在台面 → 取面积最大者（已按形状/中心行筛过）
                best = max(cands, key=lambda c: c[2])
                P.append((best[0], best[1]))
                W.append([x, y])
        P, W = np.array(P), np.array(W)
        A = np.array([phi(p[0], p[1]) for p in P])

        # 留出（奇偶折）+ 稳健拟合
        fold = np.arange(len(P)) % 2
        ho = []
        for f in (0, 1):
            tr, te = fold != f, fold == f
            coef, _, _ = fit_robust(A[tr], W[tr])
            pred = A[te] @ coef
            ho += list(np.hypot(pred[:, 0] - W[te][:, 0], pred[:, 1] - W[te][:, 1]) * 1000)
        ho = np.array(ho)

        coef, keep, res = fit_robust(A, W)
        used = res[keep]
        print("%-5s n=%2d 剔除 %d | 留出: 中位 %.1f  p90 %.1f  max %.1f | 全量(内点): 中位 %.1f max %.1f"
              % (color, len(P), (~keep).sum(), np.median(ho), np.percentile(ho, 90), ho.max(),
                 np.median(used), used.max()))
        # 局部残差修正表：二次曲面只能拟合整体趋势，个别区域的系统性偏差
        # （透视 + 掩码可见面变化）留在残差里，运行时用最近邻残差补掉。
        resid_vec = (A @ coef) - W
        np.savez("out/calib_%s.npz" % color, coef=coef, pix=P[keep], resid=resid_vec[keep])
        np.save("out/calib_%s.npy" % color, coef)

    ren.close()
    print("\n已更新 out/calib_{red,green,blue}.npy（eval_hybrid 直接读这三个文件）")


if __name__ == "__main__":
    main()
