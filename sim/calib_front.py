# -*- coding: utf-8 -*-
"""前视相机（第三人称）颜色定位标定：像素 → 桌面世界坐标 (z=0.015)。

为什么需要它：VLA 的视觉 token 粒度只能到 ~30mm 深度，抓取要 ±5mm。
经典颜色分割不受 token 限制，只要标定够准，就能提供精确的方块位置。

做法：
  1. 在台面上铺网格，把目标色方块放到每个格点，渲染 512×512（与采集一致）
  2. 颜色掩码取最大连通域，用 bbox 中心作为观测像素
  3. DLT 拟合单应 H: (px,py) → (x,y)，棋盘式留出验证

跑法：D:/mujoco-env/Scripts/python.exe calib_front.py
"""
import itertools
import json
import os

import cv2
import mujoco
import numpy as np

from demo_multi import COLORS, CUBE_HALF
from demo_smooth import Robot

OUT = "out/calib_front.json"
PARK = {c: (0.55, 0.10 + 0.06 * i) for i, c in enumerate(COLORS)}


def render_target(r, qj, color, xy, size=512):
    m, d = r.m, r.d
    mujoco.mj_resetData(m, d)
    r.set_arm(np.zeros(5))
    d.qpos[r.qa["gripper"]] = 0.90
    for c in COLORS:
        p = [xy[0], xy[1]] if c == color else list(PARK[c])
        d.qpos[qj[c]:qj[c] + 3] = [p[0], p[1], CUBE_HALF]
        d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        d.qvel[qj[c]:qj[c] + 6] = 0
    mujoco.mj_forward(m, d)
    img = mujoco.Renderer(m, size, size).render() if False else None
    return d


def mask_of(img, color):
    r_, g_, b_ = img[:, :, 0].astype(int), img[:, :, 1].astype(int), img[:, :, 2].astype(int)
    if color == "red":
        return (r_ > 110) & (r_ > g_ + 45) & (r_ > b_ + 45)
    if color == "green":
        return (g_ > 100) & (g_ > r_ + 40) & (g_ > b_ + 30)
    return (b_ > 100) & (b_ > r_ + 40) & (b_ > g_ + 30)


def detect(img, color, band=None):
    """返回目标色最大连通域的 bbox 中心 (px, py) 与面积。band=(y0,y1) 只在该行带内搜索。

    band 用来排除彩色盒壁（盒子在画面下方，方块在台面中部）。
    """
    mk = mask_of(img, color).astype(np.uint8)
    if band is not None:
        keep = np.zeros_like(mk)
        keep[band[0]:band[1], :] = 1
        mk &= keep
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mk, 8)
    if n <= 1:
        return None, 0
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x0, y0, w, h = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP], stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]

    return (x0 + w / 2.0, y0 + h / 2.0), int(stats[k, cv2.CC_STAT_AREA])


def candidates(img, color):
    """返回该色的所有"像方块"的候选 [(cx, cy, area, w, h)]。

    为什么要筛形状/中心行：彩色盒壁同色且有时比方块还大（面积 661~1800 vs 方块 700~1500），
    单纯取最大连通域会拿到盒壁，直接导致定位偏 100mm+、抓空。
    """
    mk = mask_of(img, color).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mk, 8)
    out = []
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if a < 250:
            continue
        if not (18 <= w <= 70 and 18 <= h <= 70):     # 方块投影约 30×36；盒壁是细长条
            continue
        cy = y + h / 2.0
        if not (190 <= cy <= 308):                    # 方块在台面中部，盒壁在 310 以上
            continue
        out.append((float(x + w / 2.0), float(cy), int(a), int(w), int(h)))
    return out


def fit_homography(pix, world):
    """DLT：pix (N,2) → world (N,2)。"""
    A = []
    for (px, py), (X, Y) in zip(pix, world):
        A.append([px, py, 1, 0, 0, 0, -X * px, -X * py, -X])
        A.append([0, 0, 0, px, py, 1, -Y * px, -Y * py, -Y])
    A = np.asarray(A)
    _, _, Vt = np.linalg.svd(A)
    return Vt[-1].reshape(3, 3)


def apply_h(H, pix):
    p = np.array([pix[0], pix[1], 1.0])
    q = H @ p
    return q[0] / q[2], q[1] / q[2]


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    ren = mujoco.Renderer(m, 512, 512)

    xs = np.round(np.arange(0.200, 0.321, 0.020), 3)
    ys = np.round(np.arange(-0.170, -0.089, 0.020), 3)
    print("网格 %d × %d = %d 点" % (len(xs), len(ys), len(xs) * len(ys)))

    # 先用一个粗带通找方块所在行带（盒子在下方）
    rows = []
    for color, x, y in itertools.product(COLORS, xs, ys):
        render_target(r, qj, color, (x, y))
        ren.update_scene(d, camera=r.cam)
        img = ren.render().copy()
        # 全图检测（此时另两块已停远处，盒壁是同色但更靠下/更靠边）
        # 行带 [200,315]：方块所在（世界 y −0.09~−0.17 → py 260~298），盒子在 320 以下
        cen, area = detect(img, color, band=(200, 315))
        if cen is None:
            continue
        rows.append({"color": color, "world": [float(x), float(y)], "pix": [float(cen[0]), float(cen[1])], "area": area})

    print("采到 %d 个观测" % len(rows))
    areas = np.array([r["area"] for r in rows])
    print("连通域面积分布: 中位 %d  范围 %d~%d" % (np.median(areas), areas.min(), areas.max()))

    # 盒壁是细长条（面积大但宽高比极端）；方块投影接近方形 → 用宽高比过滤
    # 这里先用面积中位数附近 ±60% 作为门限
    med = np.median(areas)
    keep = [r for r in rows if 0.35 * med < r["area"] < 2.5 * med]
    print("面积过滤后 %d 个" % len(keep))

    # 棋盘留出：按 (i+j) 奇偶分两折，互相验证
    pix = np.array([r["pix"] for r in keep])
    wld = np.array([r["world"] for r in keep])
    idx = np.array([int(round((r["world"][0] - xs[0]) / 0.02) + round((r["world"][1] - ys[0]) / 0.02)) for r in keep])
    fold = idx % 2

    errs = []
    for f in (0, 1):
        tr, te = fold != f, fold == f
        if tr.sum() < 8 or te.sum() < 3:
            continue
        H = fit_homography(pix[tr], wld[tr])
        for p, w in zip(pix[te], wld[te]):
            px, py = apply_h(H, p)
            errs.append(np.hypot(px - w[0], py - w[1]) * 1000)
    errs = np.array(errs)
    print("\n留出验证误差: 中位 %.1fmm  均值 %.1f  p90 %.1f  最大 %.1f"
          % (np.median(errs), errs.mean(), np.percentile(errs, 90), errs.max()))

    H = fit_homography(pix, wld)
    resid = []
    for p, w in zip(pix, wld):
        px, py = apply_h(H, p)
        resid.append(np.hypot(px - w[0], py - w[1]) * 1000)
    resid = np.array(resid)
    print("全量拟合残差: 中位 %.1fmm  p90 %.1f  最大 %.1f" % (np.median(resid), np.percentile(resid, 90), resid.max()))

    json.dump({"H": H.tolist(), "img": 512, "camera": "front",
               "holdout_median_mm": float(np.median(errs)),
               "holdout_p90_mm": float(np.percentile(errs, 90)),
               "resid_median_mm": float(np.median(resid))},
              open(OUT, "w", encoding="utf-8"), indent=1)
    print("\n已保存", OUT)
    ren.close()


if __name__ == "__main__":
    main()
