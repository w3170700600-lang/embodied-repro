# -*- coding: utf-8 -*-
"""颜色分割的光照鲁棒性：固定 RGB 阈值 vs HSV 色相区间。

真机要面对的光照变化（仿真里可以模拟）：
  亮度偏移（阴天/室内灯）、色温偏移（暖光/冷光）、光源方向变化（侧光造成强明暗对比）。

固定 RGB 阈值（现在用的 r>110 & r>g+45 ...）对**强度**很敏感：
亮度整体降 40% 就全线失效。HSV 的色相 H 对强度几乎不敏感，只要求饱和度 S 还够。
本脚本测三色在顶面/侧面/盒壁的实际 H/S/V 分布，并在 7 种光照下对比两种分割的召回。
"""
import cv2
import mujoco
import numpy as np

import calib_front as CAL
import percept_top as PT
from demo_multi import COLORS, CUBE_HALF
from demo_smooth import Robot
from diag_top2 import Proj

IMG = 512
CUBE_TOP = 2 * CUBE_HALF

# OpenCV 的 H 是 0-180（度制的一半）
HSV_RANGE = {"red": [(0, 14), (160, 180)], "green": [(35, 90)], "blue": [(95, 140)]}


def hsv_mask(img, color, smin=70, vmin=35):
    """色相区间 + 饱和度/亮度下限。不依赖绝对亮度水平。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    m = np.zeros(h.shape, bool)
    for lo, hi in HSV_RANGE[color]:
        m |= (h >= lo) & (h <= hi)
    return m & (s >= smin) & (v >= vmin)


VARIANTS = [
    ("基准", {}),
    ("亮度-40%", dict(diff_scale=0.60)),
    ("亮度+35%", dict(diff_scale=1.35)),
    ("暖光", dict(diff_rgb=(1.00, 0.72, 0.50))),
    ("冷光", dict(diff_rgb=(0.62, 0.78, 1.00))),
    ("强侧光", dict(main_dir=(-0.75, 0.30, -0.60))),
    ("顶光直射", dict(main_dir=(0.0, 0.0, -1.0))),
]


def apply_light(m, base, v):
    """按变体改 MuJoCo 的两盏方向光。base 是原始参数。"""
    m.light_dir[:] = base["dir"]
    m.light_diffuse[:] = base["diffuse"]
    if "diff_scale" in v:
        m.light_diffuse[:] = np.clip(base["diffuse"] * v["diff_scale"], 0, 1)
    if "diff_rgb" in v:
        m.light_diffuse[:] = np.clip(base["diffuse"] * np.array(v["diff_rgb"]), 0, 1)
    if "main_dir" in v:
        m.light_dir[0] = np.array(v["main_dir"], float)


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    ren = mujoco.Renderer(m, IMG, IMG)
    pr = Proj(m, d, "front")
    base = {"dir": m.light_dir.copy(), "diffuse": m.light_diffuse.copy()}

    # 固定布局：三块分开摆，互不遮挡
    lay = {"red": (0.240, -0.150), "green": (0.268, -0.120), "blue": (0.296, -0.150)}
    mujoco.mj_resetData(m, d)
    for c in COLORS:
        d.qpos[qj[c]:qj[c] + 3] = [lay[c][0], lay[c][1], CUBE_HALF]
        d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
    r.set_arm(np.zeros(5))
    d.qpos[r.qa["gripper"]] = 0.90
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    # 真值顶面多边形
    tops = {}
    for c in COLORS:
        x, y = lay[c]
        h = CUBE_HALF
        pts = [(x - h, y - h, CUBE_TOP), (x + h, y - h, CUBE_TOP),
               (x + h, y + h, CUBE_TOP), (x - h, y + h, CUBE_TOP)]
        mk = np.zeros((IMG, IMG), np.uint8)
        cv2.fillPoly(mk, [np.array([pr(p) for p in pts], np.int32)], 1)
        tops[c] = mk.astype(bool)

    print("=== 基准光照下三色的 HSV 分布（顶面 / 侧面用整块 mask 近似）===")
    apply_light(m, base, {})
    mujoco.mj_forward(m, d)
    ren.update_scene(d, camera=r.cam)
    img = ren.render().copy()
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    for c in COLORS:
        roi = tops[c]
        H, S, V = hsv[:, :, 0][roi], hsv[:, :, 1][roi], hsv[:, :, 2][roi]
        print("  %-5s H 中位 %3.0f (p5 %3.0f p95 %3.0f) | S 中位 %3.0f (p5 %3.0f) | V 中位 %3.0f"
              % (c, np.median(H), np.percentile(H, 5), np.percentile(H, 95),
                 np.median(S), np.percentile(S, 5), np.median(V)))

    print("\n=== 各光照下的顶面召回率（顶面区域内被正确判为该色的比例）===")
    print("  %-9s %s" % ("", "  ".join("%-11s" % c for c in COLORS)))
    for name, v in VARIANTS:
        apply_light(m, base, v)
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera=r.cam)
        img = ren.render().copy()
        row_rgb, row_hsv = [], []
        for c in COLORS:
            tr = tops[c]
            old = CAL.mask_of(img, c)[tr].mean() * 100
            new = hsv_mask(img, c)[tr].mean() * 100
            # 同时看"误检"：整幅图里被判为该色的像素里，落在顶面外的比例
            fp_old = (CAL.mask_of(img, c) & ~tr).sum() / max(CAL.mask_of(img, c).sum(), 1) * 100
            fp_new = (hsv_mask(img, c) & ~tr).sum() / max(hsv_mask(img, c).sum(), 1) * 100
            row_rgb.append("%5.1f/%-5.1f" % (old, fp_old))
            row_hsv.append("%5.1f/%-5.1f" % (new, fp_new))
        print("  %-9s %s" % (name, "  ".join("%-11s" % x for x in row_rgb)) + "   ← 固定RGB")
        print("  %-9s %s" % ("", "  ".join("%-11s" % x for x in row_hsv)) + "   ← HSV")
    print("\n  格式：顶面召回% / 图内误检占比%")

    apply_light(m, base, {})
    ren.close()


if __name__ == "__main__":
    main()
