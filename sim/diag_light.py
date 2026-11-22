# -*- coding: utf-8 -*-
"""光照扰动下的端到端定位误差（不只是掩码召回）。

指标是"检测出的顶面中心 vs 真值投影"的像素误差——这是真正影响抓取的量。
7 种光照 × 20 组三块布局，看漏检和误差尾部会不会炸。
"""
import random

import cv2
import mujoco
import numpy as np

import percept_top as PT
from demo_multi import COLORS, CUBE_HALF, sample_layout
from demo_smooth import Robot
from diag_top2 import Proj, bin_polys

IMG = 512
CUBE_TOP = 2 * CUBE_HALF

VARIANTS = [
    ("基准", {}),
    ("亮度-40%", dict(diff_scale=0.60)),
    ("亮度+35%", dict(diff_scale=1.35)),
    ("暖光", dict(diff_rgb=(1.00, 0.72, 0.50))),
    ("冷光", dict(diff_rgb=(0.62, 0.78, 1.00))),
    ("强侧光", dict(main_dir=(-0.75, 0.30, -0.60))),
    ("顶光直射", dict(main_dir=(0.0, 0.0, -1.0))),
    ("低角度掠射", dict(main_dir=(-0.92, 0.15, -0.36))),
]


def apply_light(m, base, v):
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
    excl = PT.exclude_mask((IMG, IMG), bin_polys(pr))
    base = {"dir": m.light_dir.copy(), "diffuse": m.light_diffuse.copy()}

    import demo_multi as DM
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]

    cases = []
    for i in range(20):
        rng = random.Random(7400 + i)
        lay = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))
        cases.append(lay)

    print("%-10s %-6s %s" % ("光照", "漏检", "像素误差 中位 / p90 / max  (≈mm)"))
    allbad = 0
    for name, v in VARIANTS:
        apply_light(m, base, v)
        errs, miss = [], 0
        for lay in cases:
            mujoco.mj_resetData(m, d)
            for c in COLORS:
                d.qpos[qj[c]:qj[c] + 3] = [lay[c][0], lay[c][1], CUBE_HALF]
                d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
            r.set_arm(np.zeros(5))
            d.qpos[r.qa["gripper"]] = 0.90
            d.qvel[:] = 0
            mujoco.mj_forward(m, d)
            ren.update_scene(d, camera=r.cam)
            img = ren.render().copy()
            for c in COLORS:
                gt = pr((lay[c][0], lay[c][1], CUBE_TOP))
                best = PT.pick(PT.top_candidates(img, c, excl))
                if best is None:
                    miss += 1
                    continue
                errs.append(float(np.hypot(best[0] - gt[0], best[1] - gt[1])))
        a = np.array(errs)
        print("  %-9s %2d/%2d  %5.2f / %5.2f / %6.2f  (%.1f / %.1f / %.1f)"
              % (name, miss, len(cases) * 3, np.median(a), np.percentile(a, 90), a.max(),
                 np.median(a) * 1.15, np.percentile(a, 90) * 1.15, a.max() * 1.15))
        allbad += int((a > 4).sum())
        if name == "暖光":
            cv2.imwrite("out/_light_warm.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    apply_light(m, base, {})
    ren.close()
    print("\n误差 >4px 的观测共 %d 个（8 种光照 × 20 布局 × 3 色 = 480）" % allbad)


if __name__ == "__main__":
    main()
