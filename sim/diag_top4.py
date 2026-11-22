# -*- coding: utf-8 -*-
"""顶面定位的三种方案在 8 种光照下的对比。

暴露的问题（diag_light.py）：亮度比例法在光照强度变化时失效——
顶面已经过曝到 255 饱和，顶面/侧面亮度比从 0.64 变成 (255/221)=1.15，
0.72 的比例切不动，侧面被当成顶面 → 偏 8~15px；暖光/冷光下更糟到 176px。

几何法思路（不依赖任何亮度）：
  正方体在俯视相机下的投影是**六边形**——顶面四边形 + 朝相机侧面的梯形，
  共享"前上"两个顶点。把轮廓按 y 排序，**y 最小的 4 个点正好是顶面四边形的四角**：
  后上左、后上右（最小 y）、前上左、前上右（次小 y）；最下面 2 个是侧面的底边。
  求这 4 点的对角线交点即可，与光照完全无关。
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


def diag_center(p0, p1, p2, p3):
    """四边形对角线 p0-p2 与 p1-p3 的交点（要求按凸包顺序给出 4 顶点）。"""
    r, s = p2 - p0, p3 - p1
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return None
    t = ((p1[0] - p0[0]) * s[1] - (p1[1] - p0[1]) * s[0]) / den
    return p0 + t * r


def geom_top(img, color, excl=None):
    """几何法：颜色掩码（不按亮度分层）→ 最大轮廓 → 取 y 最小 4 点 → 对角线交点。"""
    mk = PT.color_mask(img, color)
    if excl is not None:
        mk &= excl
    mk = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mk, 8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < PT.MIN_AREA:
        return None
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    for eps in (0.012, 0.02, 0.03, 0.045):
        ap = cv2.approxPolyDP(cnt, eps * peri, True).reshape(-1, 2)
        if len(ap) >= 5:          # 至少五边形才说明看得到侧面，能用"上 4 点"法
            break
    else:
        return None
    q = ap[np.argsort(ap[:, 1])[:4]].astype(float)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    return diag_center(q[0], q[1], q[2], q[3])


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
    cases = [dict(zip(random.Random(7400 + i).sample(COLORS, 3), sample_layout(random.Random(7400 + i))))
             for i in range(20)]

    print("%-10s %-22s %-22s" % ("光照", "亮度比例法(当前)", "几何法(上4点)"))
    tot = {"lum": [], "geo": []}
    for name, v in VARIANTS:
        apply_light(m, base, v)
        e_lum, e_geo, m_lum, m_geo = [], [], 0, 0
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
                b = PT.pick(PT.top_candidates(img, c, excl))
                if b is None:
                    m_lum += 1
                else:
                    e_lum.append(np.hypot(b[0] - gt[0], b[1] - gt[1]))
                g = geom_top(img, c, excl)
                if g is None:
                    m_geo += 1
                else:
                    e_geo.append(np.hypot(g[0] - gt[0], g[1] - gt[1]))
        for key, arr in (("lum", e_lum), ("geo", e_geo)):
            tot[key] += list(arr)
        print("  %-9s %5.2f/%5.2f/%6.1f 漏%d   %5.2f/%5.2f/%6.1f 漏%d"
              % (name, np.median(e_lum), np.percentile(e_lum, 90), max(e_lum), m_lum,
                 np.median(e_geo), np.percentile(e_geo, 90), max(e_geo), m_geo))

    apply_light(m, base, {})
    ren.close()
    print("\n=== 汇总 480 观测 ===")
    for key, nm in (("lum", "亮度比例法"), ("geo", "几何法")):
        a = np.array(tot[key])
        print("  %-8s 中位 %.2f  p90 %.2f  max %.1f  >4px %d 个"
              % (nm, np.median(a), np.percentile(a, 90), a.max(), (a > 4).sum()))


if __name__ == "__main__":
    main()
