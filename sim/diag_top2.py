# -*- coding: utf-8 -*-
"""验证顶面分割的像素精度：真值顶面中心投影 vs 检测出的四边形对角线交点。

不经过标定，直接比像素 → 把"感知误差"和"标定误差"分开。
覆盖整个可达工作区（AREA 网格 + 随机抖动），HOME 姿态（无自遮挡）。
"""
import itertools
import random

import cv2
import mujoco
import numpy as np

import calib_front as CAL
import percept_top as PT
from demo_multi import BIN, COLORS, CUBE_HALF, sample_layout
from demo_smooth import Robot

IMG = 512
CUBE_TOP = 2 * CUBE_HALF
BIN_HALF_X, BIN_HALF_Y, BIN_H = 0.0375, 0.0375, 0.012


class Proj:
    def __init__(self, m, d, cam):
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        mujoco.mj_forward(m, d)
        self.P = d.cam_xpos[cid].copy()
        self.R = d.cam_xmat[cid].reshape(3, 3).copy()
        self.f = 0.5 * IMG / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)

    def __call__(self, p):
        v = self.R.T @ (np.asarray(p, float) - self.P)
        z = -v[2]
        return IMG / 2 + self.f * v[0] / z, IMG / 2 - self.f * v[1] / z

    def poly(self, pts):
        return np.array([self(p) for p in pts], np.int32)


def bin_polys(pr):
    """三个盒子的投影凸包（盒壁静止且位置固定 → 可一次性标定后扣掉）。"""
    out = []
    for c in COLORS:
        bx, by = BIN[c]
        pts = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for z in (0.0, BIN_H):
                    pts.append((bx + sx * BIN_HALF_X, by + sy * BIN_HALF_Y, z))
        out.append(cv2.convexHull(np.array([pr(p) for p in pts], np.float32)))
    return out


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    ren = mujoco.Renderer(m, IMG, IMG)
    pr = Proj(m, d, "front")

    import demo_multi as DM
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]
    excl = PT.exclude_mask((IMG, IMG), bin_polys(pr))

    # 场景 1：三块同场（真实评测分布）
    # 场景 2：单块放在每个可达格点（覆盖全工作区，看边缘是否退化）
    cases = []
    for i in range(30):
        rng = random.Random(7000 + i)
        cases.append(("tri%d" % i, dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))))
    for color, (x, y) in itertools.product(COLORS, DM.AREA):
        park = {c: (0.55, 0.10 + 0.06 * j) for j, c in enumerate(COLORS)}
        lay = dict(park)
        lay[color] = (x, y)
        cases.append(("grid", lay))

    errs = {c: [] for c in COLORS}
    miss = 0
    n = 0
    bad = []
    for name, assign in cases:
        mujoco.mj_resetData(m, d)
        for c in COLORS:
            d.qpos[qj[c]:qj[c] + 3] = [assign[c][0], assign[c][1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = 0.90
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera=r.cam)
        img = ren.render().copy()

        # 只评"在台面上"的色块（park 位不在画面工作区，跳过）
        for c in COLORS:
            x, y = assign[c]
            if not (0.19 <= x <= 0.34 and -0.195 <= y <= -0.085):
                continue        # 停靠位（park）不在工作区，跳过
            n += 1
            h = CUBE_HALF
            gt = pr((x, y, CUBE_TOP))    # 真值：顶面中心的投影
            cands = PT.top_candidates(img, c, excl)
            best = PT.pick(cands)
            if best is None:
                miss += 1
                bad.append((name, c, (x, y), None, 999.0, len(cands)))
                continue
            e = float(np.hypot(best[0] - gt[0], best[1] - gt[1]))
            errs[c].append(e)
            if e > 4.0:
                bad.append((name, c, (x, y), (round(best[0], 1), round(best[1], 1)),
                            round(e, 2), len(cands)))

    print("\n共评 %d 个色块观测，漏检 %d (%.1f%%)" % (n, miss, 100.0 * miss / max(n, 1)))
    for c in COLORS:
        a = np.array(errs[c])
        if a.size:
            print("  %-5s n=%3d 像素误差 中位 %.2f  p90 %.2f  max %.2f" %
                  (c, a.size, np.median(a), np.percentile(a, 90), a.max()))
    allе = np.concatenate([np.array(v) for v in errs.values()])
    print("  合计  中位 %.2f  p90 %.2f  max %.2f px" %
          (np.median(allе), np.percentile(allе, 90), allе.max()))

    # 像素 → 世界：在该工作区 1px ≈ 0.29mm（0.13m 跨 448px 左右）
    print("\n偏差 >4px 的样本 %d 个：" % len(bad))
    for b in bad[:20]:
        print("   ", b)


if __name__ == "__main__":
    main()
