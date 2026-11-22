# -*- coding: utf-8 -*-
"""盒区多边形改从空场景图自动提取，不再依赖"知道盒子世界坐标和尺寸"。

现在的做法：`bin_polys(proj)` 用 BIN 的 (x,y) + 半宽 37.5mm/高 12mm 投影出凸包。
这在真机上是假设——盒子换了、挪了、尺寸不同就废。

替代：开机时盒子是空的，拍一张"空盒图"，对该色取所有掩码像素的**凸包**。
盒壁围成 U 形，凸包正好是盒区的外接四边形（含内部空腔），语义与原来一致。
本脚本验证自动提取的凸包与真值投影凸包的 IoU，以及换成自动盒区后定位是否还准。
"""
import cv2
import mujoco
import numpy as np

import percept_top as PT
from demo_multi import BIN, COLORS, CUBE_HALF
from demo_smooth import Robot
from diag_top2 import Proj

IMG = 512
BIN_HALF_X, BIN_HALF_Y, BIN_H = 0.0375, 0.0375, 0.012


def truth_polys(pr):
    """真值：用已知盒尺寸投影出的凸包（当前 eval_hybrid 用的）。"""
    out = []
    for c in COLORS:
        bx, by = BIN[c]
        pts = [(bx + sx * BIN_HALF_X, by + sy * BIN_HALF_Y, z)
               for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, BIN_H)]
        out.append(cv2.convexHull(np.array([pr(p) for p in pts], np.float32)))
    return out


def auto_polys(img, pad=3):
    """从空场景图自动提取：该色所有像素的凸包，向外膨胀 pad 像素兜住抗锯齿边缘。

    只保留面积足够大的连通域，避免把桌面反光/噪点包进去。
    """
    out = []
    for c in COLORS:
        mk = PT.color_mask(img, c).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mk, 8)
        keep = np.zeros_like(mk)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] >= 30:
                keep[lab == k] = 1
        pts = cv2.findNonZero(keep)
        if pts is None:
            out.append(None)
            continue
        hull = cv2.convexHull(pts).astype(np.int32)
        if pad:
            M = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
            # 用膨胀代替精确外扩：直接把 hull 画出来再 dilate
            m2 = np.zeros(mk.shape, np.uint8)
            cv2.fillPoly(m2, [hull], 1)
            m2 = cv2.dilate(m2, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
            hull = cv2.convexHull(cv2.findNonZero(m2)).astype(np.int32)
        out.append(hull)
    return out


def iou(a, b):
    ma = np.zeros((IMG, IMG), np.uint8)
    mb = np.zeros((IMG, IMG), np.uint8)
    cv2.fillPoly(ma, [a.astype(np.int32)], 1)
    cv2.fillPoly(mb, [b.astype(np.int32)], 1)
    return (ma & mb).sum() / max((ma | mb).sum(), 1)


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    ren = mujoco.Renderer(m, IMG, IMG)
    pr = Proj(m, d, "front")

    # 空场景：真机上"开机时盒子是空的、方块还没摆上去"。
    # 仿真里必须真的把方块移出视野——只挪远不行，它们还会出现在画面角落，
    # 凸包会把"远处方块 + 盒壁"包成横跨整张图的大四边形（实测 IoU 只有 0.21）。
    mujoco.mj_resetData(m, d)
    gid = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_%s_geom" % c) for c in COLORS}
    rgba_save = m.geom_rgba.copy()
    for c in COLORS:
        d.qpos[qj[c]:qj[c] + 3] = [0.60, 0.35, -0.5]     # 桌下，被桌面挡住
        d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        m.geom_rgba[gid[c]][3] = 0                        # 双保险：透明
    r.set_arm(np.zeros(5))
    d.qpos[r.qa["gripper"]] = 0.90
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    ren.update_scene(d, camera=r.cam)
    empty = ren.render().copy()
    cv2.imwrite("out/_empty_scene.png", cv2.cvtColor(empty, cv2.COLOR_RGB2BGR))
    m.geom_rgba[:] = rgba_save

    tr = truth_polys(pr)
    au = auto_polys(empty)
    print("=== 自动提取的盒区 vs 真值投影凸包（IoU）===")
    for c, t, a in zip(COLORS, tr, au):
        if a is None:
            print("  %-5s 未检出" % c)
            continue
        print("  %-5s IoU %.3f   真值面积 %5d  自动 %5d"
              % (c, iou(t, a), cv2.contourArea(t), cv2.contourArea(a)))

    # 可视化
    vis = empty.copy()
    for c, t, a in zip(COLORS, tr, au):
        cv2.polylines(vis, [t.astype(np.int32)], True, (0, 255, 0), 1)
        if a is not None:
            cv2.polylines(vis, [a.astype(np.int32)], True, (255, 0, 255), 1)
    cv2.imwrite("out/_bin_auto.png", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    # 用自动盒区重跑定位精度，确认没有因为盒区不准而把方块扣掉
    import random
    from demo_multi import sample_layout
    import demo_multi as DM
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]
    excl_auto = PT.exclude_mask((IMG, IMG), [a for a in au if a is not None])
    excl_true = PT.exclude_mask((IMG, IMG), tr)

    errs = {"true": [], "auto": []}
    misses = {"true": 0, "auto": 0}
    for i in range(15):
        rng = random.Random(7500 + i)
        lay = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))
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
            gt = pr((lay[c][0], lay[c][1], 2 * CUBE_HALF))
            for key, ex in (("true", excl_true), ("auto", excl_auto)):
                b = PT.pick(PT.top_candidates(img, c, ex))
                if b is None:
                    misses[key] += 1
                else:
                    errs[key].append(np.hypot(b[0] - gt[0], b[1] - gt[1]))

    print("\n=== 换成自动盒区后的定位误差（15 布局 × 3 色）===")
    for key, nm in (("true", "真值盒区"), ("auto", "自动盒区")):
        a = np.array(errs[key])
        print("  %-8s 漏检%d  中位 %.2f  p90 %.2f  max %.2f px"
              % (nm, misses[key], np.median(a), np.percentile(a, 90), a.max()))
    ren.close()


if __name__ == "__main__":
    main()
