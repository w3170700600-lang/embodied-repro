# -*- coding: utf-8 -*-
"""接管时刻的自遮挡评估：夹爪分别停在 HOME / above(+85mm) / grasp(接触位) 时，
顶面分割还能不能准确定位。

为什么必须测：接管发生在夹爪已经降到方块上方 16cm 以内的时候。如果爪指挡住顶面，
四边形拟合会退化（拟合出更小的矩形），定位就偏。这决定接管流程要不要"先退开再抓"。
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
OPEN = 0.90


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    ren = mujoco.Renderer(m, IMG, IMG)
    pr = Proj(m, d, "front")
    excl = PT.exclude_mask((IMG, IMG), bin_polys(pr))

    import demo_multi as DM
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]

    poses = [("HOME", None), ("above", 0.085), ("grasp", -0.004)]
    stats = {nm: [] for nm, _ in poses}
    miss = {nm: 0 for nm, _ in poses}
    shots = []

    for i in range(24):
        rng = random.Random(7300 + i)
        assign = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))
        tgt = COLORS[i % 3]
        mujoco.mj_resetData(m, d)
        for c in COLORS:
            d.qpos[qj[c]:qj[c] + 3] = [assign[c][0], assign[c][1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        gt = pr((assign[tgt][0], assign[tgt][1], CUBE_TOP))

        for nm, dz in poses:
            if dz is None:
                r.set_arm(np.zeros(5))
                d.qpos[r.qa["gripper"]] = OPEN
            else:
                r.set_arm(np.zeros(5))
                mujoco.mj_forward(m, d)
                tg = np.array([assign[tgt][0], assign[tgt][1], CUBE_HALF + dz])
                r.ik_site(tg, theta=OPEN)
            mujoco.mj_forward(m, d)
            ren.update_scene(d, camera=r.cam)
            img = ren.render().copy()
            best = PT.pick(PT.top_candidates(img, tgt, excl))
            if best is None:
                miss[nm] += 1
                continue
            stats[nm].append(float(np.hypot(best[0] - gt[0], best[1] - gt[1])))
            if i < 3:
                vis = img.copy()
                cv2.drawMarker(vis, (int(gt[0]), int(gt[1])), (0, 255, 0),
                               cv2.MARKER_CROSS, 12, 1)
                cv2.drawMarker(vis, (int(best[0]), int(best[1])), (255, 0, 255),
                               cv2.MARKER_TILTED_CROSS, 12, 1)
                shots.append(cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    print("\n=== 自遮挡对顶面定位的影响（24 集 × 3 姿态，像素误差，1px≈1.15mm）===")
    for nm, _ in poses:
        a = np.array(stats[nm])
        if a.size:
            print("  %-6s n=%2d 漏检%d | 中位 %.2f  p90 %.2f  max %.2f px  (≈%.1f / %.1f / %.1f mm)"
                  % (nm, a.size, miss[nm], np.median(a), np.percentile(a, 90), a.max(),
                     np.median(a) * 1.15, np.percentile(a, 90) * 1.15, a.max() * 1.15))

    if shots:
        cv2.imwrite("out/_selfoccl.png", np.vstack([np.hstack(shots[k:k + 3]) for k in range(0, len(shots) - 2, 3)]))
        print("\n已存 out/_selfoccl.png")


if __name__ == "__main__":
    main()
