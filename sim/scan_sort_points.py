# -*- coding: utf-8 -*-
"""扫网格：找 20mm 方块在 grip7 上能抓的点，再挑 3 个间距足够的。"""
import itertools
import numpy as np
import mujoco

import retarget as R
R.SCENE = "so101/scene_task_grip7.xml"     # 两板对齐 + 20mm 方块
from retarget import retarget

GRID_X = [0.205, 0.225, 0.245, 0.265, 0.285]
GRID_Y = [-0.185, -0.165, -0.145, -0.125]
MIN_GAP = 0.024


def try_point(x, y):
    try:
        tr, sim = retarget((x, y), close=0.012)
        m, d = sim.model, sim.data
        ca = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
        for _ in range(40):
            sim.cmd(tr[-1], 0.012); sim.step()
        return d.qpos[ca + 2] > 0.045
    except Exception:
        return False


def main():
    good = []
    print("扫网格（20mm 方块）：")
    for y in GRID_Y:
        row = ""
        for x in GRID_X:
            ok = try_point(x, y)
            row += "  ✓  " if ok else "  .  "
            if ok:
                good.append((x, y))
        print("  y=%.3f  %s" % (y, row))

    print("\n可用点 %d 个:" % len(good))
    for x, y in good:
        print("  (%.3f, %.3f)" % (x, y))

    # 找 3 个两两间距 >= MIN_GAP 的组合
    combos = []
    for c in itertools.combinations(good, 3):
        ds = [np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in itertools.combinations(c, 2)]
        if min(ds) >= MIN_GAP:
            combos.append((min(ds), c))
    print("\n三元组（两两间距 ≥ %.0fmm）: %d 个" % (MIN_GAP * 1000, len(combos)))
    for mg, c in sorted(combos, reverse=True)[:5]:
        print("  最小间距 %.1fmm  %s" % (mg * 1000, [tuple(round(v, 3) for v in p) for p in c]))


if __name__ == "__main__":
    main()
