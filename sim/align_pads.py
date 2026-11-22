# -*- coding: utf-8 -*-
"""把两块指板沿世界 z 抬到方块中部（15mm），保持已对齐的高度关系。"""
import os
import re
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from grasp_slide import SlideSim, TRAJ

SRC = "so101/scene_task_grip5.xml"
DST = "so101/scene_task_grip6.xml"
TARGET_Z = 0.015          # 板中心目标高度（方块 0~30mm 的中部）


def measure(scene):
    sim = SlideSim(scene)
    traj = np.load(TRAJ).astype(float)
    sim.reset(traj[232][:5], 0.060, [0.251, -0.201, 0.017])
    sim.data.qpos[sim.qid[5]] = 0.060
    mujoco.mj_forward(sim.model, sim.data)
    m, d = sim.model, sim.data
    out = {}
    for name in ("plate_gripper", "plate_moving_jaw_so101_v1"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        out[name] = (d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy())
    gj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    jj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    out["R_g"] = d.xmat[gj].reshape(3, 3).copy()
    out["R_j"] = d.xmat[jj].reshape(3, 3).copy()
    return out


def main():
    o = measure(SRC)
    print("当前：固定板 %.1fmm  移动板 %.1fmm" %
          (o["plate_gripper"][0][2] * 1000, o["plate_moving_jaw_so101_v1"][0][2] * 1000))

    s = open(os.path.join("so101", os.path.basename(SRC)), encoding="utf-8").read()

    def shift_geom(xml, gname, dp):
        pat = r'(<geom name="%s"[^>]*?pos=")([^"]+)(")' % gname
        m0 = re.search(pat, xml)
        if not m0:
            raise RuntimeError("找不到 geom %s 的 pos" % gname)
        old = np.array([float(v) for v in m0.group(2).split()])
        new = old + dp
        txt = "%.7f %.7f %.7f" % tuple(new)
        print("  %-30s 旧pos=%s -> 新pos=%s" % (gname, np.round(old, 5), np.round(new, 5)))
        return xml[:m0.start(2)] + txt + xml[m0.end(2):]

    dz = TARGET_Z - o["plate_gripper"][0][2]
    dp = o["R_g"].T @ np.array([0.0, 0.0, dz])
    s = shift_geom(s, "plate_gripper", dp)

    dz2 = TARGET_Z - o["plate_moving_jaw_so101_v1"][0][2]
    dp2 = o["R_j"].T @ np.array([0.0, 0.0, dz2])
    s = shift_geom(s, "plate_moving_jaw_so101_v1", dp2)

    open(os.path.join("so101", os.path.basename(DST)), "w", encoding="utf-8", newline="\n").write(s)
    print("生成 %s" % DST)

    o2 = measure(DST)
    print("对齐后：固定板 %.1fmm  移动板 %.1fmm  差 %.2fmm" %
          (o2["plate_gripper"][0][2] * 1000,
           o2["plate_moving_jaw_so101_v1"][0][2] * 1000,
           (o2["plate_gripper"][0][2] - o2["plate_moving_jaw_so101_v1"][0][2]) * 1000))


if __name__ == "__main__":
    main()
