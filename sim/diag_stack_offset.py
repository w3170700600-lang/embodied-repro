# -*- coding: utf-8 -*-
"""放置点偏移 → 失败率。这是世界模型唯一可能介入的地方。

背景：两层堆叠用固定脚本是 94%，几乎没有失败样本，WM 无从发挥。
但真实系统里"把方块放到哪"永远有毫米级不确定性（感知误差、决策离散化）。
所以这里故意把落点偏移开，看**多大的偏移会倒**——如果 6mm 就倒一半，
那"选落点"就成了真问题，而选落点正是需要预测接触后果的地方。
"""
import itertools

import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import Robot

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def main():
    r = Robot(SD.SCENE)
    m, d = r.m, r.d
    m.opt.timestep = SD.DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in ("red", "green")}

    dst = np.array([0.262, -0.140])
    src = np.array([0.205, -0.120])       # 离底座 60mm，抓取稳定
    offs = [o for o in itertools.product((-0.010, -0.005, 0.0, 0.005, 0.010), repeat=2)]

    print("落点偏移扫描（底座中心 %.3f,%.3f，方块半宽 15mm）" % (dst[0], dst[1]))
    print("  %-14s %-8s %-9s %-8s %s" % ("偏移(dx,dy)", "最终z", "倾斜", "水平距", "结果"))
    oks = []
    for dx, dy in offs:
        mujoco.mj_resetData(m, d)
        for c, p in (("red", src), ("green", dst)):
            d.qpos[qj[c]:qj[c] + 3] = [p[0], p[1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = SD.OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        res = SD.run_stack(r, cj, qj, src, dst + np.array([dx, dy]))
        oks.append(res["ok"])
        print("  (%+5.1f,%+5.1f)mm %6.1fmm  %6.1f°  %6.1fmm   %s"
              % (dx * 1000, dy * 1000, res["z"] * 1000, res["tilt_a"], res["xy_err"],
                 "✓" if res["ok"] else "✗"))
    print("\n偏移网格成功率 %d/%d = %.0f%%" % (sum(oks), len(oks), 100 * sum(oks) / len(oks)))
    print("（无偏移时脚本基线 94%。若这里明显更低，说明「选落点」是真问题）")


if __name__ == "__main__":
    main()
