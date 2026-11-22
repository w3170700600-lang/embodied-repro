# -*- coding: utf-8 -*-
"""多帧投票在"每帧都有独立噪声"时是否真的能压尾部。

仿真渲染是确定性的：同一姿态连测 n 帧结果完全相同，投票毫无作用。
真机上每帧都不同（读出噪声、曝光抖动、轻微位移），单帧可能刚好撞上一次坏结果。
所以这里人工给每帧注入独立噪声，对比 1 帧 vs 3 帧中位的误差分布。

同时验证"分歧过大就拒采"的判据：拒采率应该在噪声越大时越高，而不是恒为 0。
"""
import random

import cv2
import mujoco
import numpy as np

import percept_top as PT
from demo_multi import COLORS, CUBE_HALF, sample_layout
from demo_smooth import Robot
from calib_top import empty_scene_excl

IMG = 512


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    ren = mujoco.Renderer(m, IMG, IMG)
    excl, _ = empty_scene_excl(m, d, ren, r.cam, qj)
    WM = {c: PT.WorldMap(c) for c in COLORS}

    import demo_multi as DM
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]
    lays = []
    for i in range(20):
        rng = random.Random(7700 + i)
        lays.append(dict(zip(rng.sample(COLORS, 3), sample_layout(rng))))

    print("%-9s %-24s %-24s %s" % ("噪声", "单帧 中位/p90/max (mm)", "三帧中位 中位/p90/max", "拒采率"))
    for sigma in (0, 8, 15, 25):
        e1, e3 = [], []
        rej = 0
        ntot = 0
        for lay in lays:
            mujoco.mj_resetData(m, d)
            for c in COLORS:
                d.qpos[qj[c]:qj[c] + 3] = [lay[c][0], lay[c][1], CUBE_HALF]
                d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
            r.set_arm(np.zeros(5))
            d.qpos[r.qa["gripper"]] = 0.90
            d.qvel[:] = 0
            mujoco.mj_forward(m, d)
            ren.update_scene(d, camera=r.cam)
            base = ren.render().copy()
            rng = np.random.default_rng(int(1000 * sigma) + len(e1))
            for c in COLORS:
                ntot += 1
                ests = []
                for k in range(3):
                    img = base if sigma == 0 else np.clip(
                        base.astype(np.float32) + rng.normal(0, sigma, base.shape), 0, 255).astype(np.uint8)
                    b = PT.pick(PT.top_candidates(img, c, excl))
                    if b is None:
                        ests.append(None)
                        continue
                    ests.append(np.array(WM[c](b[0], b[1])))
                gt = np.array(lay[c])
                if ests[0] is not None:
                    e1.append(np.hypot(*(ests[0] - gt)) * 1000)
                ok = [x for x in ests if x is not None]
                if len(ok) < 2:
                    rej += 1
                    continue
                a = np.array(ok)
                if np.hypot(*(a - np.median(a, 0)).T).max() * 1000 > 8.0:
                    rej += 1
                    continue
                e3.append(np.hypot(*(np.median(a, 0) - gt)) * 1000)

        e1, e3 = np.array(e1), np.array(e3)
        print("  σ=%-6d %5.1f/%5.1f/%6.1f      %5.1f/%5.1f/%6.1f       %4.1f%%"
              % (sigma, np.median(e1), np.percentile(e1, 90), e1.max(),
                 np.median(e3), np.percentile(e3, 90), e3.max(), 100.0 * rej / ntot))

    ren.close()
    print("\n拒采 = 帧间分歧 >8mm 或有效帧 <2（宁可多等一帧，也不拿可疑值去抓）")


if __name__ == "__main__":
    main()
