# -*- coding: utf-8 -*-
"""相机位姿偏差与图像质量扰动的鲁棒性测试。

真机一定会遇到的三件事：
  1. 相机安装误差 / 手眼标定误差 / 被人碰歪 → **标定时求的单应 H 与实际位姿失配**。
     这是最致命的一类，因为整条链都建立在 H 上。本脚本量化"偏 5mm / 2° 会错多少"。
  2. 图像噪声（暗光高增益）、运动模糊、自动曝光漂移。
  3. 光照变化（已在 diag_light.py 测过，这里不重复）。

判据：抓取容差约 15mm（小开口 61mm、方块 30mm，单边 15.7mm 余量）。
"""
import random

import cv2
import mujoco
import numpy as np

import percept_top as PT
from demo_multi import COLORS, CUBE_HALF, sample_layout
from demo_smooth import Robot

IMG = 512
CUBE_TOP = 2 * CUBE_HALF


def qmul(a, b):
    """四元数乘法（MuJoCo 用 wxyz）。"""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def noise(img, sigma, rng):
    n = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def blur(img):
    return cv2.GaussianBlur(img, (3, 3), 0)


def exposure(img, gain):
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def main():
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    ren = mujoco.Renderer(m, IMG, IMG)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    base_pos = m.cam_pos[cid].copy()
    base_quat = m.cam_quat[cid].copy()

    # 盒区：自动提取（与标定时一致）
    from calib_top import empty_scene_excl
    excl = empty_scene_excl(m, d, ren, r.cam, qj)

    import demo_multi as DM
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]
    lays = []
    for i in range(15):
        rng = random.Random(7600 + i)
        lays.append(dict(zip(rng.sample(COLORS, 3), sample_layout(rng))))

    # 标定好的 H（基准位姿下求得）
    WM = {c: PT.WorldMap(c) for c in COLORS}

    def measure():
        errs, miss = [], 0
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
            img = ren.render().copy()
            for c in COLORS:
                b = PT.pick(PT.top_candidates(img, c, excl))
                if b is None:
                    miss += 1
                    continue
                xy = WM[c](b[0], b[1])
                errs.append(np.hypot(xy[0] - lay[c][0], xy[1] - lay[c][1]) * 1000)
        return np.array(errs), miss

    print("=== A. 相机位姿偏差（标定后相机被挪动 → 单应失配）===")
    print("  %-16s %-6s %s" % ("扰动", "漏检", "世界误差 中位/p90/max (mm)"))
    cases = [("基准", (0, 0, 0), 0.0)]
    for ax, nm in ((0, "x"), (1, "y"), (2, "z")):
        for sgn in (1, -1):
            dp = [0, 0, 0]
            dp[ax] = 0.005 * sgn
            cases.append(("平移%s%+dmm" % (nm, 5 * sgn), tuple(dp), 0.0))
    for sgn in (1, -1):
        cases.append(("绕z转%+d°" % (2 * sgn), (0, 0, 0), 2.0 * sgn))
    for sgn in (1, -1):
        cases.append(("平移y%+d+转%+d°" % (3 * sgn, 1 * sgn), (0, 0.003 * sgn, 0), 1.0 * sgn))

    for nm, dp, dyaw in cases:
        m.cam_pos[cid] = base_pos + np.array(dp, float)
        th = np.deg2rad(dyaw)
        qz = np.array([np.cos(th / 2), 0, 0, np.sin(th / 2)])
        m.cam_quat[cid] = qmul(qz, base_quat)
        e, miss = measure()
        print("  %-16s %2d/%2d  %5.1f / %5.1f / %6.1f"
              % (nm, miss, len(lays) * 3, np.median(e), np.percentile(e, 90), e.max()))

    # 复位相机，测图像质量
    m.cam_pos[cid] = base_pos
    m.cam_quat[cid] = base_quat
    print("\n=== B. 图像质量扰动（相机不动）===")
    print("  %-16s %-6s %s" % ("扰动", "漏检", "世界误差 中位/p90/max (mm)"))

    def measure_img(fn):
        errs, miss = [], 0
        rng = np.random.default_rng(0)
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
            img = fn(ren.render().copy(), rng)
            for c in COLORS:
                b = PT.pick(PT.top_candidates(img, c, excl))
                if b is None:
                    miss += 1
                    continue
                xy = WM[c](b[0], b[1])
                errs.append(np.hypot(xy[0] - lay[c][0], xy[1] - lay[c][1]) * 1000)
        return np.array(errs), miss

    for nm, fn in (("无扰动", lambda i, g: i),
                   ("噪声σ=5", lambda i, g: noise(i, 5, g)),
                   ("噪声σ=12", lambda i, g: noise(i, 12, g)),
                   ("噪声σ=25", lambda i, g: noise(i, 25, g)),
                   ("高斯模糊3×3", lambda i, g: blur(i)),
                   ("曝光×0.7", lambda i, g: exposure(i, 0.70)),
                   ("曝光×1.4", lambda i, g: exposure(i, 1.40))):
        e, miss = measure_img(fn)
        if len(e) == 0:
            print("  %-16s %2d/%2d  全部漏检" % (nm, miss, len(lays) * 3))
            continue
        print("  %-16s %2d/%2d  %5.1f / %5.1f / %6.1f"
              % (nm, miss, len(lays) * 3, np.median(e), np.percentile(e, 90), e.max()))

    ren.close()


if __name__ == "__main__":
    main()
