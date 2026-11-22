# -*- coding: utf-8 -*-
"""诊断：方块顶面 / 侧面 / 同色盒壁 在像素域的可分性。

问题背景（混合方案剩余失败）：
  颜色掩码取"最大连通域 + bbox 中心"时，方块与同色盒壁连成一片（实测 bbox 93×99、
  面积 2496），bbox 中心被拉向盒壁 → 偏 15mm 以上 → 抓空。

思路：方块顶面是水平亮面（法向 +z，正对顶光），侧面和盒壁暗得多。
      先用颜色掩码取"属于这个颜色"的像素，再在掩码内部按亮度分层取顶面。

本脚本只做测量，不改任何东西：投影顶面/侧面真实四边形，统计各区域亮度，
并输出分层可视化，用于决定阈值是否稳定、要不要改用固定比例。
"""
import random

import cv2
import mujoco
import numpy as np

import calib_front as CAL
from demo_multi import BIN, COLORS, CUBE_HALF, sample_layout
from demo_smooth import Robot

IMG = 512
CUBE_TOP = 2 * CUBE_HALF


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
        if z <= 1e-3:
            return None
        return IMG / 2 + self.f * v[0] / z, IMG / 2 - self.f * v[1] / z

    def quad(self, pts):
        return np.array([self(p) for p in pts], np.int32)


def lum(img):
    """感知亮度：取 RGB 最大分量（对纯色物体等价于饱和通道强度）。"""
    return img.astype(np.int16).max(axis=2)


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

    h = CUBE_HALF
    tiles = []
    for i in range(3):
        rng = random.Random(7000 + i)
        assign = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))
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
        L = lum(img)
        vis = img.copy()

        print("\n=== 场景 %d 布局 %s ===" % (i, {k: [round(v, 3) for v in val] for k, val in assign.items()}))
        for c in COLORS:
            x, y = assign[c]
            # 顶面（z = 0.030）
            top = [(x - h, y - h, CUBE_TOP), (x + h, y - h, CUBE_TOP),
                   (x + h, y + h, CUBE_TOP), (x - h, y + h, CUBE_TOP)]
            # 朝相机的侧面（-y 面，相机在 y=-0.575）
            front = [(x - h, y - h, 0.0), (x + h, y - h, 0.0),
                     (x + h, y - h, CUBE_TOP), (x - h, y - h, CUBE_TOP)]
            qt, qf = pr.quad(top), pr.quad(front)

            mt = np.zeros((IMG, IMG), np.uint8)
            cv2.fillPoly(mt, [qt], 1)
            mf = np.zeros((IMG, IMG), np.uint8)
            cv2.fillPoly(mf, [qf], 1)
            mf &= (1 - mt)   # 侧面去掉与顶面重叠的部分
            mk = CAL.mask_of(img, c)
            box = np.zeros((IMG, IMG), np.uint8)
            binpos = BIN[c]
            box_poly = [(binpos[0] - 0.03, binpos[1] - 0.03, 0.0), (binpos[0] + 0.03, binpos[1] - 0.03, 0.0),
                        (binpos[0] + 0.03, binpos[1] - 0.03, 0.03), (binpos[0] - 0.03, binpos[1] - 0.03, 0.03)]
            cv2.fillPoly(box, [pr.quad(box_poly)], 1)

            lt = L[mt.astype(bool) & mk]
            lf = L[mf.astype(bool) & mk]
            lb = L[box.astype(bool) & mk]
            print("  %-5s 顶面 n=%3d 亮度 中位%.0f p10 %.0f | 侧面 n=%3d 中位%.0f | 盒壁 n=%4d 中位%.0f"
                  % (c, lt.size, np.median(lt) if lt.size else -1, np.percentile(lt, 10) if lt.size else -1,
                     lf.size, np.median(lf) if lf.size else -1,
                     lb.size, np.median(lb) if lb.size else -1))

            # 可视化：顶面轮廓绿、侧面轮廓黄
            cv2.polylines(vis, [qt], True, (0, 255, 0), 1)
            cv2.polylines(vis, [qf], True, (255, 255, 0), 1)

            # 颜色掩码内亮度分布（判断是否双峰）
            lv = L[mk]
            if lv.size:
                hist = np.histogram(lv, bins=16, range=(0, 256))[0]
                print("        掩码亮度直方(16bin): %s" % " ".join("%d" % v for v in hist))

        tiles.append(vis)
        cv2.imwrite("out/_top_diag_%d.png" % i, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    cv2.imwrite("out/_top_diag_grid.png", cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
    ren.close()
    print("\n已存 out/_top_diag_0..2.png 与 _top_diag_grid.png")


if __name__ == "__main__":
    main()
