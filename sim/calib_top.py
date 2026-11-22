# -*- coding: utf-8 -*-
"""顶面中心 → 世界坐标的标定（单应 + 残差表）。**不读任何相机内参。**

真机可复制的最小流程（对应本脚本每一步）：
  1. 开机，盒子是空的 → 拍一张空盒图 → 自动提取盒区（percept_top.bin_polys_from_image）
  2. 用尺子在台面上按网格摆方块（--grid 3 是 3×3=9 点），每摆一个位置记下它的 (x, y)
  3. 每摆一次拍一张 → 顶面分割 → 得到像素坐标
  4. DLT 求单应（Hartley 归一化）+ 残差表 → 存盘
  全程只需要"知道方块摆在世界哪个位置"，不需要知道相机在哪、朝哪、焦距多少。

为什么要换掉旧做法：旧脚本用 `Projector` 读 MuJoCo 的 cam_xpos/cam_xmat 来算盒区，
那是仿真专属信息，真机拿不到。现在盒区从空盒图自动提取，整条标定链与内参无关。

顶面中心在同一 z=0.030 平面上 → 点到图像严格是单应变换，8 参数就够。

跑法：D:/mujoco-env/Scripts/python.exe calib_top.py [--grid 3|9]
产出：out/calib_top_{red,green,blue}.npz  (H, pix, resid)
"""
import argparse

import mujoco
import numpy as np

import percept_top as PT
from demo_multi import COLORS, CUBE_HALF
from demo_smooth import Robot

IMG = 512
PARK = {c: (0.55, 0.10 + 0.06 * i) for i, c in enumerate(COLORS)}
# 网格比工作区大一圈（边缘点若落在外推区，误差会从 1mm 涨到十几 mm）
XS = np.round(np.arange(0.196, 0.3245, 0.015), 4)
YS = np.round(np.arange(-0.176, -0.0835, 0.0133), 4)


def _norm_T(pts):
    """Hartley 归一化：平移到质心、缩放到平均距离 sqrt(2)。

    不做这一步 DLT 会病态：像素量级 ~300、世界量级 ~0.2，条件数差 3 个数量级，
    SVD 解出的 H 尺度失衡（实测同一网格 red/green 的 H[0][2] 差 7 倍，留出 max 9.7mm）。
    """
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    s = np.sqrt(2) / max(np.mean(np.linalg.norm(pts - c, axis=1)), 1e-12)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def fit_h(pix, wld):
    Tp, Tw = _norm_T(pix), _norm_T(wld)
    p = (Tp @ np.hstack([pix, np.ones((len(pix), 1))]).T).T
    w = (Tw @ np.hstack([wld, np.ones((len(wld), 1))]).T).T
    A = []
    for (px, py, _), (X, Y, _) in zip(p, w):
        A.append([px, py, 1, 0, 0, 0, -X * px, -X * py, -X])
        A.append([0, 0, 0, px, py, 1, -Y * px, -Y * py, -Y])
    _, _, Vt = np.linalg.svd(np.array(A, float))
    H = np.linalg.inv(Tw) @ Vt[-1].reshape(3, 3) @ Tp
    return H / H[2, 2]


def apply_h(H, p):
    q = H @ np.array([p[0], p[1], 1.0])
    return q[0] / q[2], q[1] / q[2]


def empty_scene_excl(m, d, ren, cam, qj, pad=3):
    """拍一张空盒图并从中自动提取盒区（真机开机标定的等价操作）。"""
    qsave, vsave = d.qpos.copy(), d.qvel.copy()
    rgba = m.geom_rgba.copy()
    for c in COLORS:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_%s_geom" % c)
        d.qpos[qj[c]:qj[c] + 3] = [0.60, 0.35, -0.5]
        d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        m.geom_rgba[gid][3] = 0
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    ren.update_scene(d, camera=cam)
    img = ren.render().copy()
    m.geom_rgba[:] = rgba
    d.qpos[:] = qsave
    d.qvel[:] = vsave
    mujoco.mj_forward(m, d)
    polys = [p for p in PT.bin_polys_from_image(img, COLORS, pad=pad) if p is not None]
    return PT.exclude_mask((IMG, IMG), polys), polys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=5, choices=(3, 5, 9),
                    help="3/5/9 = 每色 3×3 / 5×5 / 9×7 个摆放点")
    a = ap.parse_args()

    r = Robot()
    m, d = r.m, r.d
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    ren = mujoco.Renderer(m, IMG, IMG)
    excl, bin_polys = empty_scene_excl(m, d, ren, r.cam, qj)
    # 盒壁指纹：下次开机拍空盒图时比对，偏差大说明相机被挪动过
    sig = np.array([x if x is not None else (np.nan, np.nan, np.nan)
                    for x in PT.bin_signature(bin_polys)], float)
    np.savez("out/bin_ref.npz", sig=sig)
    print("盒壁指纹（像素质心 / 面积）：")
    for c, x in zip(COLORS, sig):
        print("  %-5s (%6.1f, %6.1f)  面积 %5.0f" % (c, x[0], x[1], x[2]))

    if a.grid == 3:
        xs = np.linspace(0.200, 0.320, 3).round(4)
        ys = np.linspace(-0.172, -0.088, 3).round(4)
    elif a.grid == 5:
        xs = np.linspace(0.196, 0.324, 5).round(4)
        ys = np.linspace(-0.176, -0.084, 5).round(4)
    else:
        xs, ys = XS, YS
    print("网格 %d × %d = %d 点/色（全程只用相机图像 + 方块摆放坐标）"
          % (len(xs), len(ys), len(xs) * len(ys)))

    for color in COLORS:
        P, W = [], []
        for y in ys:
            for x in xs:
                mujoco.mj_resetData(m, d)
                r.set_arm(np.zeros(5))
                d.qpos[r.qa["gripper"]] = 0.90
                for c in COLORS:
                    p = (x, y) if c == color else PARK[c]
                    d.qpos[qj[c]:qj[c] + 3] = [p[0], p[1], CUBE_HALF]
                    d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
                d.qvel[:] = 0
                mujoco.mj_forward(m, d)
                ren.update_scene(d, camera=r.cam)
                best = PT.pick(PT.top_candidates(ren.render().copy(), color, excl))
                if best is None:
                    continue
                P.append((best[0], best[1]))
                W.append([x, y])
        P, W = np.array(P), np.array(W)
        if len(P) < 6:
            print(color, "样本不足", len(P))
            continue

        # 留一验证：小网格也能做，比奇偶折更严格
        loo = []
        for i in range(len(P)):
            tr = np.ones(len(P), bool)
            tr[i] = False
            if tr.sum() < 5:
                continue
            H_ = fit_h(P[tr], W[tr])
            q = apply_h(H_, P[i])
            loo.append(np.hypot(q[0] - W[i][0], q[1] - W[i][1]) * 1000)
        loo = np.array(loo)

        H = fit_h(P, W)
        res = np.array([np.hypot(*(np.array(apply_h(H, p)) - w)) * 1000 for p, w in zip(P, W)])
        print("%-5s n=%2d | 留一 中位 %.2f p90 %.2f max %.2f | 全量残差 中位 %.2f max %.2f (mm)"
              % (color, len(P), np.median(loo), np.percentile(loo, 90), loo.max(),
                 np.median(res), res.max()))
        np.savez("out/calib_top_%s.npz" % color, H=H, pix=P,
                 resid=(np.array([apply_h(H, p) for p in P]) - W))

    ren.close()
    print("\n已存 out/calib_top_{red,green,blue}.npz")


if __name__ == "__main__":
    main()
