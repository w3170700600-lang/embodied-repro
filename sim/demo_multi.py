# -*- coding: utf-8 -*-
"""B 方案：三块同场，按指定颜色选一块 → 搬进同色盒。

与 demo_smooth.py 的区别：
  - 三个方块同时摆在开敞台面（互不重叠，两两间距 ≥ 50mm）
  - 只抓目标任务指定的那一个，另外两个全程不能被碰动（逐帧做几何净空检查）
  - 画面带任务文本（"put the RED cube into the RED box"），与真机指令格式一致

跑法：D:/mujoco-env/Scripts/python.exe demo_multi.py --target red
"""
import argparse
import itertools
import os
import random
import shutil
import subprocess
import tempfile

import cv2
import mujoco
import numpy as np

from demo_smooth import CLOSE_ANG, FPS, FFMPEG, Robot, ease

BIN = {"red": (0.150, -0.235), "green": (0.225, -0.235), "blue": (0.300, -0.235)}
COLORS = ("red", "green", "blue")
CUBE_HALF = 0.015
# 停靠姿态：全零位（夹持点 z=242mm、离方块带 229mm）。原 HOME 的夹持点在 z=-5mm，
# 相当于把手臂停在方块堆里，回位时必然擦碰其余方块。
REST = np.zeros(5)

# 实测可达且不碰桌面的网格（x 0.204~0.330, y -0.180~-0.090）
AREA = [(0.204, -0.180), (0.218, -0.180), (0.218, -0.165), (0.232, -0.180),
        (0.232, -0.165), (0.232, -0.150), (0.246, -0.180), (0.246, -0.165),
        (0.246, -0.150), (0.246, -0.135), (0.246, -0.120),
        (0.260, -0.180), (0.260, -0.165), (0.260, -0.150), (0.260, -0.135),
        (0.260, -0.120), (0.260, -0.105), (0.260, -0.090),
        (0.274, -0.180), (0.274, -0.165), (0.274, -0.150), (0.274, -0.135),
        (0.274, -0.120), (0.274, -0.105), (0.274, -0.090),
        (0.288, -0.180), (0.288, -0.165), (0.288, -0.150), (0.288, -0.135),
        (0.288, -0.120), (0.288, -0.105), (0.288, -0.090),
        (0.302, -0.180), (0.302, -0.165), (0.302, -0.150), (0.302, -0.135),
        (0.302, -0.120), (0.302, -0.105), (0.302, -0.090),
        (0.316, -0.150), (0.316, -0.135), (0.316, -0.120), (0.316, -0.105),
        (0.316, -0.090),
        (0.330, -0.135), (0.330, -0.120), (0.330, -0.105), (0.330, -0.090)]


def box_dist(pt, center, half=CUBE_HALF):
    """点到轴对齐立方体表面的距离（内部为负）。"""
    q = np.abs(np.asarray(pt) - np.asarray(center)) - half
    return float(np.linalg.norm(np.maximum(q, 0)) + min(np.max(q), 0.0))


def sample_layout(rng, min_sep=0.050, tries=4000):
    """随机取三块互不重叠的落点。"""
    for _ in range(tries):
        pts = rng.sample(AREA, 3)
        ds = [np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in itertools.combinations(pts, 2)]
        if min(ds) >= min_sep:
            jit = [(round(x + rng.uniform(-0.002, 0.002), 4),
                    round(y + rng.uniform(-0.002, 0.002), 4)) for x, y in pts]
            dj = [np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in itertools.combinations(jit, 2)]
            if min(dj) >= min_sep - 0.002:
                return jit
    raise RuntimeError("找不到合法三块布局")


def gripper_points(r):
    """夹爪上用于净空检查的代表点（指面/指尖/掌部）。"""
    m, d = r.m, r.d
    pts = []
    for g in range(m.ngeom):
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if not ("jaw" in bn or bn == "gripper"):
            continue
        pts.append(d.geom_xpos[g].copy())
    return np.array(pts)


def clearance_to(r, centers, skip=None):
    """夹爪代表点到其余方块的最小净空。"""
    pts = gripper_points(r)
    best = 1e9
    for c, xy in centers.items():
        if c == skip:
            continue
        ctr = np.array([xy[0], xy[1], CUBE_HALF])
        best = min(best, min(box_dist(p, ctr) for p in pts))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="red", choices=COLORS)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    r = Robot()
    m, d = r.m, r.d
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}

    # ---- 摆位（三块同场）：多试几组，挑"抓取时夹爪离另外两块最远"的 ----
    def apply(assign):
        mujoco.mj_resetData(m, d)
        for c in COLORS:
            d.qpos[qj[c]:qj[c] + 3] = [assign[c][0], assign[c][1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)

    def pose_clearance(assign, deg):
        r.set_arm(deg)
        mujoco.mj_forward(m, d)
        return clearance_to(r, assign, skip=a.target)

    best = None
    for attempt in range(10):
        pts = sample_layout(rng)
        assign = dict(zip(rng.sample(COLORS, 3), pts))
        apply(assign)
        tg = np.array([assign[a.target][0], assign[a.target][1], CUBE_HALF])
        d.qpos[r.qa["gripper"]] = 1.60
        mujoco.mj_forward(m, d)
        deg_above = r.ik_site(tg + np.array([0, 0, 0.085]))
        d.qpos[r.qa["gripper"]] = 1.60
        mujoco.mj_forward(m, d)
        deg_grasp = r.ik_site(tg + np.array([0, 0, -0.004]))
        cmin = min(pose_clearance(assign, deg_above), pose_clearance(assign, deg_grasp))
        print("  布局 %d: 抓取位净空 %.1fmm" % (attempt + 1, cmin * 1000))
        if best is None or cmin > best[0]:
            best = (cmin, assign)
        if cmin >= 0.020:
            break
    assign = best[1]
    apply(assign)
    print("三块落点:", {c: ("%.3f,%.3f" % assign[c]) for c in COLORS}, " 净空 %.1fmm" % (best[0] * 1000))
    print("目标:", a.target)

    tgt = np.array([assign[a.target][0], assign[a.target][1], CUBE_HALF])
    bx, by = BIN[a.target]

    # ---- 关键姿态 ----
    r.set_arm(REST)
    d.qpos[r.qa["gripper"]] = 1.60
    mujoco.mj_forward(m, d)
    above = r.ik_site(tgt + np.array([0, 0, 0.085]))
    d.qpos[r.qa["gripper"]] = 1.60
    mujoco.mj_forward(m, d)
    grasp = deg_above
    zt = -0.004
    for _ in range(8):                      # IK 分支可能导致掌部低于桌面：逐级抬高直到净空 ≥2mm
        d.qpos[r.qa["gripper"]] = CLOSE_ANG
        r.set_arm(deg_above)
        mujoco.mj_forward(m, d)
        grasp = r.ik_site(tgt + np.array([0, 0, zt]))
        r.set_arm(grasp)
        mujoco.mj_forward(m, d)
        low = r.gripper_lowest_z()
        if low > 0.002:
            break
        zt += 0.003
    lift = r.ik_site(tg + np.array([0, 0, 0.115]))
    over_bin = r.ik_site(np.array([bx, by, 0.130]))
    in_bin = r.ik_site(np.array([bx, by, 0.045]))
    retract = r.ik_site(np.array([bx, by, 0.150]))
    r.set_arm(grasp)
    mujoco.mj_forward(m, d)
    print("IK 完成；抓取姿态爪指最低 z = %+.1fmm" % (r.gripper_lowest_z() * 1000))

    segs = [
        (REST, above, 50, 1.60, 1.60),
        (above, grasp, 35, 1.60, 1.60),
        (grasp, grasp, 26, 1.60, CLOSE_ANG),
        (grasp, lift, 40, CLOSE_ANG, CLOSE_ANG),
        (lift, over_bin, 45, CLOSE_ANG, CLOSE_ANG),
        (over_bin, in_bin, 30, CLOSE_ANG, CLOSE_ANG),
        (in_bin, in_bin, 26, CLOSE_ANG, 1.30),
        (in_bin, retract, 24, 1.30, 1.30),      # 先在盒子正上方抬起，避免低空横扫碰到别的方块
        (retract, REST, 50, 1.30, 1.30),
    ]

    tmpd = tempfile.mkdtemp(prefix="multi_")
    ren = mujoco.Renderer(m, 480, 640)
    fi = 0
    grasped = False
    cube_follow = None
    dropping = False
    drop_from, drop_i, drop_n = 0.0, 0, 14
    prev = d.qpos[qj[a.target]:qj[a.target] + 3].copy()
    max_jump, jump_at = 0.0, -1
    min_clear, min_clear_f = 1e9, -1

    for si, (p0, p1, n, g0, g1) in enumerate(segs):
        for k in range(n):
            t = ease((k + 1) / n)
            r.set_arm(p0 + (p1 - p0) * t)
            d.qpos[r.qa["gripper"]] = g0 + (g1 - g0) * t
            if si == 2 and k == n - 1:
                mujoco.mj_forward(m, d)
                cube_follow = d.qpos[qj[a.target]:qj[a.target] + 3] - r.pinch()
                grasped = True
            if si == 6 and k == n - 1:
                drop_from, drop_i, dropping, grasped = d.qpos[qj[a.target] + 2], 0, True, False
            if dropping:
                drop_i += 1
                d.qpos[qj[a.target] + 2] = drop_from + (0.020 - drop_from) * ease(drop_i / drop_n)
                if drop_i >= drop_n:
                    dropping = False
            mujoco.mj_forward(m, d)
            if grasped:
                d.qpos[qj[a.target]:qj[a.target] + 3] = r.pinch() + cube_follow
                mujoco.mj_forward(m, d)

            # 净空：不能碰到另外两个方块
            cl = clearance_to(r, assign, skip=a.target)
            if cl < min_clear:
                min_clear, min_clear_f = cl, fi + 1

            step = float(np.linalg.norm(d.qpos[qj[a.target]:qj[a.target] + 3] - prev))
            if step > max_jump:
                max_jump, jump_at = step, fi + 1
            prev = d.qpos[qj[a.target]:qj[a.target] + 3].copy()

            ren.update_scene(d, camera=r.cam)
            img = ren.render().copy()
            cv2.rectangle(img, (0, 0), (640, 30), (0, 0, 0), -1)
            cv2.putText(img, 'task: "put the %s cube into the %s box"' % (a.target.upper(), a.target.upper()),
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(os.path.join(tmpd, "f%05d.png" % fi), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            fi += 1

    out = a.out or os.path.join("out", "示范_三块选色_%s.mp4" % a.target)
    rr = subprocess.run([FFMPEG, "-y", "-framerate", str(FPS),
                         "-i", os.path.join(tmpd, "f%05d.png"),
                         "-c:v", "libx264", "-preset", "fast", "-crf", "21",
                         "-pix_fmt", "yuv420p", out], capture_output=True, text=True)
    shutil.rmtree(tmpd, ignore_errors=True)
    print("方块单帧最大位移 %.1fmm（第 %d 帧）%s"
          % (max_jump * 1000, jump_at, "✓ 无瞬移" if max_jump < 0.012 else "❌ 有跳变"))
    print("夹爪与另外两块的最近净空 %.1fmm（第 %d 帧）%s"
          % (min_clear * 1000, min_clear_f, "✓ 没碰" if min_clear > 0.004 else "❌ 会碰到"))
    fin = d.qpos[qj[a.target]:qj[a.target] + 3]
    print("落盒位置 (%.3f,%.3f,%.3f) 距盒中心 %.1fmm  盒内净空 %.1fmm"
          % (fin[0], fin[1], fin[2],
             np.hypot(fin[0] - bx, fin[1] - by) * 1000,
             (0.035 - 0.015 - max(abs(fin[0] - bx), abs(fin[1] - by))) * 1000))
    print("输出:", out if rr.returncode == 0 else rr.stderr[-300:])


if __name__ == "__main__":
    main()
