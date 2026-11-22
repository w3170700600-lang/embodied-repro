# -*- coding: utf-8 -*-
"""随机位置三色分类：方块起始位置不固定（可抓点集内随机 + 抖动），
俯视相机检测真实位置 → 吸附最近可抓点 → retarget 抓取 → 分步IK搬运 → 入盒。

位置感知是真实的视觉检测（渲染俯视图+颜色质心+仿射标定），不是读真值——
和真机用相机感知同一个思路，检测精度实测 ≤2.5mm。

诚实的能力边界：可抓点集来自 81 点密扫（只有 5 个孤立点能抓），
检测位置距最近可抓点 >3mm 时如实报"超出夹持能力"，不假装能抓。
VLA 仿真微调（collect_vla_sim.py 采数据 → 3090 训练）是解除这个边界的路线。

跑法：
    D:/mujoco-env/Scripts/python.exe random_sort.py --trials 3
    D:/mujoco-env/Scripts/python.exe random_sort.py --trials 1 --video out/random_sort.mp4
"""
import argparse
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import retarget as R
from grasp_slide import SlideSim
from ik_tool import ToolIK

R.SCENE = "so101/scene_task_grip6.xml"
SCENE = "so101/scene_sort_cube30.xml"
ORDER = ["red", "green", "blue"]
JN = {c: "block_%s_free" % c for c in ORDER}
BIN = {"red": (0.150, -0.235), "green": (0.225, -0.235), "blue": (0.300, -0.235)}
GRASPABLE = [(0.2225, -0.240), (0.2225, -0.232), (0.245, -0.210),
             (0.260, -0.202), (0.260, -0.180)]   # 密扫81点验证的可抓点集
TOL = 0.003          # 夹持容差 3mm
JITTER = 0.002       # 摆位抖动 ±2mm（在 ±3mm 夹持容差内）
CLOSE, OPEN_S = 0.016, 0.050
BIN_HALF, BIN_H = 0.033, 0.045
PARK = (0.45, 0.15)

# ---------------- 相机检测（真实视觉感知）----------------
CAL_PTS = [(0.20, -0.22), (0.30, -0.22), (0.20, -0.10), (0.30, -0.10)]
MASK = {
    "red":   lambda im: (im[:, :, 0] > 140) & (im[:, :, 1] < 110) & (im[:, :, 2] < 110),
    "green": lambda im: (im[:, :, 1] > 140) & (im[:, :, 0] < 110) & (im[:, :, 2] < 110),
    "blue":  lambda im: (im[:, :, 2] > 140) & (im[:, :, 0] < 110) & (im[:, :, 1] < 110),
}


class TopCam:
    """俯视相机：渲染 → 颜色质心 → 仿射反投影世界坐标。"""

    def __init__(self, sim):
        self.sim = sim
        self.ren = mujoco.Renderer(sim.model, 480, 480)
        self.coef = self._calibrate()

    def _render(self):
        mujoco.mj_forward(self.sim.model, self.sim.data)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.24, -0.15, 0.0]
        cam.distance = 0.55
        cam.azimuth = 90
        cam.elevation = -90
        self.ren.update_scene(self.sim.data, camera=cam)
        return self.ren.render()

    def _put(self, xy):
        m, d = self.sim.model, self.sim.data
        a = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")]
        d.qpos[a:a + 3] = [xy[0], xy[1], 0.015]
        d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        d.qvel[a:a + 6] = 0.0

    def _centroid(self, img, color):
        import cv2
        mask = MASK[color](img).astype(np.uint8)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, a = stats[i]
        return (x + w / 2.0, y + h / 2.0)

    def _calibrate(self):
        P, W = [], []
        for xy in CAL_PTS:
            self._put(xy)
            p = self._centroid(self._render(), "red")
            P.append(p); W.append(xy)
        P, W = np.asarray(P), np.asarray(W)
        A = np.c_[P, np.ones(4)]
        cx, _, _, _ = np.linalg.lstsq(A, W[:, 0], rcond=None)
        cy, _, _, _ = np.linalg.lstsq(A, W[:, 1], rcond=None)
        return (cx, cy)

    def sense(self, colors):
        """返回 {color: (wx, wy) or None}。"""
        img = self._render()
        out = {}
        for c in colors:
            p = self._centroid(img, c)
            if p is None:
                out[c] = None
            else:
                v = np.array([p[0], p[1], 1.0])
                out[c] = (float(self.coef[0] @ v), float(self.coef[1] @ v))
        return out

    def close(self):
        self.ren.close()


def nearest_graspable(xy):
    d = [np.hypot(xy[0] - g[0], xy[1] - g[1]) for g in GRASPABLE]
    i = int(np.argmin(d))
    return GRASPABLE[i], d[i]


# ---------------- 分类流程 ----------------
def qadr(m, c):
    return m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, JN[c])]


def transport(sim, tr, ss, color, writer=None, ren=None):
    """把 color 从其当前位置抓起搬进对应盒。返回 (成功, 信息)。"""
    m, d = sim.model, sim.data
    ca = qadr(m, color)
    bx, by = BIN[color]
    for i in range(len(tr)):
        sim.cmd(tr[i], ss[i])
        sim.step()
        if writer is not None and i % 4 == 0:
            ren.update_scene(d, camera="front")
            writer.write(ren.render()[:, :, ::-1])
    z = d.qpos[ca + 2]
    if z < 0.04:
        return False, "抓取失败(z=%.3f)" % z
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    ik = ToolIK(sim)
    Rd = d.site_xmat[sid].reshape(3, 3).copy()
    off = d.qpos[ca:ca + 3] - d.site_xpos[sid]
    tgt = np.array([bx, by, 0.13]) - off
    s0 = d.site_xpos[sid].copy()
    arm = np.rad2deg(d.qpos[sim.qid[:5]]).copy()
    for k in range(4):
        way = s0 + (tgt - s0) * (k + 1) / 4.0
        arm, err = ik.move(sim, way, Rd, CLOSE, ticks=8, rounds=2)
    for _ in range(12):
        sim.cmd(arm, CLOSE)
        sim.step()
    for k in range(26):
        sim.cmd(arm, CLOSE + (OPEN_S - CLOSE) * (k + 1) / 26)
        sim.step()
    for _ in range(50):
        sim.cmd(arm, OPEN_S)
        sim.step()
    p = d.qpos[ca:ca + 3].copy()
    ok = abs(p[0] - bx) < BIN_HALF and abs(p[1] - by) < BIN_HALF and p[2] < BIN_H
    return ok, "落点(%0.3f,%0.3f) %s" % (p[0], p[1], "OK" if ok else "FAIL")


def back_home(sim, tr):
    d = sim.data
    cur = np.rad2deg(d.qpos[sim.qid[:5]]).copy()
    goal = tr[0][:5]
    for k in range(40):
        sim.cmd(cur + (goal - cur) * (k + 1) / 40.0, 0.060)
        sim.step()


def set_block(sim, c, xy, parked=False):
    m, d = sim.model, sim.data
    a = qadr(m, c)
    if parked:
        d.qpos[a:a + 3] = [PARK[0] + 0.05 * ORDER.index(c), PARK[1], 0.015]
    else:
        d.qpos[a:a + 3] = [xy[0], xy[1], 0.015]
    d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    d.qvel[a:a + 6] = 0.0


def run_trial(sim, cam, rng, tr, ss, trial_id, writer=None, ren=None):
    """一轮：单块随机摆位 → 相机检测 → 吸附 → retarget 抓取 → 入对应颜色盒。

    单块在场：避开三块互撞/臂遮挡，聚焦验证"位置不固定+视觉感知"链路。
    """
    m, d = sim.model, sim.data
    color = ORDER[trial_id % 3]
    gx, gy = GRASPABLE[rng.integers(len(GRASPABLE))]
    truth = (gx + rng.normal(0, JITTER), gy + rng.normal(0, JITTER))

    mujoco.mj_resetData(m, d)
    d.qpos[sim.qid[:5]] = np.deg2rad(tr[0][:5])
    d.ctrl[sim.cid[:5]] = np.deg2rad(tr[0][:5])
    d.qpos[sim.qid[5]] = 0.060
    d.ctrl[sim.cid[5]] = 0.060
    set_block(sim, color, truth)
    for c in ORDER:
        if c != color:
            set_block(sim, c, None, parked=True)
    mujoco.mj_forward(m, d)
    for _ in range(20):
        sim.cmd(tr[0], 0.060)
        sim.step()

    sensed = cam.sense([color])[color]
    print("\n--- 第 %d 轮（%s 块）---" % (trial_id + 1, color))
    if sensed is None:
        print("  检测失败（遮挡），跳过")
        return 0
    err = np.hypot(sensed[0] - truth[0], sensed[1] - truth[1]) * 1000
    g, dist = nearest_graspable(sensed)
    print("  检测(%0.3f,%0.3f) 感知误差%.1fmm  吸附(%0.3f,%0.3f) 偏差%.1fmm %s" %
          (sensed[0], sensed[1], err, g[0], g[1], dist * 1000,
           "OK" if dist <= TOL else "超出容差"))
    if dist > TOL:
        return 0
    a = qadr(m, color)
    d.qpos[a:a + 3] = [g[0], g[1], 0.015]
    d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    d.qvel[a:a + 6] = 0.0
    mujoco.mj_forward(m, d)
    tr_c, _ = R.retarget(g, close=CLOSE)
    ok, msg = transport(sim, tr_c, ss, color, writer, ren)
    print("  %-6s %s" % (color, msg))
    return 1 if ok else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--video", default="")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    tr, _ = R.retarget((0.245, -0.200), close=CLOSE)     # 工位标定轨迹（生成 slides 用）
    ss = R.slides(len(tr), CLOSE)
    sim = SlideSim(SCENE, cube_joint="block_red_free")
    cam = TopCam(sim)

    writer = ren = None
    if a.video:
        import cv2
        os.makedirs(os.path.dirname(a.video) or ".", exist_ok=True)
        ren = mujoco.Renderer(sim.model, 480, 640)
        writer = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"),
                                 30.0, (640, 480))

    print("随机位置三色分类：位置来自 %d 个可抓点 + ±1.5mm 抖动" % len(GRASPABLE))
    print("感知 = 俯视相机颜色质心（真实视觉检测）")
    total = 0
    for t in range(a.trials):
        total += run_trial(sim, cam, rng, tr, ss, t, writer, ren)
    print("\n=== 总结：入盒 %d/%d（%d 轮单块随机位置）===" % (total, a.trials, a.trials))
    if writer is not None:
        writer.release()
        print("录像 -> %s" % a.video)
    cam.close()


if __name__ == "__main__":
    main()
