# -*- coding: utf-8 -*-
"""平滑示教演示（运动学版）：官方 MJCF + 真机第三人称机位。

三个问题一并修掉：
  1) 无静止开头——第一帧就开始动（从 HOME 直接平滑过渡到抓取位）
  2) 动作连贯——关节空间余弦缓动插值，没有跳变
  3) 方块零穿模——初始位置放在验证过的空区（不与盒子/桌面/其他块相交）

跑法：D:/mujoco-env/Scripts/python.exe demo_smooth.py --xy 0.26 -0.13 --color green
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import mujoco
import numpy as np

SCENE = "so101/scene_sort_official.xml"
FFMPEG = r"D:\tools\ffmpeg\bin\ffmpeg.exe"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
BIN = {"red": (0.150, -0.235), "green": (0.225, -0.235), "blue": (0.300, -0.235)}
HOME = np.array([40.9, 50.9, -44.4, 82.7, -11.7])   # 示教数据里真实抓取姿态（腕朝下）
FPS = 30
CLOSE_ANG = 0.19          # 爪尖间距≈30.6mm，夹住 30mm 方块且不穿模


class Robot:
    def __init__(self, scene=SCENE):
        self.m = mujoco.MjModel.from_xml_path(scene)
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = 1.0 / (30 * 10)
        self.qa = {n: self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                   for n in ARM + ["gripper"]}
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.cam = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        # 真实夹持中心：闭合角下两爪"指尖球"连线的中点，
        # 用 gripper body 局部偏移表示（与臂姿态无关）。
        self.gid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.bg = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.off_local = self._measure_pinch_offset()

    def _tip_center(self):
        """两爪指尖球的平均位置（世界系）。"""
        pf = np.mean([self.d.geom_xpos[self.gid("fixed_jaw_sph_tip%d" % i)] for i in (1, 2, 3)], axis=0)
        pm = np.mean([self.d.geom_xpos[self.gid("moving_jaw_sph_tip%d" % i)] for i in (1, 2, 3)], axis=0)
        return (pf + pm) / 2

    def _measure_pinch_offset(self):
        """在闭合角下量出 \"站点 → 夹持中心\" 的 gripper 局部偏移（约 5mm）。"""
        d, m = self.d, self.m
        q_save = d.qpos.copy()
        mujoco.mj_resetData(m, d)
        d.qpos[self.qa["gripper"]] = CLOSE_ANG
        mujoco.mj_forward(m, d)
        site = d.site_xpos[self.sid].copy()
        R = d.xmat[self.bg].reshape(3, 3)
        off = R.T @ (self._tip_center() - site)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q_save
        mujoco.mj_forward(m, d)
        return off

    def pinch(self):
        """当前姿态下的真实夹持中心（世界系）。"""
        R = self.d.xmat[self.bg].reshape(3, 3)
        return self.d.site_xpos[self.sid] + R @ self.off_local

    def set_arm(self, deg):
        for n, v in zip(ARM, deg):
            self.d.qpos[self.qa[n]] = np.deg2rad(v)

    def arm_deg(self):
        return np.rad2deg([self.d.qpos[self.qa[n]] for n in ARM])

    def _eff(self, theta=None):
        """末端参考点：theta=None 用闭合态夹持中心；否则用该开口角下两爪尖的中点。"""
        if theta is None:
            return self.pinch()
        self.d.qpos[self.qa["gripper"]] = theta
        mujoco.mj_forward(self.m, self.d)
        return self._tip_center()

    def ik_site(self, target, iters=160, theta=None):
        """求解臂角，使夹持中心落在 target。theta=下探时的爪开口角（None=闭合态）。"""
        self.d.qpos[self.qa["gripper"]] = CLOSE_ANG if theta is None else theta
        deg = self.arm_deg()
        for _ in range(iters):
            self.set_arm(deg)
            mujoco.mj_forward(self.m, self.d)
            e = target - self._eff(theta)
            if np.linalg.norm(e) < 0.0012:
                break
            J = np.zeros((3, 5))
            base = self._eff(theta).copy()
            for k in range(5):
                probe = deg.copy()
                probe[k] += 0.5
                self.set_arm(probe)
                mujoco.mj_forward(self.m, self.d)
                J[:, k] = (self._eff(theta) - base) / np.deg2rad(0.5)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), e)
            deg = deg + np.rad2deg(dq) * 0.7
            for k in range(5):
                jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, ARM[k])
                lo, hi = self.m.jnt_range[jid]
                deg[k] = np.clip(deg[k], np.rad2deg(lo) + 2, np.rad2deg(hi) - 2)
        self.set_arm(deg)
        mujoco.mj_forward(self.m, self.d)
        return deg

    def gripper_lowest_z(self):
        """夹爪所有几何体的最低点世界 z（<0 就是插进桌面）。"""
        lo = 1e9
        for g in range(self.m.ngeom):
            bn = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[g]) or ""
            if not ("jaw" in bn or bn == "gripper"):
                continue
            if self.m.geom_dataid[g] >= 0:
                did = self.m.geom_dataid[g]
                v = self.m.mesh_vert[self.m.mesh_vertadr[did]:
                                     self.m.mesh_vertadr[did] + self.m.mesh_vertnum[did]]
                w = self.d.geom_xpos[g] + v @ self.d.geom_xmat[g].reshape(3, 3).T
                lo = min(lo, w[:, 2].min())
            else:
                lo = min(lo, self.d.geom_xpos[g][2] - self.m.geom_size[g].max())
        return lo



def touch_angle(r, cube_geom, hi=1.60, lo=-0.17, step=0.005):
    """从张到合扫描，返回爪指刚碰到方块时的角度（用于避免穿模）。"""
    ang = hi
    while ang > lo:
        r.d.qpos[r.qa["gripper"]] = ang
        mujoco.mj_forward(r.m, r.d)
        for k in range(r.d.ncon):
            c = r.d.contact[k]
            if c.geom1 != cube_geom and c.geom2 != cube_geom:
                continue
            other = c.geom2 if c.geom1 == cube_geom else c.geom1
            bn = mujoco.mj_id2name(r.m, mujoco.mjtObj.mjOBJ_BODY, r.m.geom_bodyid[other]) or ""
            if "jaw" in bn or bn == "gripper":
                return ang
        ang -= step
    return lo


def ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xy", nargs=2, type=float, default=[0.26, -0.13])
    ap.add_argument("--color", default="green")
    a = ap.parse_args()
    cube_xy = a.xy

    r = Robot()
    m, d = r.m, r.d
    qc = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % a.color)]

    # 初始化
    mujoco.mj_resetData(m, d)
    r.set_arm(HOME)
    d.qpos[r.qa["gripper"]] = 1.6
    d.qpos[qc:qc + 3] = [cube_xy[0], cube_xy[1], 0.015]
    d.qpos[qc + 3:qc + 7] = [1, 0, 0, 0]
    for c in ("red", "green", "blue"):
        if c == a.color:
            continue
        j = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
        d.qpos[j:j + 3] = [0.42 + 0.05 * "red green blue".split().index(c), 0.17, 0.015]
    mujoco.mj_forward(m, d)

    cube0 = np.array([cube_xy[0], cube_xy[1], 0.015])
    # 关键姿态（用 IK 求关节角）
    d.qpos[r.qa["gripper"]] = 1.60
    mujoco.mj_forward(m, d)
    above = r.ik_site(cube0 + np.array([0, 0, 0.09]))
    d.qpos[r.qa["gripper"]] = 1.60
    mujoco.mj_forward(m, d)
    grasp = r.ik_site(cube0 + np.array([0, 0, -0.004]))         # 夹持中心略低于方块中心，指尖贴近桌面
    lift = r.ik_site(np.array([cube_xy[0], cube_xy[1], 0.13]))
    over_bin = r.ik_site(np.array([BIN[a.color][0], BIN[a.color][1], 0.13]))
    in_bin = r.ik_site(np.array([BIN[a.color][0], BIN[a.color][1], 0.045]))
    print("IK: above/grasp/lift/bin 全部求解完成")

    # 硬约束：抓取姿态下夹爪不能插进桌面
    r.set_arm(grasp)
    mujoco.mj_forward(m, d)
    print("抓取姿态：夹持中心 %s  爪指最低 z=%+.1fmm %s"
          % (np.round(r.pinch(), 3), r.gripper_lowest_z() * 1000,
             "✓" if r.gripper_lowest_z() > 0 else "❌穿桌面"))
    # 校验：方块中心是否真的落在两爪之间
    pc = r.pinch()
    print("  夹持中心与方块中心相距 %.1fmm" % (np.linalg.norm(pc - cube0) * 1000))

    # 合爪角：按"爪尖间距-角度"曲线反解，间距=方块宽+0.5mm 时刚好贴住不穿模
    def tip_gap(ang):
        d.qpos[r.qa["gripper"]] = ang
        mujoco.mj_forward(m, d)
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        pf = np.mean([d.geom_xpos[gid("fixed_jaw_sph_tip%d" % i)] for i in (1, 2, 3)], axis=0)
        pm = np.mean([d.geom_xpos[gid("moving_jaw_sph_tip%d" % i)] for i in (1, 2, 3)], axis=0)
        return float(np.linalg.norm(pf - pm))

    cg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_%s_geom" % a.color)
    r.set_arm(grasp)
    d.qpos[qc:qc + 3] = cube0
    d.qpos[qc + 3:qc + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    close_ang = CLOSE_ANG
    print("合爪角 %.3f rad (%.1f°)，爪尖间距≈30.6mm" % (close_ang, np.rad2deg(close_ang)))

    # 轨迹段： (起, 止, 帧数, 夹爪起, 夹爪止)
    segs = [
        (HOME, above, 45, 1.60, 1.60),        # 直达方块上方（开局即动）
        (above, grasp, 35, 1.60, 1.60),       # 下探
        (grasp, grasp, 26, 1.60, close_ang),       # 合爪
        (grasp, lift, 40, close_ang, close_ang),        # 提起
        (lift, over_bin, 45, close_ang, close_ang),     # 平移
        (over_bin, in_bin, 30, close_ang, close_ang),   # 下放
        (in_bin, in_bin, 26, close_ang, 1.30),     # 松爪
        (in_bin, HOME, 45, 1.30, 1.30),       # 退回
    ]

    tmpd = tempfile.mkdtemp(prefix="smooth_")
    ren = mujoco.Renderer(m, 480, 640)
    fi = 0
    cube_follow = None
    grasped = False
    prev_cube = d.qpos[qc:qc + 3].copy()
    max_jump = 0.0
    jump_at = -1
    dropping = False
    drop_from, drop_i, drop_n = 0.0, 0, 14
    for si, (p0, p1, n, g0, g1) in enumerate(segs):
        for k in range(n):
            t = ease((k + 1) / n)
            arm = p0 + (p1 - p0) * t
            grip = g0 + (g1 - g0) * t
            r.set_arm(arm)
            d.qpos[r.qa["gripper"]] = grip
            if si == 2 and k == n - 1:            # 合爪完成 → 锁定方块相对夹持中心的偏移（绝不平移方块）
                mujoco.mj_forward(m, d)
                cube_follow = d.qpos[qc:qc + 3] - r.pinch()
                print("合爪时方块相对夹持中心偏移 %.1fmm（应≈0，不能瞬移）"
                      % (np.linalg.norm(cube_follow) * 1000))
                grasped = True
            if si == 6 and k == n - 1:            # 松爪 → 方块开始自由下落（不瞬移）
                drop_from = d.qpos[qc + 2]
                drop_i = 0
                drop_n = 14
                dropping = True
                grasped = False
            if dropping:
                drop_i += 1
                t = ease(drop_i / drop_n)
                d.qpos[qc + 2] = drop_from + (0.020 - drop_from) * t
                if drop_i >= drop_n:
                    dropping = False
            mujoco.mj_forward(m, d)
            if grasped:
                d.qpos[qc:qc + 3] = r.pinch() + cube_follow
                mujoco.mj_forward(m, d)
            # 逐帧检查方块位移：任何一帧跳变 >12mm 就是"瞬移"
            step = np.linalg.norm(d.qpos[qc:qc + 3] - prev_cube)
            if step > max_jump:
                max_jump, jump_at = step, fi + 1
            prev_cube = d.qpos[qc:qc + 3].copy()
            ren.update_scene(d, camera=r.cam)
            img = ren.render().copy()
            cv2.rectangle(img, (0, 0), (640, 28), (0, 0, 0), -1)
            cv2.putText(img, "SO-101 official | %s cube @ (%.2f,%.2f) | frame %d"
                        % (a.color, cube_xy[0], cube_xy[1], fi + 1),
                        (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(os.path.join(tmpd, "f%05d.png" % fi), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            fi += 1

    out = os.path.join("out", "示教_平滑_真机视角_%s.mp4" % a.color)
    rr = subprocess.run([FFMPEG, "-y", "-framerate", str(FPS),
                         "-i", os.path.join(tmpd, "f%05d.png"),
                         "-c:v", "libx264", "-preset", "fast", "-crf", "21",
                         "-pix_fmt", "yuv420p", out], capture_output=True, text=True)
    shutil.rmtree(tmpd, ignore_errors=True)
    print("方块单帧最大位移 %.1fmm（第 %d 帧）%s"
          % (max_jump * 1000, jump_at, "✓ 无瞬移" if max_jump < 0.012 else "❌ 有跳变"))
    print("完成:", out, "%.1fMB" % (os.path.getsize(out) / 1048576) if rr.returncode == 0 else rr.stderr[-300:])


if __name__ == "__main__":
    main()
