# -*- coding: utf-8 -*-
"""三色分类搬取 · 交互演示面板（视觉修复版）。

3D 用 MuJoCo 被动 viewer（鼠标能转视角/缩放），旁边 tkinter 面板放按钮。
场景是 so101/scene_sort_visual.xml —— slide 物理平行夹持 + hinge 视觉补偿，
夹爪张开时像真机剪刀式摆开，不会飞。

按钮：
    ▶ 跑三色分类    三块依次：投料到工位 → 抓取 → 分步IK搬运 → 松爪入盒 → 回HOME
    ⟲ 复位          红块回工位，绿/蓝块回暂存位，手臂回起点
    ⏸ 暂停/继续     冻结动画
状态行显示当前阶段与入盒结果。

跑法：
    D:/mujoco-env/Scripts/python.exe sort_panel.py
"""
import argparse
import tkinter as tk

import mujoco
import numpy as np
from mujoco import viewer as mj_viewer

import retarget as R
import sort_two_stage as S
from grasp_slide import SlideSim
from ik_tool import ToolIK

R.SCENE = "so101/scene_task_grip6.xml"      # retarget 用对齐场景生成抓取轨迹
SCENE = S.SCENE                              # so101/scene_sort_visual.xml
ORDER = ["red", "green", "blue"]
PARK = (0.42, 0.16)


class Panel:
    def __init__(self, root):
        self.root = root
        self.sim = SlideSim(SCENE)
        self.m, self.d = self.sim.model, self.sim.data
        self.viewer = mj_viewer.launch_passive(self.m, self.d)
        self.viewer.cam.lookat[:] = [0.24, -0.18, 0.06]
        self.viewer.cam.distance = 0.65
        self.viewer.cam.azimuth = 55
        self.viewer.cam.elevation = -20

        # 预计算抓取轨迹（关节角 + 夹爪时序）
        self.tr, _ = R.retarget(S.GRAB, close=S.CLOSE)
        self.ss = R.slides(len(self.tr), S.CLOSE)

        self.gen = None
        self.paused = False
        self.results = []
        self.build_ui()
        self.reset()
        self.tick()

    # ---------------- 界面 ----------------
    def build_ui(self):
        r = self.root
        r.title("SO-101 三色分类（视觉修复版）")
        r.geometry("300x230")
        f = ("Microsoft YaHei UI", 10)
        tk.Button(r, text="▶  跑三色分类", font=("Microsoft YaHei UI", 12, "bold"),
                  command=self.start).pack(fill="x", padx=8, pady=(10, 4))
        row = tk.Frame(r)
        row.pack(fill="x", padx=8)
        self.btn_pause = tk.Button(row, text="⏸ 暂停", font=f, width=8,
                                   command=self.toggle_pause)
        self.btn_pause.pack(side="left", expand=True, fill="x")
        tk.Button(row, text="⟲ 复位", font=f, width=8,
                  command=self.reset).pack(side="left", expand=True, fill="x")
        self.info = tk.Label(r, text="就绪。点「跑三色分类」看完整动画。", font=f,
                             justify="left", anchor="nw", wraplength=280)
        self.info.pack(fill="both", expand=True, padx=8, pady=6)

    # ---------------- 场景摆位 ----------------
    def qadr(self, c):
        return self.m.jnt_qposadr[
            mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, S.JN[c])]

    def set_block(self, c, xy=None, parked=False):
        a = self.qadr(c)
        if parked:
            self.d.qpos[a:a + 3] = [PARK[0] + 0.05 * ORDER.index(c), PARK[1], 0.015]
        else:
            self.d.qpos[a:a + 3] = [xy[0], xy[1], 0.015]
        self.d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        self.d.qvel[a:a + 6] = 0.0

    def reset(self):
        self.gen = None
        self.results = []
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.sim.qid[:5]] = np.deg2rad(self.tr[0][:5])
        self.d.ctrl[self.sim.cid[:5]] = np.deg2rad(self.tr[0][:5])
        self.d.qpos[self.sim.qid[5]] = 0.060
        self.d.ctrl[self.sim.cid[5]] = 0.060
        self.set_block("red", S.GRAB)
        for c in ("green", "blue"):
            self.set_block(c, parked=True)
        mujoco.mj_forward(self.m, self.d)
        for _ in range(20):
            self.sim.cmd(self.tr[0], 0.060)
            self.sim.step()
        self.info.configure(text="已复位。点「跑三色分类」开始。")

    def toggle_pause(self):
        self.paused = not self.paused
        self.btn_pause.configure(text="▶ 继续" if self.paused else "⏸ 暂停")

    def start(self):
        if self.gen is None:
            self.reset()
            self.gen = self.sort_sequence()

    # ---------------- 动作序列（生成器，逐帧 yield）----------------
    def play(self, arm_seq, slide_seq, label=None):
        """回放一段 (arm, grip) 帧。arm_seq 可为 (N,5) 或标量姿态重复。"""
        for i in range(len(arm_seq)):
            self.sim.cmd(arm_seq[i], slide_seq[i])
            self.sim.step()
            if label:
                self.info.configure(text=label + "  帧 %d/%d" % (i + 1, len(arm_seq)))
            yield

    def back_home(self):
        cur = np.rad2deg(self.d.qpos[self.sim.qid[:5]]).copy()
        goal = self.tr[0][:5]
        arm = np.array([cur + (goal - cur) * (k + 1) / 40.0 for k in range(40)])
        sl = np.full(40, 0.060)
        for _ in self.play(arm, sl, "回 HOME"):
            yield

    def sort_sequence(self):
        ik = ToolIK(self.sim)
        ik.on_step = self.viewer.sync
        ok_n = 0
        for i, color in enumerate(ORDER):
            if i > 0:
                for _ in self.back_home():
                    yield
                self.set_block(color, S.GRAB)          # 投料
                mujoco.mj_forward(self.m, self.d)
                for _ in range(15):
                    self.sim.cmd(self.tr[0], 0.060)
                    self.sim.step()
                yield
            ca = self.qadr(color)
            bx, by = S.BIN[color]
            # 1) 抓取
            for _ in self.play(self.tr, self.ss, "%s 抓取" % color):
                yield
            z = self.d.qpos[ca + 2]
            if z < 0.04:
                self.results.append("%s 抓取失败" % color)
                continue
            # 2) 分步 IK 搬运（ToolIK 内部 step，on_step 刷新 viewer）
            sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
            Rd = self.d.site_xmat[sid].reshape(3, 3).copy()
            off = self.d.qpos[ca:ca + 3] - self.d.site_xpos[sid]
            tgt = np.array([bx, by, 0.13]) - off
            s0 = self.d.site_xpos[sid].copy()
            arm = np.rad2deg(self.d.qpos[self.sim.qid[:5]]).copy()
            for k in range(4):
                way = s0 + (tgt - s0) * (k + 1) / 4.0
                arm, err = ik.move(self.sim, way, Rd, S.CLOSE, ticks=8, rounds=2)
                self.info.configure(text="%s 搬运 第%d/4段 残差%.0fmm" %
                                         (color, k + 1, err * 1000))
                yield
            for _ in range(12):
                self.sim.cmd(arm, S.CLOSE)
                self.sim.step()
            # 3) 松爪落盒
            arm_open = np.array([arm] * 26)
            sl_open = np.array([S.CLOSE + (S.OPEN - S.CLOSE) * (k + 1) / 26
                                for k in range(26)])
            for _ in self.play(arm_open, sl_open, "%s 松爪" % color):
                yield
            sl_hold = np.full(50, S.OPEN)
            for _ in self.play(np.array([arm] * 50), sl_hold, "%s 落盒" % color):
                yield
            p = self.d.qpos[ca:ca + 3].copy()
            ok = (abs(p[0] - bx) < S.BIN_HALF and abs(p[1] - by) < S.BIN_HALF
                  and p[2] < S.BIN_H)
            ok_n += ok
            self.results.append("%s -> %s盒 %s" %
                                (color, color, "OK" if ok else "FAIL"))
            self.info.configure(text="\n".join(self.results))
        # 终检
        for _ in range(60):
            self.sim.cmd(self.tr[0], 0.060)
            self.sim.step()
            yield
        final = []
        for c in ORDER:
            p = self.d.qpos[self.qadr(c):self.qadr(c) + 3]
            bx, by = S.BIN[c]
            ink = abs(p[0] - bx) < S.BIN_HALF and abs(p[1] - by) < S.BIN_HALF and p[2] < S.BIN_H
            final.append("%s %s" % (c, "在盒" if ink else "出盒"))
        self.info.configure(text="\n".join(self.results) +
                            "\n--- 静置终检 ---\n" + "\n".join(final) +
                            "\n入盒 %d/3" % ok_n)

    # ---------------- 主循环 ----------------
    def tick(self):
        if self.gen is not None and not self.paused:
            try:
                next(self.gen)          # 每帧走 2 步仿真，动画 ≈2x 实时
                next(self.gen)
            except StopIteration:
                self.gen = None
        self.viewer.sync()
        self.root.after(30, self.tick)


def main():
    root = tk.Tk()
    Panel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
