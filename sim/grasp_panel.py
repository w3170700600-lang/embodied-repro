"""侧边控制面板：点一下按钮就跑自动抓取，3D 窗口实时显示。

为什么不用 MuJoCo 自带的 simulate 面板
--------------------------------------
`simulate` 的 File / Option / Simulation / Joint 那些面板是**写死在程序里**的，
没有"加一个自定义按钮"的接口（也没有插件机制）。所以这里自己做一个小面板：
3D 用 MuJoCo 的被动 viewer（长得和 simulate 一样，鼠标能转视角），
旁边配一个 tkinter 窗口放按钮。

用法：
    D:\\mujoco-env\\Scripts\\python.exe grasp_panel.py
    D:\\mujoco-env\\Scripts\\python.exe grasp_panel.py --hold-off   # 默认不启用保持
    D:\\mujoco-env\\Scripts\\python.exe grasp_panel.py --record out/x.mp4

面板上的东西
    自动抓取        对位下降 → 合爪 → 抬起 → 停住
    保持夹持(吸盘)   勾上：抓稳后方块跟随夹爪（能完整抬起）；不勾：纯物理摩擦（会滑）
    复位            方块回原位、爪子张开
    暂停            冻结物理
    状态行          实时显示 板缝 / 方块高度 / 两板接触数
"""
import argparse
import tkinter as tk
from tkinter import ttk

import mujoco
import numpy as np
from mujoco import viewer as mj_viewer

import auto_grasp_flat as A
from grasp_slide import SlideSim
from ik_tool import ToolIK

OPEN, CLOSE, HOVER = A.OPEN_MM / 1000, A.CLOSE_MM / 1000, A.HOVER


def grasp_sequence(sim, ik, hold_enabled, on_state, slot):
    """动作序列直接复用 auto_grasp_flat.demo_sequence（回放示教 + 合成合爪）。

    ik 参数保留只为兼容旧调用；接近/抬起都不再走 IK —— IK 在这个 5 自由度臂上
    会在多个构型之间跳，下发出去就是整条臂乱抖（详见 README「为什么会抖」）。
    """
    return A.demo_sequence(sim, hold_enabled, on_state, slot)



class Panel:
    def __init__(self, root, hold_default=True, record=None):
        self.root = root
        self.sim = SlideSim(A.SCENE)
        self.ik = ToolIK(self.sim)
        self.m, self.d = self.sim.model, self.sim.data
        self.ik.on_step = self.step_and_sync          # IK 内部推进时也实时刷新

        self.viewer = mj_viewer.launch_passive(self.m, self.d)
        # 初始机位：对准方块、能看到整条手臂（之后鼠标随便转）
        c0 = A.cube_pos(self.sim)
        self.viewer.cam.lookat[:] = [c0[0], c0[1], 0.09]
        self.viewer.cam.distance = 0.55
        self.viewer.cam.azimuth = 45
        self.viewer.cam.elevation = -18

        self.slot = [None]        # slot[0] = 保持器（序列里创建，主循环驱动）
        self.slide_keep = None
        self.seq = None
        self.cur = None            # (arm, slide, frames_left)
        self.paused = False
        self.state = "就绪"
        self.writer = None
        if record:
            self.writer = A.cv2_writer(record, 30, (640, 480))
            self.rec_renderer = mujoco.Renderer(self.m, height=480, width=640)

        self.reset_sim()
        self.build_ui(hold_default)

    # ---------------- 界面 ----------------
    def build_ui(self, hold_default):
        r = self.root
        r.title("SO-101 自动抓取")
        # 贴在屏幕右侧（按实际分辨率算，换小屏也不会跑出屏幕）
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        r.geometry(f"250x330+{max(0, sw - 280)}+80")
        r.configure(bg="#20242b")
        r.attributes("-topmost", True)

        def label(txt, size=11, fg="#e8eaed", bg="#20242b", pady=2):
            lb = tk.Label(r, text=txt, font=("Microsoft YaHei UI", size),
                          fg=fg, bg=bg, pady=pady)
            lb.pack(fill="x", padx=12)
            return lb

        label("SO-101 自动抓取", 13, "#ffd54f", pady=8)

        self.hold_var = tk.BooleanVar(value=hold_default)
        tk.Checkbutton(r, text="保持夹持（吸盘）", variable=self.hold_var,
                       font=("Microsoft YaHei UI", 10), fg="#e8eaed", bg="#20242b",
                       selectcolor="#2c323c", activebackground="#20242b",
                       activeforeground="#ffffff", anchor="w"
                       ).pack(fill="x", padx=12, pady=(0, 6))

        self.btn_grasp = tk.Button(r, text="▶  自动抓取", font=("Microsoft YaHei UI", 12, "bold"),
                                   bg="#2e7d32", fg="white", activebackground="#388e3c",
                                   activeforeground="white", relief="flat", height=2,
                                   command=self.start_grasp)
        self.btn_grasp.pack(fill="x", padx=12, pady=4)

        row = tk.Frame(r, bg="#20242b")
        row.pack(fill="x", padx=12, pady=4)
        self.btn_pause = tk.Button(row, text="⏸ 暂停", font=("Microsoft YaHei UI", 10),
                                   bg="#37474f", fg="white", relief="flat",
                                   command=self.toggle_pause)
        self.btn_pause.pack(side="left", expand=True, fill="x", padx=(0, 4))
        tk.Button(row, text="⟲ 复位", font=("Microsoft YaHei UI", 10),
                  bg="#37474f", fg="white", relief="flat", command=self.reset_sim
                  ).pack(side="left", expand=True, fill="x", padx=(4, 0))

        label("", 6)
        self.lbl_state = label("状态：就绪", 10, "#9ccc65", pady=1)
        self.lbl_info = label("", 9, "#b0bec5", pady=1)
        self.lbl_hint = label("鼠标在 3D 窗口里可转视角", 8, "#78909c", pady=6)

        r.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(15, self.tick)

    # ---------------- 物理推进 ----------------
    def step_and_sync(self):
        h = self.slot[0]
        if h is not None and h.on:
            h.update()
        mujoco.mj_step(self.m, self.d)
        if self.viewer.is_running():
            self.viewer.sync()
        self.record_frame()

    def record_frame(self):
        if self.writer is None:
            return
        c = A.cube_pos(self.sim)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [c[0], c[1], 0.04]
        cam.distance = 0.40
        cam.azimuth = 40
        cam.elevation = -16
        self.rec_renderer.update_scene(self.d, camera=cam)
        img = self.rec_renderer.render()[:, :, ::-1].copy()
        import cv2
        cnt, f = A.pad_contacts(self.sim)
        for i, t in enumerate((self.state,
                               f"gap {A.pad_gap(self.sim)*1000:.1f}mm  "
                               f"cube z {c[2]*1000:.0f}mm  contact {cnt['gripper']}/{cnt['moving_jaw_so101_v1']}")):
            y = 26 + i * 24
            cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        self.writer.write(img)

    # ---------------- 复位 ----------------
    def reset_sim(self):
        self.seq = None
        self.cur = None
        if self.slot[0] is not None:
            self.slot[0].release()      # 恢复板-块碰撞，否则复位后板子会穿过方块
        self.slot[0] = None
        self.sim.reset(A.ARM0, OPEN, A.grasp_target().tolist(), cube_quat=A.CUBE_Q.tolist())
        for _ in range(80):
            self.sim.cmd(A.ARM0, OPEN)
            self.step_and_sync()
        self.state = "就绪"
        if hasattr(self, "lbl_state"):
            self.lbl_state.config(text="状态：就绪")

    # ---------------- 动作序列 ----------------
    def start_grasp(self):
        if self.seq is not None:
            return
        self.state = "开始"
        self.seq = self.sequence()
        self.cur = None

    def sequence(self):
        self._seq = grasp_sequence(self.sim, self.ik, self.hold_var.get(),
                                   lambda t: setattr(self, "state", t), self.slot)
        return self._seq

    # ---------------- 主循环 ----------------
    def tick(self):
        if not self.viewer.is_running():
            self.on_close()
            return
        if not self.paused:
            if self.seq is not None:
                if self.cur is None or self.cur[2] <= 0:
                    if self.cur is not None and self.cur[2] <= 0:
                        self.cur = None
                    try:
                        self.cur = list(next(self.seq))
                    except StopIteration:
                        self.seq = None
                        self.cur = None
                if self.cur is not None:
                    self.cur[2] -= 1
                    self.sim.cmd(self.cur[0], self.cur[1])
                    self.step_and_sync()
        self.refresh_labels()
        self.root.after(15, self.tick)

    def refresh_labels(self):
        c = A.cube_pos(self.sim)
        cnt, _ = A.pad_contacts(self.sim)
        self.lbl_state.config(text=f"状态：{self.state}")
        self.lbl_info.config(
            text=f"板缝 {A.pad_gap(self.sim)*1000:.1f}mm   方块 {c[2]*1000:.0f}mm\n"
                 f"接触 左{cnt['gripper']} 右{cnt['moving_jaw_so101_v1']}")

    def toggle_pause(self):
        self.paused = not self.paused
        self.btn_pause.config(text="▶ 继续" if self.paused else "⏸ 暂停")

    def on_close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        try:
            self.viewer.close()
        except Exception:
            pass
        self.root.destroy()


def headless(hold_enabled=True):
    """无窗口跑一遍，验证序列本身没问题。"""
    sim = SlideSim(A.SCENE)
    ik = ToolIK(sim)
    slot = [None]
    sim.reset(A.ARM0, OPEN, A.CUBE0.tolist(), cube_quat=A.CUBE_Q.tolist())
    for _ in range(80):
        sim.cmd(A.ARM0, OPEN)
        mujoco.mj_step(sim.model, sim.data)
    z0 = A.cube_pos(sim)[2]
    state = {"t": ""}
    for arm, slide, n in grasp_sequence(sim, ik, hold_enabled,
                                        lambda t: state.__setitem__("t", t), slot):
        for _ in range(n):
            if slot[0] is not None and slot[0].on:
                slot[0].update()
            sim.cmd(arm, slide)
            mujoco.mj_step(sim.model, sim.data)
        if state["t"] and state["t"] != getattr(headless, "_last", ""):
            headless._last = state["t"]
            cnt, f = A.pad_contacts(sim)
            print(f"  [{state['t']}] 板缝 {A.pad_gap(sim)*1000:.1f}mm  "
                  f"方块 z {A.cube_pos(sim)[2]*1000:.0f}mm  接触 {cnt['gripper']}/"
                  f"{cnt['moving_jaw_so101_v1']}  {f:.1f}N")
    dz = (A.cube_pos(sim)[2] - z0) * 1000
    print(f"结果: 抬升 {dz:+.0f}mm  " + ("✓" if dz > 50 else "✗"))
    return dz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-off", action="store_true", help="默认不勾选保持夹持")
    ap.add_argument("--record", default=None, help="录制到 mp4")
    ap.add_argument("--auto", action="store_true", help="启动后自动跑一次")
    ap.add_argument("--headless", action="store_true", help="不开窗口，只跑一遍看结果（自检）")
    a = ap.parse_args()

    if a.headless:
        headless(hold_enabled=not a.hold_off)
        return

    root = tk.Tk()
    app = Panel(root, hold_default=not a.hold_off, record=a.record)
    if a.auto:
        root.after(600, app.start_grasp)
    root.mainloop()


if __name__ == "__main__":
    main()
