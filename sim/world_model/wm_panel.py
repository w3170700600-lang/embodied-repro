# -*- coding: utf-8 -*-
"""分类搬取 · 世界模型可视化面板：直接看"落盒预演 vs 真值"能做到什么程度。

左：MuJoCo 3D 场景；右：俯视图（黑=真值轨迹，橙=世界模型预演，方块=盒子）。

三种跑法：
    D:/mujoco-env/Scripts/python.exe world_model/wm_panel.py            # 开窗口
    D:/mujoco-env/Scripts/python.exe world_model/wm_panel.py --selftest # 无窗口自检+出图
"""
import argparse
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for d in (ROOT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

import auto_grasp_flat as A
from grasp_slide import SlideSim
from wm_model import WorldModel, CUBE_P
from wm_sort_check import (BIN_HALF, BIN_X, BIN_Y, COLORS, SCENE,
                           bin_of, dof_ids, read_state, set_block)

MODEL = os.path.join(HERE, "model_sort.npz")
STEPS = 30
XMIN, XMAX = 0.10, 0.35
YMIN, YMAX = -0.29, -0.04

# (名称, 颜色, 来源盒, 初速 m/s, 期望)
CASES = [
    ("红块 → 红盒上方", "red", "red", 0.0, "red"),
    ("红块 → 绿盒上方", "red", "green", 0.0, "green"),
    ("红块 → 蓝盒上方", "red", "blue", 0.0, "blue"),
    ("红块留在桌上", "red", None, 0.0, "table"),
    ("红盒上方 + 0.3m/s 初速", "red", "red", 0.30, "?"),
]


def to_px(x, y, W, H, pad=28):
    px = pad + (x - XMIN) / (XMAX - XMIN) * (W - 2 * pad)
    py = pad + (YMAX - y) / (YMAX - YMIN) * (H - 2 * pad)
    return px, py


def run_case(sim, wm, dofs, color, src_bin, speed):
    """摆位 → 真值 30 步 + 预演 30 步。返回轨迹与判盒。"""
    sim.reset(A.ARM0, 0.018)
    if src_bin is None:
        xyz = [0.220, -0.100, 0.017]
        vel = (0.0, 0.0)
    else:
        xyz = [BIN_X[src_bin], BIN_Y, 0.050]
        vel = (speed, 0.0)
    set_block(sim, color, xyz, vel)
    s0 = read_state(sim, dofs, color)

    acts = np.zeros((STEPS, 6), np.float32)
    acts[:, :5] = s0[:5]
    acts[:, 5] = np.linspace(s0[10], 0.032, STEPS)

    pred = wm.rollout(s0, acts)

    truth = [s0]
    for i in range(STEPS):
        sim.cmd(acts[i, :5], float(acts[i, 5]))
        sim.step()
        truth.append(read_state(sim, dofs, color))
    truth = np.asarray(truth)

    p_pred = pred[-1, CUBE_P]
    p_true = truth[-1, CUBE_P]
    return {
        "pred_traj": pred[:, CUBE_P][:, :2],
        "true_traj": truth[:, CUBE_P][:, :2],
        "pred_bin": bin_of(p_pred),
        "true_bin": bin_of(p_true),
        "err_mm": float(np.linalg.norm(p_pred[:2] - p_true[:2])) * 1000,
        "start": np.array(xyz, float),
    }


# ---------------- 无窗口自检 ----------------
def selftest():
    from PIL import Image, ImageDraw, ImageFont

    def font(size):
        for f in (r"C://Windows//Fonts//msyh.ttc", r"C://Windows//Fonts//simhei.ttf"):
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                continue
        return ImageFont.load_default()

    sim = SlideSim(SCENE)
    dofs = dof_ids(sim)
    wm = WorldModel(MODEL)
    print("用例                        期望    预演    真值     XY误差")
    ok_p = ok_t = 0
    last = None
    for name, color, src, spd, expect in CASES:
        r = run_case(sim, wm, dofs, color, src, spd)
        ok_p += (r["pred_bin"] == expect)
        ok_t += (r["true_bin"] == expect)
        last = r
        print("%-26s %5s  %6s  %6s  %6.1f mm" %
              (name, expect, r["pred_bin"], r["true_bin"], r["err_mm"]), flush=True)

    n = len(CASES)
    print("\n预演判对 %d/%d   真值判对 %d/%d" % (ok_p, n, ok_t, n))

    # 俯视图
    W, H = 520, 360
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f12, f14 = font(12), font(14)
    for c in COLORS:
        x0, y0 = to_px(BIN_X[c] - BIN_HALF, BIN_Y + BIN_HALF, W, H)
        x1, y1 = to_px(BIN_X[c] + BIN_HALF, BIN_Y - BIN_HALF, W, H)
        d.rectangle([x0, y0, x1, y1], outline=(120, 120, 120), width=2)
        d.text(((x0 + x1) / 2 - 10, y1 + 4), c, font=f12, fill=(110, 110, 110))
    if last:
        d.line([to_px(x, y, W, H) for x, y in last["true_traj"]], fill=(40, 40, 40), width=3)
        d.line([to_px(x, y, W, H) for x, y in last["pred_traj"]], fill=(230, 120, 20), width=2)
    d.text((20, 12), "俯视图：黑=真值  橙=世界模型预演", font=f14, fill=(30, 30, 30))
    out = os.path.join(HERE, "wm_sort_panel.png")
    img.save(out)
    print("俯视图 -> %s" % out)

    # 3D 截图
    try:
        ren = mujoco.Renderer(sim.model, 360, 480)
        ren.update_scene(sim.data, camera="front")
        rgb = ren.render()
        Image.fromarray(rgb).save(os.path.join(HERE, "wm_sort_scene.png"))
        print("3D 截图 -> wm_sort_scene.png")
        ren.close()
    except Exception as e:
        print("3D 截图失败:", e)


# ---------------- GUI ----------------
def gui():
    import tkinter as tk
    from PIL import Image, ImageTk

    sim = SlideSim(SCENE)
    dofs = dof_ids(sim)
    wm = WorldModel(MODEL)
    ren = mujoco.Renderer(sim.model, 345, 460)

    root = tk.Tk()
    root.title("分类搬取 · 世界模型预演面板")
    root.geometry("1060x760")
    root.configure(bg="#f4f4f2")
    FONT = ("Microsoft YaHei", 10)
    st = {"fast": False, "idx": 0, "anim": None}

    tk.Label(root, text="MuJoCo 场景", font=("Microsoft YaHei", 11),
             bg="#f4f4f2").place(x=12, y=6)
    tk.Label(root, text="注意：方块由程序摆位，机械臂不参与搬运（抓取未打通）",
             font=("Microsoft YaHei", 9), bg="#f4f4f2", fg="#c0504d").place(x=12, y=28)
    lbl3d = tk.Label(root, bg="#111")
    lbl3d.place(x=12, y=52, width=460, height=345)

    tk.Label(root, text="俯视图（黑=真值  橙=预演）", font=("Microsoft YaHei", 11),
             bg="#f4f4f2").place(x=500, y=6)
    canvas = tk.Canvas(root, width=520, height=330, bg="white", highlightthickness=1,
                       highlightbackground="#ccc")
    canvas.place(x=500, y=32)

    info = tk.Label(root, text="点「预演当前用例」开始", font=FONT, bg="#f4f4f2",
                    justify="left", anchor="nw", wraplength=520)
    info.place(x=500, y=378)

    def render3d():
        ren.update_scene(sim.data, camera="front")
        img = Image.fromarray(ren.render()).resize((460, 345))
        photo = ImageTk.PhotoImage(img)
        lbl3d.configure(image=photo)
        lbl3d.image = photo

    def draw_bins():
        canvas.delete("all")
        W, H = 520, 330
        for c in COLORS:
            x0, y0 = to_px(BIN_X[c] - BIN_HALF, BIN_Y + BIN_HALF, W, H)
            x1, y1 = to_px(BIN_X[c] + BIN_HALF, BIN_Y - BIN_HALF, W, H)
            canvas.create_rectangle(x0, y0, x1, y1, outline="#999", width=2)
            canvas.create_text((x0 + x1) / 2, y1 + 12, text=c, fill="#777", font=FONT)

    def draw_progress(a):
        W, H = 520, 330
        draw_bins()
        canvas.create_line([to_px(x, y, W, H) for x, y in a["pred"][:, CUBE_P][:, :2]],
                           fill="#f0a860", width=2)
        if len(a["truth"]) >= 2:
            canvas.create_line([to_px(x, y, W, H) for x, y in np.asarray(a["truth"])[:, CUBE_P][:, :2]],
                               fill="#222", width=3)
        cur = a["truth"][-1][CUBE_P]
        cx, cy = to_px(cur[0], cur[1], W, H)
        canvas.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill="#e07814", outline="")

    def start_anim():
        if st["anim"] is not None:
            return
        name, color, src, spd, expect = CASES[st["idx"]]
        spd = 0.30 if st["fast"] else spd
        sim.reset(A.ARM0, 0.018)
        if src is None:
            xyz, vel = [0.220, -0.100, 0.017], (0.0, 0.0)
        else:
            xyz, vel = [BIN_X[src], BIN_Y, 0.050], (spd, 0.0)
        set_block(sim, color, xyz, vel)
        s0 = read_state(sim, dofs, color)
        acts = np.zeros((STEPS, 6), np.float32)
        acts[:, :5] = s0[:5]
        acts[:, 5] = np.linspace(s0[10], 0.032, STEPS)
        pred = wm.rollout(s0, acts)
        st["anim"] = {"acts": acts, "i": 0, "truth": [s0], "pred": pred,
                      "case": (name, expect, color)}
        info.configure(text="正在下落…（%s）" % name)
        draw_progress(st["anim"])
        render3d()
        root.after(250, anim_tick)

    def anim_tick():
        a = st["anim"]
        if a is None:
            return
        i = a["i"]
        if i < STEPS:
            sim.cmd(a["acts"][i, :5], float(a["acts"][i, 5]))
            sim.step()
            a["truth"].append(read_state(sim, dofs, a["case"][2]))
            a["i"] = i + 1
            draw_progress(a)
            render3d()
            root.after(45, anim_tick)
            return
        # 结束：给出判定
        name, expect, color = a["case"]
        p_pred = a["pred"][-1, CUBE_P]
        p_true = a["truth"][-1][CUBE_P]
        d_pred, d_true = bin_of(p_pred), bin_of(p_true)
        err = float(np.linalg.norm(p_pred[:2] - p_true[:2])) * 1000
        mark = "命中" if d_pred == d_true else "不一致"
        info.configure(text="用例：%s（期望 %s）\n预演判盒：%s    真值判盒：%s    %s\nXY 误差：%.1f mm" %
                            (name, expect, d_pred, d_true, mark, err))
        st["anim"] = None
        st["idx"] = (st["idx"] + 1) % len(CASES)

    def do_all():
        ok = 0
        lines = []
        for name, color, src, spd, expect in CASES:
            r = run_case(sim, wm, dofs, color, src, spd)
            ok += (r["pred_bin"] == expect)
            lines.append("%-24s 预演 %-5s 真值 %-5s %5.1fmm" %
                         (name, r["pred_bin"], r["true_bin"], r["err_mm"]))
        canvas.delete("all")
        draw_bins()
        canvas.create_line([to_px(x, y, 520, 330) for x, y in r["true_traj"]],
                           fill="#222", width=3)
        canvas.create_line([to_px(x, y, 520, 330) for x, y in r["pred_traj"]],
                           fill="#f0a860", width=2)
        render3d()
        info.configure(text="跑完全部 %d 例\n%s\n\n预演判对 %d/%d" %
                            (len(CASES), "\n".join(lines), ok, len(CASES)))

    def do_reset():
        st["anim"] = None
        sim.reset(A.ARM0, 0.018)
        canvas.delete("all")
        draw_bins()
        render3d()
        info.configure(text="已复位。点「预演当前用例」看方块下落（逐帧动画）。")

    tk.Checkbutton(root, text="加 0.3m/s 初速（检验惯性，会失手）", variable=tk.BooleanVar(),
                   font=FONT, bg="#f4f4f2",
                   command=lambda: st.__setitem__("fast", not st["fast"])).place(x=500, y=500)

    tk.Button(root, text="▶  预演当前用例", font=("Microsoft YaHei", 11), width=18,
              command=start_anim).place(x=500, y=534)
    tk.Button(root, text="⏩  跑全部 5 例", font=("Microsoft YaHei", 11), width=18,
              command=do_all).place(x=700, y=534)
    tk.Button(root, text="⟲  复位", font=("Microsoft YaHei", 11), width=10,
              command=do_reset).place(x=900, y=534)

    tk.Label(root, text="动画 30 帧 ≈ 1 秒（仿真 30Hz，实时速度）。",
             font=("Microsoft YaHei", 9), bg="#f4f4f2", fg="#888").place(x=500, y=572)

    do_reset()
    root.mainloop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        gui()
