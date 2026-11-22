# -*- coding: utf-8 -*-
"""成果展示视频：推-滑-追抓任务上「开环预测」与「短 horizon 重规划」的并排对比。

左边：撞击瞬间看一眼，开环预测 0.6s 后的落点（最早的做法，偏 14.6mm 抓空）。
右边：抓取前 100ms 再看一眼，只预测 0.1s（TD-MPC2 的做法，误差 0，抓住）。

画面上：
  绿圈 + 绿色轨迹  方块真实位置与走过的路径
  黄圈/红圈        该进程预测的落点
  白色连线         预测点与真实位置的偏差（这就是失败的直接原因）

输出 1280×692：标题卡 + 并排动作 + 结论卡。

用法：
  D:/mujoco-env/Scripts/python.exe make_showcase.py
"""
import argparse
import os

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = "so101/scene_stack.xml"
CAM = "show"
DT = 1.0 / 500
W = 640
BAR = 56
FONT = "C:/Windows/Fonts/simhei.ttf"
CASE = (0.265, -0.115)          # 这个位置滑行 56mm，开环偏 14.6mm
FPS = 30


def cjk(text, size):
    return ImageFont.truetype(FONT, size)


def draw_cn(img, xy, text, size=22, color=(255, 255, 255)):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(xy, text, font=cjk(text, size), fill=color[::-1])
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def proj_factory(m, d):
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, CAM)
    mujoco.mj_forward(m, d)
    P = d.cam_xpos[cid].copy()
    R = d.cam_xmat[cid].reshape(3, 3).copy()
    f = 0.5 * W / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)

    def proj(p):
        v = R.T @ (np.asarray(p, float) - P)
        z = -v[2]
        if z <= 1e-3:
            return None
        return int(round(W / 2 + f * v[0] / z)), int(round(W / 2 - f * v[1] / z))

    return proj


def top_panel(img, blocks, pred, truth, mode):
    """右下角俯视小窗：俯视看方块与预测点的相对位置。

    为什么要这个：主画面在抓取时夹爪会把方块和标记全挡住，
    而整段视频要说的就是「预测点偏了 14mm」这件事 —— 必须有个不被遮挡的视角。
    纯几何绘制（世界坐标直接换算像素），不二次渲染，快且清晰。
    范围取 140×140mm，覆盖三块方块的初始位置与滑行范围。
    """
    S = 222
    x0, y0 = W - S - 8, W - S - 46
    panel = np.full((S, S, 3), 32, np.uint8)
    # 范围要盖住「被动过的」位置：下探时爪指会把旁边的绿块推到 y≈-0.05，
    # 目标红块自己也会被推移 50mm，所以不能只按初始摆放定范围。
    X0, X1, Y0, Y1 = 0.190, 0.380, -0.215, -0.025

    def wp(p):
        return (int((p[0] - X0) / (X1 - X0) * (S - 1)),
                int((Y1 - p[1]) / (Y1 - Y0) * (S - 1)))

    # 三块方块在俯视里离得很近（红 y=-0.115、绿 y=-0.10），实心填充会互相盖住，
    # 所以先全部半透明填充，再各自描边 —— 重叠区域也能看出是两块。
    quads = [(wp(p), col, tag) for p, col, tag in blocks]
    ov = panel.copy()
    for q, col, tag in quads:
        cv2.rectangle(ov, (q[0] - 17, q[1] - 17), (q[0] + 17, q[1] + 17), col, -1)
    cv2.addWeighted(ov, 0.45, panel, 0.55, 0, panel)
    for q, col, tag in quads:
        cv2.rectangle(panel, (q[0] - 17, q[1] - 17), (q[0] + 17, q[1] + 17), col, 2)
        cv2.putText(panel, tag, (q[0] - 5, q[1] + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (245, 245, 245), 1, cv2.LINE_AA)

    g = wp(truth)
    cv2.circle(panel, g, 6, (60, 240, 60), 2, cv2.LINE_AA)
    if pred is not None:
        pc = (50, 210, 255) if mode == "open" else (60, 60, 255)
        q = wp(pred)
        cv2.drawMarker(panel, q, pc, cv2.MARKER_TILTED_CROSS, 16, 2)
        dv = int(np.hypot(q[0] - g[0], q[1] - g[1]))
        if dv > 4:
            cv2.line(panel, q, g, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.rectangle(panel, (0, 0), (S - 1, S - 1), (120, 120, 120), 1)
    panel = draw_cn(panel, (8, S - 22), "俯视  ○真实位置  ×预测落点", 13, (200, 200, 200))
    img[y0:y0 + S, x0:x0 + S] = panel
    return img


def record(mode, delay, stride_push=8, stride_grab=14):
    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = DT
    ren = mujoco.Renderer(m, W, W)
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")]

    x0, y0 = CASE
    mujoco.mj_resetData(m, d)
    d.qpos[qadr:qadr + 3] = [x0, y0, CUBE_HALF]
    d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
    r.set_arm(np.zeros(5))
    d.qpos[r.qa["gripper"]] = SD.SHUT
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    proj = proj_factory(m, d)

    frames, hist = [], []
    st = {"pred": None, "stage": "推近", "step": 0, "stride": stride_push, "err": 0.0,
          "note": ""}

    def snapshot():
        truth = d.qpos[qadr:qadr + 3].copy()
        hist.append(truth[:2].copy())
        if st["step"] % st["stride"] != 0:
            return
        ren.update_scene(d, camera=CAM)
        img = cv2.cvtColor(ren.render().copy(), cv2.COLOR_RGB2BGR)

        for k in range(1, len(hist)):
            a = proj([hist[k - 1][0], hist[k - 1][1], CUBE_HALF])
            b = proj([hist[k][0], hist[k][1], CUBE_HALF])
            if a and b:
                cv2.line(img, a, b, (110, 240, 110), 1, cv2.LINE_AA)

        gt = proj(truth)
        if gt:
            cv2.circle(img, gt, 9, (70, 220, 70), 2, cv2.LINE_AA)

        pred = st["pred"]
        if pred is not None:
            col = (50, 210, 255) if mode == "open" else (60, 60, 255)
            pp = proj([pred[0], pred[1], CUBE_HALF])
            if pp:
                cv2.circle(img, pp, 11, col, 2, cv2.LINE_AA)
            if pp and gt:
                err = float(np.hypot(*(pred[:2] - truth[:2])) * 1000)
                st["err"] = err
                if err > 2.0:
                    cv2.line(img, pp, gt, (255, 255, 255), 1, cv2.LINE_AA)
                    mid = ((pp[0] + gt[0]) // 2 + 8, (pp[1] + gt[1]) // 2)
                    cv2.putText(img, "%.0fmm" % err, mid, cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (255, 255, 255), 1, cv2.LINE_AA)

        blocks = []
        for nm, col, tag in (("blue", (230, 110, 60), "B"), ("green", (70, 200, 70), "G"),
                             ("red", (60, 60, 230), "R")):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % nm)
            if bid < 0:
                continue
            ad = m.jnt_qposadr[bid]
            blocks.append((d.qpos[ad:ad + 2].copy(), col, tag))
        img = top_panel(img, blocks, pred, truth, mode)

        cv2.rectangle(img, (0, 0), (W, BAR), (26, 26, 26), -1)
        title = "开环：撞击瞬间看一眼，预测 0.6s 后落点" if mode == "open" \
            else "重规划：抓取前 100ms 再看一眼，只预测 0.1s"
        img = draw_cn(img, (12, 5), title, 19)
        img = draw_cn(img, (12, 31), "[%s] %s" % (st["stage"], st["note"]), 17,
                      (165, 205, 165))

        cv2.rectangle(img, (0, W - 44), (W, W), (26, 26, 26), -1)
        if pred is None:
            img = draw_cn(img, (12, W - 38), "尚未预测落点", 20, (150, 150, 150))
        else:
            e = st["err"]
            img = draw_cn(img, (12, W - 38), "落点误差 %5.1f mm" % e, 20,
                          (120, 255, 120) if e < 2 else (80, 220, 255))
        frames.append(img)

    def tick(stride=None, note=""):
        if stride:
            st["stride"] = stride
        st["note"] = note
        snapshot()
        st["step"] += 1

    def solve(xy, z, theta=SD.SHUT):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = theta
        mujoco.mj_forward(m, d)
        return r.ik_site(np.array([xy[0], xy[1], z]), theta=theta)

    back = solve((x0, y0 - 0.060), CUBE_HALF + 0.055)
    low = solve((x0, y0 - 0.060), CUBE_HALF)
    hit = solve((x0, y0 - 0.012), CUBE_HALF)
    away = solve((x0, y0 - 0.060), CUBE_HALF + 0.110)

    st["stage"] = "推近"
    cur = r.arm_deg()
    for p1, n in ((back, 300), (low, 240), (hit, 55)):
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(cur[j] + (p1[j] - cur[j]) * t)
            d.ctrl[cj["gripper"]] = SD.SHUT
            mujoco.mj_step(m, d)
            tick(stride=stride_push)
        cur = p1.copy()

    st["stage"] = "滑行"
    if mode == "open":
        st["pred"] = d.qpos[qadr:qadr + 3].copy()
        st["note"] = "落点已锁定，之后不再更新"
    else:
        st["note"] = "接近到位前不做猜测"

    cur = r.arm_deg()
    n_wait = int(round(0.6 / DT))
    obs_step = 0 if mode == "open" else max(0, n_wait - int(round(delay / DT)))
    for k in range(n_wait):
        if k < 200:
            t = SD.ease((k + 1) / 200)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(cur[j] + (away[j] - cur[j]) * t)
        d.ctrl[cj["gripper"]] = SD.SHUT
        mujoco.mj_step(m, d)
        if k == obs_step and mode == "close":
            st["pred"] = d.qpos[qadr:qadr + 3].copy()
            st["note"] = "重新观测，按最新位置下手"
        tick(stride=stride_push)

    pred_final = st["pred"].copy()
    truth_final = d.qpos[qadr:qadr + 3].copy()
    err = float(np.hypot(*(pred_final[:2] - truth_final[:2])) * 1000)

    st["stage"] = "抓取"
    st["note"] = "按预测点下探"
    tg = np.array([pred_final[0], pred_final[1], CUBE_HALF])
    above = solve((tg[0], tg[1]), CUBE_HALF + 0.085, SD.OPEN)
    grasp = solve((tg[0], tg[1]), CUBE_HALF - 0.004, SD.OPEN)
    lift = solve((tg[0], tg[1]), CUBE_HALF + 0.115)
    for p0, p1, n, g0, g1 in ((r.arm_deg(), above, 300, SD.OPEN, SD.OPEN),
                              (above, above, 150, SD.OPEN, SD.OPEN),
                              (above, grasp, 420, SD.OPEN, SD.OPEN),
                              (grasp, grasp, 200, SD.OPEN, SD.OPEN),
                              (grasp, grasp, 420, SD.OPEN, SD.SHUT),
                              (grasp, lift, 380, SD.SHUT, SD.SHUT)):
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
            tick(stride=stride_grab)

    ok = bool(d.qpos[qadr + 2] > CUBE_HALF + 0.02)
    st["stage"] = "完成"
    st["note"] = "夹住并提起" if ok else "抓空，方块留在桌上"
    for _ in range(30):
        tick(stride=1)
    ren.close()
    return frames, err, ok


def card(lines, w=W * 2, h=BAR + W):
    img = np.full((h, w, 3), 18, np.uint8)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    y = 96
    for text, size, color in lines:
        dr.text((150, y), text, font=cjk(text, size), fill=color)
        y += int(size * 1.6)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def outro_card():
    img = np.full((BAR + W, W * 2, 3), 18, np.uint8)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text((70, 56), "结论", font=cjk("结论", 42), fill=(235, 235, 235))
    dr.text((70, 130), "同一初始条件、同一物理引擎，唯一变量是「最后一次观测到抓取之间隔多久」",
            font=cjk("x", 23), fill=(170, 190, 210))

    rows = [("", "落点误差", "结果"),
            ("开环（horizon 0.6s）", "14.6 mm", "抓空"),
            ("重规划（horizon 0.1s）", "0.0 mm", "抓住")]
    y = 196
    for i, (c1, c2, c3) in enumerate(rows):
        col = (235, 235, 235) if i == 0 else ((80, 200, 255) if i == 1 else (120, 255, 120))
        dr.text((70, y), c1, font=cjk(c1, 25), fill=col)
        dr.text((470, y), c2, font=cjk(c2, 25), fill=col)
        dr.text((690, y), c3, font=cjk(c3, 25), fill=col)
        y += 44

    dr.line((70, y + 6, 800, y + 6), fill=(70, 70, 70), width=2)
    y += 30
    for text, col in (
            ("5 个撞击位置统计：开环 2/5  →  重规划 4/5", (200, 210, 230)),
            ("闭环之后，零阶保持与世界模型误差同为 0.0mm", (255, 200, 120)),
            ("—— 修正了用法，也就不再需要模型", (255, 200, 120))):
        dr.text((70, y), text, font=cjk(text, 25), fill=col)
        y += 42
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/成果展示_世界模型对比.mp4")
    a = ap.parse_args()

    print("录制开环进程…", flush=True)
    fl, err_l, ok_l = record("open", 0.0)
    print("  误差 %.1fmm 抓取%s (%d 帧)" % (err_l, "成功" if ok_l else "失败", len(fl)), flush=True)
    print("录制闭环进程…", flush=True)
    fr, err_r, ok_r = record("close", 0.10)
    print("  误差 %.1fmm 抓取%s (%d 帧)" % (err_r, "成功" if ok_r else "失败", len(fr)), flush=True)

    intro = [
        ("世界模型用在哪里才有用？", 44, (235, 235, 235)),
        ("", 8, (0, 0, 0)),
        ("任务：夹爪撞击方块 → 方块滑行 → 预测落点 → 追上去抓", 26, (170, 190, 210)),
        ("难点：机械臂退开再接近要 0.6 秒，方块滑行只有 0.3 秒", 26, (170, 190, 210)),
        ("", 8, (0, 0, 0)),
        ("左：开环（看一眼就推 0.6 秒）        右：重规划（抓前 100ms 再看一眼）", 25,
         (120, 200, 255)),
        ("", 10, (0, 0, 0)),
        ("两个画面是两次独立仿真：同样的初始位置、同样的物理引擎，唯一区别是最后一次观测的时刻",
         21, (120, 130, 140)),
        ("右下角俯视小窗：○ 是方块真实位置，× 是这一侧预测的落点", 21, (120, 130, 140)),
    ]
    outro = "OUTRO"

    seq = [card(intro)] * (FPS * 4)
    n = min(len(fl), len(fr))
    for i in range(n):
        L, R = fl[i].copy(), fr[i].copy()
        bar = np.full((BAR, W * 2, 3), 18, np.uint8)
        bar = draw_cn(bar, (W - 210, 14), "同一初始条件 · 同一物理引擎 · 唯一变量是观测时刻",
                      22, (190, 190, 190))
        seq.append(np.vstack([bar, np.hstack([L, R])]))
    seq += [outro_card()] * (FPS * 6)

    raw = a.out.replace(".mp4", "_raw.avi")
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W * 2, BAR + W))
    for f in seq:
        vw.write(f)
    vw.release()
    os.system('D:/tools/ffmpeg/bin/ffmpeg.exe -y -loglevel error -i "%s" '
              '-c:v libx264 -crf 20 -pix_fmt yuv420p "%s"' % (raw, a.out))
    os.remove(raw)
    print("done -> %s  (%.1fs)" % (a.out, len(seq) / FPS), flush=True)


if __name__ == "__main__":
    main()
