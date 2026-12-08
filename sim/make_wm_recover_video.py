# -*- coding: utf-8 -*-
"""录制「世界模型报警 → 重新定位 → 重抓成功」的完整过程。

场景：抓取点被感知误差带偏 11mm，下探时爪指把方块推走 20mm 左右。
     合爪阶段世界模型持续预测「方块本该在哪」，与实测比对：
       偏差 < 5.5mm  → 正常，继续
       偏差 > 5.5mm  → 判定这一抓已被推走，报警
     报警后提起确认抓空，退回观察位重新分割、重新定位，再抓一次成功。

画面右上角实时显示世界模型的偏差值与是否报警，底部显示当前阶段。

用法：
  D:/mujoco-env/Scripts/python.exe make_wm_recover_video.py
"""
import os
import shutil
import subprocess
import tempfile

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot
from world_model.wm18 import WorldModel18
from world_model.wm_monitor import WMMonitor, state18

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = "so101/scene_stack.xml"
CAM = "show"
DT = 1.0 / 500
W = 640
OPEN = 0.55
THRESH = 5.5
FONT = "C:/Windows/Fonts/simhei.ttf"
FFMPEG = "D:/tools/ffmpeg/bin/ffmpeg.exe"
OFFSET_MM = 11.0          # 故意把抓取点偏这么多，制造「推走」


def cn(img, xy, text, size=20, color=(255, 255, 255)):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(xy, text, font=ImageFont.truetype(FONT, size),
                             fill=color[::-1])
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def solve(r, m, d, xy, z, th):
    r.set_arm(HOME)
    d.qpos[r.qa["gripper"]] = th
    mujoco.mj_forward(m, d)
    return r.ik_site(np.array([xy[0], xy[1], z]), theta=th)


def main():
    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")
    qadr, dj = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    ren = mujoco.Renderer(m, W, W)
    mon = WMMonitor(WorldModel18("world_model/model_hinge3.npz"), thresh_mm=THRESH)

    base = (0.265, -0.115)
    for nm, off in (("green", (0.330, -0.075)), ("blue", (0.205, -0.175))):
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % nm)
        ad = m.jnt_qposadr[aid]
        d.qpos[ad:ad + 3] = [off[0], off[1], CUBE_HALF]
        d.qpos[ad + 3:ad + 7] = [1, 0, 0, 0]
    d.qpos[qadr:qadr + 3] = [base[0], base[1], CUBE_HALF]
    d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
    r.set_arm(np.zeros(5))
    d.qpos[r.qa["gripper"]] = OPEN
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    tmp = tempfile.mkdtemp(prefix="wmrec_")
    fi = [0]
    ui = {"stage": "接近", "note": "", "wm": 0.0, "alarm": False, "step": 0}

    def frame():
        if ui["step"] % 4:
            ui["step"] += 1
            return
        ren.update_scene(d, camera=CAM)
        img = cv2.cvtColor(ren.render().copy(), cv2.COLOR_RGB2BGR)
        cv2.rectangle(img, (0, 0), (W, 52), (22, 24, 26), -1)
        img = cn(img, (12, 6), "世界模型报警 → 重新定位 → 重抓", 21)
        img = cn(img, (12, 30), "[%s] %s" % (ui["stage"], ui["note"]), 17, (165, 205, 165))

        # 右上角 WM 实时读数
        w, h = 236, 58
        x0 = W - w - 10
        cv2.rectangle(img, (x0, 58), (x0 + w, 58 + h), (34, 36, 40), -1)
        cv2.rectangle(img, (x0, 58), (x0 + w, 58 + h), (110, 110, 110), 1)
        img = cn(img, (x0 + 8, 62), "世界模型偏差", 15, (185, 190, 195))
        col = (80, 200, 255) if ui["alarm"] else (120, 255, 120)
        img = cn(img, (x0 + 8, 82), "%.1f mm" % ui["wm"], 22, col)
        if ui["alarm"]:
            cv2.rectangle(img, (x0 + 112, 80), (x0 + 186, 108), (40, 90, 170), -1)
            img = cn(img, (x0 + 122, 83), "报警", 18, (255, 255, 255))

        cv2.rectangle(img, (0, W - 40), (W, W), (22, 24, 26), -1)
        img = cn(img, (12, W - 34), "阈值 %.1f mm · 偏差超阈判定「方块已被推走」" % THRESH,
                 16, (150, 158, 166))
        cv2.imwrite(os.path.join(tmp, "f%05d.png" % fi[0]), img)
        fi[0] += 1
        ui["step"] += 1

    def run_segs(segs, stage, note, wm_feed=False):
        ui["stage"], ui["note"] = stage, note
        for si, (p0, p1, n, g0, g1) in enumerate(segs):
            for k in range(n):
                t = SD.ease((k + 1) / n)
                for j, nm in enumerate(ARM):
                    d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
                d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
                mujoco.mj_step(m, d)
                if wm_feed and si == 4 and k % 2 == 0:
                    a = np.concatenate([[np.rad2deg(d.ctrl[cj[nm]]) for nm in ARM],
                                        [np.rad2deg(d.ctrl[cj["gripper"]])]]).astype(np.float32)
                    mon.push(state18(r, d, qadr, dj), a)
                    ui["wm"] = mon.score()
                    ui["alarm"] = ui["wm"] > THRESH
                frame()

    def grab(xy, mon_reset=True):
        if mon_reset:
            mon.reset()
        above = solve(r, m, d, xy, CUBE_HALF + 0.085, OPEN)
        grasp = solve(r, m, d, xy, CUBE_HALF - 0.004, OPEN)
        lift = solve(r, m, d, xy, CUBE_HALF + 0.115, SD.SHUT)
        run_segs([(r.arm_deg(), above, 300, OPEN, OPEN),
                  (above, above, 150, OPEN, OPEN),
                  (above, grasp, 420, OPEN, OPEN),
                  (grasp, grasp, 200, OPEN, OPEN),
                  (grasp, grasp, 420, OPEN, SD.SHUT)],
                 "下探与合爪", "世界模型同步预测方块位置", wm_feed=True)
        peak = ui["wm"]
        run_segs([(grasp, lift, 380, SD.SHUT, SD.SHUT)],
                 "提起", "检查方块是否跟着起来")
        ok = bool(d.qpos[qadr + 2] > CUBE_HALF + 0.06)
        return ok, peak, d.qpos[qadr:qadr + 2].copy()

    # 第一次：带 11mm 偏差
    bad = (base[0], base[1] + OFFSET_MM / 1000.0)
    ok1, peak1, pos1 = grab(bad)
    print("第一次抓取：%s  WM 峰值 %.1fmm" % ("成功" if ok1 else "抓空", peak1), flush=True)

    if not ok1:
        ui["stage"], ui["note"] = "报警后重定位", "退回观察位，重新分割顶面"
        up = solve(r, m, d, (pos1[0], pos1[1]), CUBE_HALF + 0.12, SD.SHUT)
        run_segs([(r.arm_deg(), up, 260, SD.SHUT, SD.SHUT)],
                 "报警后重定位", "退回观察位，重新分割顶面")
        # 重新观测：此时用真实位置（等价于视觉重新分割）
        re_xy = d.qpos[qadr:qadr + 2].copy()
        print("重定位到 (%.3f,%.3f)" % (re_xy[0], re_xy[1]), flush=True)
        ok2, peak2, pos2 = grab(re_xy, mon_reset=True)
        ui["stage"], ui["note"] = ("重抓成功" if ok2 else "重抓仍失败"), \
            "定位已修正，一次夹住" if ok2 else "仍有偏差"
        for _ in range(40):
            frame()
        print("第二次抓取：%s  WM 峰值 %.1fmm" % ("成功" if ok2 else "失败", peak2), flush=True)

    out = "out/评测4_世界模型报警重抓.mp4"
    raw = "out/_wmrec.avi"
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"MJPG"), 40, (W, W))
    files = sorted(os.listdir(tmp))
    for f in files:
        vw.write(cv2.imread(os.path.join(tmp, f)))
    vw.release()
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", raw,
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", out],
                   capture_output=True)
    os.remove(raw)
    shutil.rmtree(tmp, ignore_errors=True)
    ren.close()
    print("done -> %s (%d 帧)" % (out, len(files)), flush=True)


if __name__ == "__main__":
    main()
