# -*- coding: utf-8 -*-
"""B 方案物理版：三块同场、按颜色选一块、真接触抓取 → 搬进同色盒。

核心函数 run(target, seed, on_frame=None) 只跑物理、返回指标；
加 on_frame 才逐帧渲染出视频（批量评估用 phys_eval.py 调 run 即可）。

跑法：D:/mujoco-env/Scripts/python.exe phys_demo.py --target red
"""
import argparse
import os
import random
import shutil
import subprocess
import tempfile

import cv2
import mujoco
import numpy as np

import demo_multi as DM
from demo_multi import BIN, COLORS, CUBE_HALF, clearance_to, sample_layout
from demo_smooth import FFMPEG, HOME, Robot, ease

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
REST = np.zeros(5)
OPEN, SHUT = 0.90, -0.10     # 下探用半开 82mm（全开 92° 时定爪指面会压在方块顶上）
DT = 1.0 / 500.0
REC_EVERY = 17

# 离盒壁 <5mm 的点不要（爪子会卡在盒壁上）
DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]


def run(target, seed, on_frame=None, render_hw=(480, 640), close_steps=420,
        compensate=True, on_step=None):
    """跑一整条 pick-and-place，返回指标字典。on_frame(img) 用于渲染。"""
    rng = random.Random(seed)
    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}
    cg = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_%s_geom" % c) for c in COLORS}

    # ---- 布局：多试几组，挑抓取位净空最大的 ----
    best = None
    for _ in range(8):
        assign = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))
        mujoco.mj_resetData(m, d)
        for c in COLORS:
            d.qpos[qj[c]:qj[c] + 3] = [assign[c][0], assign[c][1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        tg0 = np.array([assign[target][0], assign[target][1], CUBE_HALF])
        r.set_arm(HOME)
        deg = r.ik_site(tg0 + np.array([0, 0, -0.004]), theta=OPEN)
        r.set_arm(deg)
        mujoco.mj_forward(m, d)
        cl = clearance_to(r, assign, skip=target)
        if best is None or cl > best[0]:
            best = (cl, assign)
        if cl > 0.020:
            break
    assign = best[1]
    mujoco.mj_resetData(m, d)
    for c in COLORS:
        d.qpos[qj[c]:qj[c] + 3] = [assign[c][0], assign[c][1], CUBE_HALF]
        d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
    # 起始状态必须干净：手臂就停在 REST、爪半开。否则首帧 state 与 action 差一大截，
    # 相当于每集开头都多一段"从模型默认姿态猛地收回"的噪声。
    r.set_arm(REST)
    d.qpos[r.qa["gripper"]] = OPEN
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    tg = np.array([assign[target][0], assign[target][1], CUBE_HALF])
    bx, by = BIN[target]

    def solve(t, dz, theta=None):
        r.set_arm(HOME)
        return r.ik_site(t + np.array([0, 0, dz]), theta=theta)

    # 单动爪闭合时会把方块往定爪方向推 ~20mm。
    # 办法：先算出"全开中点"与"闭合中点"的差，下探时反向补偿，
    # 使闭合瞬间两指正好对称夹住方块（推移应降到几毫米）。
    def mid_at(theta):
        d.qpos[r.qa["gripper"]] = theta
        mujoco.mj_forward(m, d)
        return r._tip_center().copy()

    def body_R():
        bg = r.bg
        return d.xmat[bg].reshape(3, 3).copy()

    grasp_deg = solve(tg, -0.004, OPEN)
    for _ in range(3 if compensate else 0):
        r.set_arm(grasp_deg)
        mid_o = mid_at(OPEN)
        mid_c = mid_at(0.19)
        R = body_R()
        delta_w = R @ (R.T @ (mid_o - mid_c))       # 世界系里"开→闭"的中点位移
        if np.linalg.norm(delta_w) < 0.0005:
            break
        r.set_arm(HOME)
        grasp_deg = r.ik_site(tg + delta_w + np.array([0, 0, -0.004]), theta=OPEN)
    if compensate:
        print("  闭合补偿 %.1fmm" % (np.linalg.norm(delta_w) * 1000))

    wp = {
        "above": solve(tg, 0.085, OPEN),
        "grasp": grasp_deg,
        "lift": solve(tg, 0.110),
        "over": solve(np.array([bx, by, CUBE_HALF]), 0.115),
        "in": solve(np.array([bx, by, CUBE_HALF]), 0.035),
        "retract": solve(np.array([bx, by, CUBE_HALF]), 0.150),
    }
    seq = [
        (REST, wp["above"], 420, OPEN, OPEN),
        (wp["above"], wp["grasp"], 300, OPEN, OPEN),
        (wp["grasp"], wp["grasp"], close_steps, OPEN, SHUT),
        (wp["grasp"], wp["lift"], 380, SHUT, SHUT),
        (wp["lift"], wp["over"], 480, SHUT, SHUT),
        (wp["over"], wp["in"], 320, SHUT, SHUT),
        (wp["in"], wp["in"], 300, SHUT, 1.30),
        (wp["in"], wp["retract"], 260, 1.30, 1.30),
        (wp["retract"], REST, 420, 1.30, 1.30),
    ]

    # 关键：前面算 wp 的 IK 会把手臂留在最后一支解上，必须再复位一次，
    # 否则首帧 state 是"某个 IK 姿态"，和 action(REST 起步) 差一大截。
    r.set_arm(REST)
    d.qpos[r.qa["gripper"]] = OPEN
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    ren = mujoco.Renderer(m, *render_hw) if on_frame else None
    # 512x512：SmolVLA 的 resize_imgs_with_padding=[512,512] 且视觉塔冻结，
    # 低分辨率输入会被上采样放大（不产生新细节）。直接采 512 让细节进入编码器。
    ren_rec = mujoco.Renderer(m, 512, 512) if on_step else None
    step_i = 0
    min_clear, max_contacts = 9e9, 0
    lift_z = None
    grasp_pushed = None
    p_before_close = None

    for si, (p0, p1, n, g0, g1) in enumerate(seq):
        for k in range(n):
            t = ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
            step_i += 1

            if si == 1 and k == n - 1:
                p_before_close = d.qpos[qj[target]:qj[target] + 3].copy()
            if si == 2:
                cnt = 0
                for q in range(d.ncon):
                    ct = d.contact[q]
                    if ct.geom1 != cg[target] and ct.geom2 != cg[target]:
                        continue
                    o = ct.geom2 if ct.geom1 == cg[target] else ct.geom1
                    bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[o]) or ""
                    if "jaw" in bn or bn == "gripper":
                        cnt += 1
                max_contacts = max(max_contacts, cnt)
            if si == 2 and k == n - 1 and p_before_close is not None:
                grasp_pushed = float(np.linalg.norm(
                    d.qpos[qj[target]:qj[target] + 3] - p_before_close) * 1000)
            if si == 3 and k == n - 1:
                lift_z = d.qpos[qj[target] + 2]

            min_clear = min(min_clear, clearance_to(r, assign, skip=target))

            if on_frame and step_i % REC_EVERY == 0:
                ren.update_scene(d, camera=r.cam)
                on_frame(ren.render().copy())

            if on_step and step_i % REC_EVERY == 0:
                ren_rec.update_scene(d, camera=r.cam)
                img = ren_rec.render().copy()
                st = np.concatenate([
                    np.rad2deg([d.qpos[r.qa[nm]] for nm in ARM]),
                    [np.rad2deg(d.qpos[r.qa["gripper"]])],
                    d.qpos[qj[target]:qj[target] + 3]])
                ac = np.concatenate([
                    np.rad2deg([d.ctrl[cj[nm]] for nm in ARM]),
                    [np.rad2deg(d.ctrl[cj["gripper"]])]])
                on_step(step_i, img, st.astype(np.float32), ac.astype(np.float32))

    # 释放渲染器（MuJoCo 的 Renderer 持有着后台缓冲，不 close 会持续吃内存，
    # 批量采集到 30 多集就会 "Could not allocate memory"）
    if ren is not None:
        ren.close()
    if ren_rec is not None:
        ren_rec.close()

    fin = d.qpos[qj[target]:qj[target] + 3].copy()
    bin_err = float(np.hypot(fin[0] - bx, fin[1] - by))
    knock = max(float(np.linalg.norm(d.qpos[qj[c]:qj[c] + 3]
                                     - np.array([assign[c][0], assign[c][1], CUBE_HALF])))
                for c in COLORS if c != target)

    ok = (max_contacts >= 6 and lift_z is not None and (lift_z - CUBE_HALF) > 0.040
          and bin_err < 0.030 and knock < 0.010)
    if max_contacts < 6:
        reason = "未接触"
    elif lift_z is None or (lift_z - CUBE_HALF) <= 0.040:
        reason = "未抬起"
    elif bin_err >= 0.030:
        reason = "落盒偏%.0fmm" % (bin_err * 1000)
    elif knock >= 0.010:
        reason = "误碰其他块%.0fmm" % (knock * 1000)
    else:
        reason = "ok"

    return {
        "ok": ok, "reason": reason, "target": target, "seed": seed,
        "assign": assign, "contacts": max_contacts,
        "grasp_push_mm": grasp_pushed if grasp_pushed is not None else -1,
        "lift_mm": (lift_z - CUBE_HALF) * 1000 if lift_z is not None else -1,
        "bin_err_mm": bin_err * 1000,
        "knock_mm": knock * 1000,
        "clear_mm": min_clear * 1000,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="red", choices=COLORS)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    tmpd = tempfile.mkdtemp(prefix="physdemo_")
    fi = [0]

    def sink(img):
        cv2.rectangle(img, (0, 0), (640, 30), (0, 0, 0), -1)
        cv2.putText(img, 'task: "put the %s cube into the %s box"   [physics]'
                    % (a.target.upper(), a.target.upper()),
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(tmpd, "f%05d.png" % fi[0]), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        fi[0] += 1

    res = run(a.target, a.seed, on_frame=sink)
    out = a.out or os.path.join("out", "物理_三块选色_%s.mp4" % a.target)
    rr = subprocess.run([FFMPEG, "-y", "-framerate", "30", "-i", os.path.join(tmpd, "f%05d.png"),
                         "-c:v", "libx264", "-preset", "fast", "-crf", "21",
                         "-pix_fmt", "yuv420p", out], capture_output=True, text=True)
    shutil.rmtree(tmpd, ignore_errors=True)
    print("落点:", {c: "(%.3f,%.3f)" % res["assign"][c] for c in COLORS})
    print("接触 %d 个 | 合爪推移 %.1fmm | 抬升 %.1fmm | 落盒偏差 %.1fmm | 误碰 %.1fmm | 净空 %.1fmm"
          % (res["contacts"], res["grasp_push_mm"], res["lift_mm"],
             res["bin_err_mm"], res["knock_mm"], res["clear_mm"]))
    print("判定：%s  →  %s" % ("✓ 通过" if res["ok"] else "❌ " + res["reason"],
                              out if rr.returncode == 0 else rr.stderr[-200:]))


if __name__ == "__main__":
    main()


def run_retry(target, seed, tries=4, on_step=None, normal_only=False):
    """多策略重试，取第一个成功的。

    normal_only=True 时只用"无闭合补偿"的策略（补偿会把下探姿态按姿态做偏移，
    导致同一方块位置对应多个下探角度，数据变双峰——实测 pan 残差 sd 6.0° vs 0.1°）。
    """
    if normal_only:
        plans = [(False, 420), (False, 700)][:max(1, min(tries, 2))]
    else:
        plans = [(True, 420), (False, 420), (True, 700), (False, 700)][:tries]
    last = None
    for i, (comp, cs) in enumerate(plans):
        res = run(target, seed, compensate=comp, close_steps=cs, on_step=on_step)
        res["plan"] = ("补偿" if comp else "普通") + "/%d" % cs
        res["attempt"] = i + 1
        if res["ok"]:
            return res
        last = res
    return last
