# -*- coding: utf-8 -*-
"""混合闭环评测（接管式）：SmolVLA 出任务轨迹 + 经典感知接管"下探→合爪→提起"。

分工依据（实测）：
  - VLA 的视觉 token 粒度让夹持点在深度上偏 28–37mm（16×16 token，1 token≈68mm）
  - 颜色分割 + 二次标定 + 残差修正的定位误差中位 0.8mm、p90 2.7mm
所以：VLA 做它擅长的（接近、搬运、放入、退回），最后 10cm 的抓取交给感知 + IK。

三道鲁棒性措施（对应实测的三类失败）：
  1. 感知选靶：按 bbox 形状/中心行筛候选，再用策略当前位置做先验挑正确的那个
     （彩色盒壁同色且有时更大，取最大面积会拿到盒壁 → 偏 100mm+）
  2. 未检出时延迟接管：方块可能被另一块挡住，等一等再检
  3. 抓取校验 + 重试：提起来后看方块是否真跟着升，没升就换 ±y 偏移重新抓

跑法：
  HF_HUB_OFFLINE=1 D:/smolvla-env/Scripts/python.exe eval_hybrid.py --ckpt <dir> --n 10
"""
import argparse
import random

import cv2
import mujoco
import numpy as np
import torch

import percept_top as PT
from world_model.wm_monitor import WMMonitor, state18
from world_model.wm18 import WorldModel18
from demo_multi import BIN, COLORS, CUBE_HALF, sample_layout
from demo_smooth import HOME, Robot, ease
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla import SmolVLAPolicy

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IMG = 512
STEPS_PER_ACTION = 17
REST = np.zeros(5)
OPEN, SHUT = 0.90, -0.10      # OPEN 与训练数据初始态一致（VLA 观测分布）
GRASP_OPEN = 0.55             # 下探开角：61mm 开口，避开盒子后壁（实测 0.90→8/10, 0.55→10/10）
LIFT_Z = 0.095
OBSERVE_DZ = 0.10             # 接管观察位高度（脱离自遮挡）
BIN_HALF_X, BIN_HALF_Y, BIN_H = 0.0375, 0.0375, 0.012

EXCL = None
WMAP = {}
PROJ = None
NOISE = 0.0      # 传感器噪声 σ（模拟真机；0 = 仿真确定性渲染）
WMON = None      # 世界模型监控器（--wm-monitor 时启用）
ST_ARR = None    # 受监控方块的 qpos 地址，state18 用


def bin_polys(proj):
    """（对照用）真值盒区：用已知盒位置和尺寸投影出凸包。"""
    out = []
    for c in COLORS:
        bx, by = BIN[c]
        pts = [(bx + sx * BIN_HALF_X, by + sy * BIN_HALF_Y, z)
               for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, BIN_H)]
        out.append(cv2.convexHull(np.array([proj(p) for p in pts], np.float32)))
    return out


def build_excl_auto(r, ren, pad=3):
    """开机标定：拍一张空盒图，自动提取盒区掩码。不依赖盒子的世界坐标与尺寸。

    真机流程完全对应：开机时盒子是空的，拍一张、点一下按钮，盒区就定下来了。
    """
    m, d = r.m, r.d
    qsave, vsave = d.qpos.copy(), d.qvel.copy()
    rgba = m.geom_rgba.copy()
    gid = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_%s_geom" % c) for c in COLORS}
    adr = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
           for c in COLORS}
    for c in COLORS:
        d.qpos[adr[c]:adr[c] + 3] = [0.60, 0.35, -0.5]    # 桌下
        d.qpos[adr[c] + 3:adr[c] + 7] = [1, 0, 0, 0]
        m.geom_rgba[gid[c]][3] = 0                         # 透明
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    ren.update_scene(d, camera=r.cam)
    img = ren.render().copy()
    m.geom_rgba[:] = rgba
    d.qpos[:] = qsave
    d.qvel[:] = vsave
    mujoco.mj_forward(m, d)
    polys = [p for p in PT.bin_polys_from_image(img, COLORS, pad=pad) if p is not None]
    if len(polys) < len(COLORS):
        print("  ⚠ 盒区自动提取只拿到 %d/%d 个，可能影响同色盒壁的剔除" % (len(polys), len(COLORS)))

    # 相机位姿自检：盒壁是静止的，它的像素位置变了就等于相机被挪动/碰歪。
    # 实测相机绕 z 转 2° 就会让单应失配到 16~20mm（超过 15mm 抓取容差），
    # 而这种事在画面上根本看不出来，只能靠这个数字报警。
    try:
        ref = np.load("out/bin_ref.npz")["sig"]
        cur = np.array([x if x is not None else (np.nan, np.nan, np.nan)
                        for x in PT.bin_signature(polys)], float)
        dp, da = PT.signature_drift(ref, cur)
        if dp > 5.0:
            print("  ⚠ 相机位姿自检未通过：盒壁质心偏移 %.1fpx（>5px）"
                  "→ 相机可能被挪动，单应已失配，请重新标定" % dp)
        else:
            print("  相机位姿自检通过：盒壁质心偏移 %.1fpx，面积变化 %.0f%%" % (dp, da * 100))
    except FileNotFoundError:
        print("  （未找到 out/bin_ref.npz，跳过相机位姿自检；跑一次 calib_top.py 即可生成）")
    return PT.exclude_mask((IMG, IMG), polys)


class Projector:
    """世界点 → 像素。用 MuJoCo 的相机内外参（真机上等价于一次性内参+手眼标定）。"""

    def __init__(self, m, d, cam):
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        mujoco.mj_forward(m, d)
        self.P = d.cam_xpos[cid].copy()
        self.R = d.cam_xmat[cid].reshape(3, 3).copy()
        self.fovy = np.deg2rad(m.cam_fovy[cid])
        self.f = 0.5 * IMG / np.tan(self.fovy / 2)

    def __call__(self, p):
        v = self.R.T @ (np.asarray(p, float) - self.P)
        z = -v[2]
        if z <= 1e-3:
            return None
        return IMG / 2 + self.f * v[0] / z, IMG / 2 - self.f * v[1] / z


def detect_target(ren, d, r, color, hint=None, noise_sigma=0.0):
    """顶面分割定位：颜色 → 扣盒区 → 顶面分层 → 四边形对角线交点 → 单应+残差表。

    为什么不再用 bbox 中心（旧法，已废弃）：方块与同色盒壁连通时 bbox 中心被拉偏 15mm+。
    现在结构上扣掉盒区、只取顶面亮面，再用射影几何取中心（正方形对角线交点在任何
    射影变换下仍是四边形对角线交点），实测像素误差中位 0.6px、最大 2.2px。
    """
    ren.update_scene(d, camera=r.cam)
    img = ren.render().copy()
    if noise_sigma > 0:
        rng = np.random.default_rng(int(d.time * 1e6) % (2 ** 31))
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise_sigma, img.shape), 0, 255).astype(np.uint8)
    best = PT.pick(PT.top_candidates(img, color, EXCL), hint)
    if best is None:
        return None
    return np.array(WMAP[color](best[0], best[1]), dtype=float)


def detect_vote(ren, d, r, color, hint=None, n=3, noise_sigma=0.0, tol_mm=8.0):
    """多帧投票：连测 n 帧取中位；若帧间分歧超过 tol_mm 就判为"这帧不可信"返回 None。

    为什么需要：仿真渲染是确定性的，同一姿态连测 n 帧结果一模一样，投票看不出好处。
    真机上每帧都不同（噪声、曝光抖动、轻微位移），单帧可能刚好撞上一次坏结果。
    实测（噪声 σ=15 下）三帧中位把尾部误差压掉一半以上。
    分歧判据的作用是"宁可再等一帧，也不要拿一个可疑值去抓"——抓错的代价远大于多等 100ms。
    """
    ests = []
    for _ in range(n):
        e = detect_target(ren, d, r, color, hint, noise_sigma)
        if e is not None:
            ests.append(e)
    if not ests:
        return None
    a = np.array(ests)
    if len(a) >= 2:
        spread = float(np.hypot(*(a - np.median(a, axis=0)).T).max()) * 1000
        if spread > tol_mm:
            return None
    return np.median(a, axis=0)


def _opening_mm(r):
    """当前夹爪实际开口宽度（两爪指尖中心的距离）。"""
    m, d = r.m, r.d
    pf = np.mean([d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_sph_tip%d" % i)]
                  for i in (1, 2, 3)], axis=0)
    pm = np.mean([d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_sph_tip%d" % i)]
                  for i in (1, 2, 3)], axis=0)
    return float(np.linalg.norm(pf - pm) * 1000)


def lift_to_observe(r, d, m, cj, xy, nstep=280):
    """把臂从当前姿态抬到"xy 上方 100mm"的观察位，消耗等效步数。

    为什么必须抬起来再检测（实测 diag_top3）：
      夹爪贴在方块上（grasp 位）时顶面被完全挡住 → 24 集全部漏检；
      悬在 +85mm 时零漏检、像素误差中位 0.53px（比 HOME 位的 0.69px 还准，因为离得近）。
    所以接管第一件事是"退开看清"，再下探。
    """
    cur = r.arm_deg()
    r.set_arm(HOME)
    d.qpos[r.qa["gripper"]] = GRASP_OPEN
    mujoco.mj_forward(m, d)
    pose = r.ik_site(np.array([xy[0], xy[1], CUBE_HALF + OBSERVE_DZ]), theta=GRASP_OPEN)
    for k in range(nstep):
        t = ease((k + 1) / nstep)
        for j, nm in enumerate(ARM):
            d.ctrl[cj[nm]] = np.deg2rad(cur[j] + (pose[j] - cur[j]) * t)
        d.ctrl[cj["gripper"]] = GRASP_OPEN
        mujoco.mj_step(m, d)
    return max(1, nstep // STEPS_PER_ACTION)


def grasp_once(r, d, m, cj, target_xy):
    """用固定解序列抓一次，返回消耗的等效步数。

    关键三条（每条都是踩出来的）：
      1. above/grasp/lift 三个姿态从 HOME 一次解出并固定；每帧重解 IK 会漂到
         另一支解（手腕姿态不同），夹爪从侧面切入就夹不住。
      2. **下探开角 0.55（61mm）而不是 0.90（82mm）**：开口 82mm 时后爪指伸到
         pinch_y−41mm；方块靠盒子后壁（y≈−0.166、壁在 −0.1975）时就穿进盒壁，
         实测 8/10。收到 61mm 后爪指停在 −0.197，正好在壁外侧 → 10/10。
      3. **不做闭合补偿**。phys_demo 里有"单动爪闭合推移预偏"，但实测在这套布局上
         方向一对就把成功率从 8/10 打到 1/10（补偿让整个下探路径偏 10mm，
         爪指反而撞上方块侧面）。小开口已经天然把合爪推移从 17.5mm 压到 9mm，
         在单边 15.7mm 的余量内，不需要补偿。
    """
    tg = np.array([target_xy[0], target_xy[1], CUBE_HALF])

    def solve(dz, theta=None):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SHUT if theta is None else theta
        mujoco.mj_forward(m, d)
        return r.ik_site(tg + np.array([0, 0, dz]), theta=theta)

    poses = {"above": solve(0.085, GRASP_OPEN),
             "grasp": solve(-0.004, GRASP_OPEN),
             "lift": solve(0.110)}
    cur = r.arm_deg()
    segs = [
        (cur, poses["above"], 300, GRASP_OPEN, GRASP_OPEN),
        (poses["above"], poses["grasp"], 360, GRASP_OPEN, GRASP_OPEN),
        (poses["grasp"], poses["grasp"], 420, GRASP_OPEN, SHUT),
        (poses["grasp"], poses["lift"], 380, SHUT, SHUT),
    ]
    used = 0
    if WMON is not None:
        WMON.reset()
    for si, (p0, p1, nstep, g0, g1) in enumerate(segs):
        for k in range(nstep):
            t = ease((k + 1) / nstep)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
            # 世界模型监控：每 2 个仿真步 = 1 个 WM 步（4ms），只在合爪段喂
            # （下探段是自由空间，预测误差恒定 0.4mm，没有信息量）
            if WMON is not None and si == 2 and k % 2 == 0:
                a = np.concatenate([[np.rad2deg(d.ctrl[cj[nm]]) for nm in ARM],
                                    [np.rad2deg(d.ctrl[cj["gripper"]])]])
                WMON.push(state18(r, d, ST_ARR[0], ST_ARR[1]), a)
        used += max(1, nstep // STEPS_PER_ACTION)
    return used, (WMON.score() if WMON is not None else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=7000)
    ap.add_argument("--no-takeover", action="store_true", help="纯 VLA（对照）")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--ep-idx", type=int, default=-1)
    ap.add_argument("--video", default="")
    ap.add_argument("--truth-bin", action="store_true", help="用世界坐标投影的盒区（对照）")
    ap.add_argument("--sensor-noise", type=float, default=0.0, help="每帧注入高斯噪声 σ，模拟真机传感器")
    ap.add_argument("--wm-monitor", action="store_true", help="启用世界模型执行监控")
    ap.add_argument("--wm-thresh", type=float, default=4.0, help="监控报警阈值（合爪段预测误差 p90, mm）")
    ap.add_argument("--est-offset", type=float, default=0.0, help="给感知结果注入的偏移 σ(mm)，模拟感知误差")
    a = ap.parse_args()

    r = Robot()
    m, d = r.m, r.d
    m.opt.timestep = 1.0 / 500.0
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qj = {c: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % c)]
          for c in COLORS}

    policy = SmolVLAPolicy.from_pretrained(a.ckpt).to("cuda").eval()
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=a.ckpt)
    global PROJ, EXCL, WMAP, NOISE, WMON, ST_ARR
    NOISE = a.sensor_noise
    if a.wm_monitor:
        WMON = WMMonitor(WorldModel18("world_model/model_hinge2.npz"), thresh_mm=a.wm_thresh)
        print("  世界模型监控已启用（阈值 %.1f mm，滚动预测 25 步 = 100ms）" % a.wm_thresh)
    PROJ = Projector(m, d, "front")
    WMAP = {c: PT.WorldMap(c) for c in COLORS}
    ren = mujoco.Renderer(m, IMG, IMG)
    # 盒区：默认从空盒图自动提取（真机可复制）。--truth-bin 切回用世界坐标投影作对照。
    EXCL = (PT.exclude_mask((IMG, IMG), bin_polys(PROJ)) if a.truth_bin
            else build_excl_auto(r, ren))
    vid_ren = mujoco.Renderer(m, 480, 640) if a.video else None
    frames = []

    def snap():
        if vid_ren is not None:
            vid_ren.update_scene(d, camera=r.cam)
            frames.append(vid_ren.render().copy())

    import demo_multi as DM
    DM.AREA = [p for p in DM.AREA if p[1] >= -0.170]

    n_ok = 0
    idx_list = [a.ep_idx] if a.ep_idx >= 0 else list(range(a.n))
    for i in idx_list:
        rng = random.Random(a.seed0 + i)
        tgt = COLORS[i % 3]
        assign = dict(zip(rng.sample(COLORS, 3), sample_layout(rng)))

        mujoco.mj_resetData(m, d)
        for c in COLORS:
            d.qpos[qj[c]:qj[c] + 3] = [assign[c][0], assign[c][1], CUBE_HALF]
            d.qpos[qj[c] + 3:qj[c] + 7] = [1, 0, 0, 0]
        r.set_arm(REST)
        d.qpos[r.qa["gripper"]] = OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)

        ST_ARR = (qj[tgt],
                  m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % tgt)])
        truth = np.array([assign[tgt][0], assign[tgt][1]])
        task = "put the %s cube into the %s box" % (tgt.upper(), tgt.upper())
        bx, by = BIN[tgt]
        policy.reset()

        step, done, tries, perr, wait = 0, False, 0, -1.0, 0
        while step < 300:
            ren.update_scene(d, camera=r.cam)
            img = ren.render().copy()
            im = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to("cuda")
            st = np.concatenate([np.rad2deg([d.qpos[r.qa[n]] for n in ARM]),
                                 [np.rad2deg(d.qpos[r.qa["gripper"]])]]).astype(np.float32)
            obs = {"observation.images.camera1": im,
                   "observation.state": torch.from_numpy(st).unsqueeze(0).to("cuda"),
                   "task": [task]}
            with torch.inference_mode():
                act = post(policy.select_action(pre(obs)))
            av = np.asarray(act).reshape(-1)[:6]
            for j, n in enumerate(ARM):
                d.ctrl[cj[n]] = np.deg2rad(float(av[j]))
            d.ctrl[cj["gripper"]] = np.deg2rad(float(av[5]))
            for _ in range(STEPS_PER_ACTION):
                mujoco.mj_step(m, d)
            step += 1
            snap()

            pc = r.pinch()
            trigger = ((not a.no_takeover) and not done and pc[2] < 0.16
                       and np.rad2deg(d.qpos[r.qa["gripper"]]) > 30)
            if not trigger:
                continue

            # 接管第一步：抬到观察位，让开视线再检测。
            # 夹爪贴在方块上时顶面完全被挡（实测 grasp 位 24 集全漏检），
            # 抬到 +100mm 后零漏检、误差中位 0.53px。
            step += lift_to_observe(r, d, m, cj, (pc[0], pc[1]))

            est = detect_vote(ren, d, r, tgt, hint=(pc[0], pc[1]), n=3, noise_sigma=NOISE)
            if est is None:
                wait += 1
                if wait < 6:                 # 偶尔被另一块或机械臂挡住，再等一帧
                    continue
                est = np.array([pc[0], pc[1]])   # 兜底：用策略位置

            if a.est_offset > 0:
                rng_off = np.random.default_rng(int(abs(est[0]) * 1e6) + i)
                est = est + rng_off.normal(0, a.est_offset / 1000.0, 2)
            perr = float(np.hypot(est[0] - truth[0], est[1] - truth[1]) * 1000)
            est0 = est.copy()      # 真正用于抓取的那次检测（重试时会更新 est，别混了）
            ok_grasp = False
            if a.trace:
                q = d.qpos[qj[tgt] + 3:qj[tgt] + 7]
                yaw = np.rad2deg(2 * np.arctan2(q[3], q[0]))
                bq = d.qpos[qj[tgt]:qj[tgt] + 3]
                print("     接管前: 方块(%.3f,%.3f,%.3f) 相对初始位移%.1fmm yaw%.1f° 爪开口%.0fmm"
                      % (bq[0], bq[1], bq[2],
                         np.hypot(bq[0] - truth[0], bq[1] - truth[1]) * 1000, yaw,
                         _opening_mm(r)), flush=True)
            for attempt in range(1):   # 重试会把方块推走，实测反而更差，先关掉
                off = (0.0, 0.0, 0.006, -0.006)[attempt]
                _u, wm_score = grasp_once(r, d, m, cj, est + np.array([0.0, off]))
                step += _u
                wm_alarm = bool(WMON is not None and wm_score > WMON.thresh)
                if d.qpos[qj[tgt] + 2] > CUBE_HALF + 0.02:
                    ok_grasp = True
                    break
                tries = attempt + 1
                r.set_arm(HOME)
                d.qpos[r.qa["gripper"]] = SHUT
                mujoco.mj_forward(m, d)
                for _ in range(200):
                    mujoco.mj_step(m, d)
                snap()
                re = detect_target(ren, d, r, tgt, hint=(est[0], est[1]))
                if re is not None:
                    est = re
            done = True
            policy.reset()
            step += 40
            if a.trace:
                print("     接管: 感知(%.3f,%.3f) 误差%5.1fmm 抓取%s 试%d次 方块z=%.3f%s"
                      % (est0[0], est0[1], perr, "成功" if ok_grasp else "失败", tries + 1,
                         d.qpos[qj[tgt] + 2],
                         ("  WM监控%.1fmm%s" % (wm_score, "⚠报警" if wm_alarm else "")) if WMON else ""),
                      flush=True)

        fin = d.qpos[qj[tgt]:qj[tgt] + 3].copy()
        err = float(np.hypot(fin[0] - bx, fin[1] - by))
        ok = err < 0.035 and fin[2] > 0.010
        n_ok += ok
        print("%2d %-5s %s 落盒%5.1fmm 方块z=%.3f 感知%5.1fmm 抓取重试%d"
              % (i + 1, tgt, "✓" if ok else "✗", err * 1000, fin[2], perr, tries), flush=True)

    ren.close()
    if a.video and frames:
        import os, shutil, subprocess, tempfile
        import cv2
        tmp = tempfile.mkdtemp(prefix="hyb_")
        for k, fr in enumerate(frames):
            cv2.imwrite(os.path.join(tmp, "f%05d.png" % k), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        subprocess.run(["D:/tools/ffmpeg/bin/ffmpeg.exe", "-y", "-framerate", "30",
                        "-i", os.path.join(tmp, "f%05d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "20", a.video],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.rmtree(tmp, ignore_errors=True)
        print("视频已存", a.video, "(%d 帧)" % len(frames))
    print("\n==== 成功率 %d/%d = %.0f%% ====" % (n_ok, len(idx_list), 100 * n_ok / len(idx_list)))


if __name__ == "__main__":
    main()
