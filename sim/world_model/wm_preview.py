# -*- coding: utf-8 -*-
"""把世界模型接进 MuJoCo 仿真：从实时状态开环预演，与真值逐步对比。

和 eval_wm.py 的区别：eval 读的是离线 npz 里挑出来的采样段；这里从**真实仿真起始态**
出发，用示教动作序列，在仿真里同步跑一遍真值。这是「接入运行时」的最小验证。

跑法：
    D://mujoco-env//Scripts//python.exe world_model/wm_preview.py
    D://mujoco-env//Scripts//python.exe world_model/wm_preview.py --steps 110 --close-mm 18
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
from wm_model import WorldModel, ARM_Q, CUBE_P

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def dof_ids(sim):
    m = sim.model
    return [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS]


def read_state(sim, dofs):
    m, d = sim.model, sim.data
    q = np.rad2deg(d.qpos[sim.qid[:5]])
    dq = np.rad2deg(d.qvel[dofs[:5]])
    slide = float(d.qpos[sim.qid[5]])
    sdq = float(d.qvel[dofs[5]])
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    a = m.jnt_qposadr[j]
    cube = np.concatenate([d.qpos[a:a + 3], d.qpos[a + 3:a + 7]])
    return np.concatenate([q, dq, [slide, sdq], cube]).astype(np.float32)


def build_actions(n, close_mm):
    """照示教轨迹 + 合爪时序造动作，并按 SlideSim 的限幅算成实际 ctrl 值（和训练一致）。"""
    traj = np.load(A.TRAJ).astype(float)
    idx = np.clip(np.arange(n), 0, len(traj) - 1)
    arm_cmd = traj[idx, :5]
    open_mm = A.OPEN_MM
    slide_cmd = np.full(n, open_mm / 1000.0)
    mid = int(n * 0.55)
    seg = min(25, n - mid)
    if seg > 0:
        slide_cmd[mid:mid + seg] = np.linspace(open_mm, close_mm, seg)
        slide_cmd[mid + seg:] = close_mm / 1000.0

    cur = A.ARM0.astype(float).copy()
    cur_s = open_mm / 1000.0
    out = np.zeros((n, 6))
    for i in range(n):
        cur = cur + np.clip(arm_cmd[i] - cur, -10.0, 10.0)
        cur_s = cur_s + float(np.clip(slide_cmd[i] - cur_s, -0.008, 0.008))
        out[i, :5] = cur
        out[i, 5] = cur_s
    return out.astype(np.float32)


def grasp_target_reuse(sim):
    """复用传入的 sim 算夹持点，避免再 new 一个 SlideSim（内存紧张时会 OOM）。"""
    sim.reset(A.ARM0, A.OPEN_MM / 1000.0, A.CUBE0.tolist(), cube_quat=A.CUBE_Q.tolist())
    for _ in range(60):
        sim.cmd(A.ARM0, A.OPEN_MM / 1000.0)
        sim.step()
    f = A.pad_faces(sim)
    mid = 0.5 * (f["plate_gripper"] + f["plate_moving_jaw_so101_v1"])
    return np.array([mid[0], mid[1], 0.0148])


def make_start(sim, dofs):
    """照 collect.py 的合法起始：臂在 ARM0、方块在夹持点、朝向对齐、先稳 25 步。"""
    tgt = grasp_target_reuse(sim)
    yaw = float(np.rad2deg(np.arctan2(A.N[1], A.N[0])))
    quat = [np.cos(np.radians(yaw) / 2), 0.0, 0.0, np.sin(np.radians(yaw) / 2)]
    cube = [float(tgt[0]), float(tgt[1]), 0.0148]
    sim.reset(A.ARM0, A.OPEN_MM / 1000.0, cube, cube_quat=quat)
    for _ in range(25):
        sim.cmd(A.ARM0, A.OPEN_MM / 1000.0)
        sim.step()
    return read_state(sim, dofs), np.array(cube, float)


def draw(tr, pr, steps, path, mode="单次开环预演"):
    from PIL import Image, ImageDraw, ImageFont

    def font(size):
        for p in (r"C://Windows//Fonts//msyh.ttc", r"C://Windows//Fonts//simhei.ttf"):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
        return ImageFont.load_default()

    W, H = 900, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f13, f15, f12 = font(13), font(15), font(12)

    def axes(top, height, lo, hi, title, unit):
        left, right = 100, W - 40
        d.rectangle([left, top, right, top + height], outline=(180, 180, 180))
        for k in range(5):
            y = top + height * k / 4
            v = hi - (hi - lo) * k / 4
            d.line([left, y, right, y], fill=(235, 235, 235))
            d.text((left - 8, y - 7), "%.1f" % v, font=f12, fill=(90, 90, 90), anchor="ra")
        d.text((left, top - 24), "%s（%s）" % (title, unit), font=f15, fill=(30, 30, 30))
        return left, right, top, height, lo, hi

    def pts(vals, box):
        left, right, top, height, lo, hi = box
        n = max(len(vals) - 1, 1)
        return [(left + (right - left) * i / n,
                 top + height * (1 - (v - lo) / max(hi - lo, 1e-9)))
                for i, v in enumerate(vals)]

    qt = tr[:, ARM_Q][:, 1]
    qp = pr[:, ARM_Q][:, 1]
    lo, hi = float(min(qt.min(), qp.min())) - 2, float(max(qt.max(), qp.max())) + 2
    box = axes(64, 170, lo, hi, "肩关节角 shoulder_lift", "度")
    d.line(pts(qt, box), fill=(40, 40, 40), width=3)
    d.line(pts(qp, box), fill=(230, 120, 20), width=2)

    zt = tr[:, CUBE_P][:, 2] * 1000
    zp = pr[:, CUBE_P][:, 2] * 1000
    lo2 = float(min(zt.min(), zp.min())) - 3
    hi2 = float(max(zt.max(), zp.max())) + 3
    box2 = axes(316, 170, lo2, hi2, "方块高度 cube z", "mm")
    d.line(pts(zt, box2), fill=(40, 40, 40), width=3)
    d.line(pts(zp, box2), fill=(230, 120, 20), width=2)

    d.line([100, 522, 140, 522], fill=(40, 40, 40), width=3)
    d.text((148, 515), "MuJoCo 真值", font=f13, fill=(40, 40, 40))
    d.line([270, 522, 310, 522], fill=(230, 120, 20), width=2)
    d.text((318, 515), mode, font=f13, fill=(230, 120, 20))
    d.text((100, 542), "从仿真实时起始态出发，%d 步（约 %.1f 秒）" % (steps, steps / 30.0),
           font=f12, fill=(110, 110, 110))
    img.save(path)


def rollout_receding(wm, truth_states, acts, H):
    """滚动地平线：每 H 步用**真值**重置一次，只预演 H 步。

    世界模型单次开环 90 步以上会指数发散（实测臂角 148°、方块 1.1m），
    所以运行时正确的用法是"短窗口预演 + 真值重置"，而不是一路推到底。
    """
    pred = [truth_states[0]]
    T = len(acts)
    for k in range(0, T, H):
        seg = acts[k:k + H]
        seg_pred = wm.rollout(truth_states[k], seg)
        pred.extend(seg_pred[1:])
    return np.asarray(pred)


def err_table(truth, pred, label):
    T = min(len(truth), len(pred)) - 1
    err_q = np.abs(pred[:T + 1, ARM_Q] - truth[:T + 1, ARM_Q]).max(1)
    err_p = np.linalg.norm(pred[:T + 1, CUBE_P] - truth[:T + 1, CUBE_P], axis=1)
    print("\n【%s】%d 步" % (label, T), flush=True)
    print("  h(步)   臂角误差   方块误差", flush=True)
    for h in (1, 10, 30, 60, 90, T):
        if h <= T:
            print("  %4d   %6.2f°   %7.1f mm" % (h, err_q[h], err_p[h] * 1000), flush=True)
    return err_q, err_p, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=110)
    ap.add_argument("--close-mm", type=float, default=18.0)
    ap.add_argument("--horizon", type=int, default=30, help="滚动预演窗口；0=只做单次开环")
    a = ap.parse_args()

    sim = SlideSim(A.SCENE)
    dofs = dof_ids(sim)
    s0, cube0 = make_start(sim, dofs)
    print("起始: 方块 (%.3f, %.3f, %.3f) m  肩角 %.1f°  slide %.1f mm" %
          (cube0[0], cube0[1], cube0[2], s0[1], s0[10] * 1000), flush=True)

    acts = build_actions(a.steps, a.close_mm)
    wm = WorldModel()

    truth = [s0]
    for i in range(a.steps):
        sim.cmd(acts[i, :5], float(acts[i, 5]))
        sim.step()
        truth.append(read_state(sim, dofs))
    truth = np.asarray(truth)
    del sim

    open_loop = wm.rollout(s0, acts)
    eq_o, ep_o, T = err_table(truth, open_loop, "单次开环（全程不重置）")

    receding = None
    if a.horizon > 0:
        receding = rollout_receding(wm, truth, acts, a.horizon)
        eq_r, ep_r, _ = err_table(truth, receding, "滚动预演（每 %d 步真值重置）" % a.horizon)
        out2 = os.path.join(HERE, "wm_receding.png")
        draw(truth[:T + 1], receding[:T + 1], T, out2, "世界模型滚动预演")
        print("\n滚动预演图 -> %s" % out2, flush=True)

    out1 = os.path.join(HERE, "wm_vs_sim.png")
    draw(truth[:T + 1], open_loop[:T + 1], T, out1, "世界模型单次开环")
    print("\n单次开环图 -> %s" % out1, flush=True)

    zt = truth[:T + 1, CUBE_P][:, 2]
    print("\n方块最高点: 真值 %.1f mm / 单次开环 %.1f mm" %
          (zt.max() * 1000, open_loop[:T + 1, CUBE_P][:, 2].max() * 1000), flush=True)
    print("末态方块误差: 单次开环 %.0f mm" % (ep_o[T] * 1000), flush=True)
    if receding is not None:
        print("              滚动预演 %.1f mm" % (ep_r[T] * 1000), flush=True)


if __name__ == "__main__":
    main()
