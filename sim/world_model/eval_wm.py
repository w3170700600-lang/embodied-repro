# -*- coding: utf-8 -*-
"""评估世界模型：一步误差 + 开环 rollout 漂移 + 一张对比图。

开环 rollout 才是世界模型真正要用的形态：把自己的预测当输入一步步喂回去
（也就是"在想象里跑一遍"）。它和一步误差完全是两回事 —— 一步 0.3mm 的误差，
滚 100 步可能就是 10cm。

用法：
    D:\\mujoco-env\\Scripts\\python.exe world_model/eval_wm.py
    D:\\mujoco-env\\Scripts\\python.exe world_model/eval_wm.py --episodes 6 --horizon 110
"""
import argparse
import os

import numpy as np
import cv2

from wm_model import WorldModel, ARM_Q, CUBE_P, SLIDE

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "rollouts.npz")
OUT_PNG = os.path.join(HERE, "rollout_vs_truth.png")


def load_val(val_every=5):
    z = np.load(DATA)
    S, A, S2, E = z["S"], z["A"], z["S2"], z["E"]
    eps = np.unique(E)
    val = eps[::val_every]
    return S, A, S2, E, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=6, help="取几个验证回合做 rollout")
    ap.add_argument("--horizon", type=int, default=110)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    S, A, S2, E, val_eps = load_val(a.val_every)
    wm = WorldModel()

    print(f"验证回合 {len(val_eps)} 个，取前 {a.episodes} 个做开环 rollout\n")

    # 数据在过滤后不连续（有样本被丢掉），所以先切出**连续段**再 rollout。
    # 早先直接按回合取，真值轨迹和动作错位，rollout 误差被算成几十度（假的）。
    def segments(mask):
        """切成"时间上连续"的段。

        注意判据不能只看下标连续：采集结束时过滤过异常样本，数组被重排过，
        下标永远连续，但相邻两行在时间上可能隔着好几帧（甚至跨回合）。
        真正的判据是 **上一行的 S2 是否等于这一行的 S**。
        """
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return []
        out, cur = [], [idx[0]]
        for i in idx[1:]:
            joined = (i == cur[-1] + 1) and np.allclose(S2[i - 1], S[i], atol=2e-3)
            if joined:
                cur.append(i)
            else:
                out.append(np.array(cur))
                cur = [i]
        out.append(np.array(cur))
        return [c for c in out if len(c) >= 20]

    rows = []
    curves = []
    for ep in val_eps[:a.episodes]:
        segs = segments(E == ep)
        if not segs:
            continue
        seg = max(segs, key=len)
        s_true = S[seg]
        acts = A[seg]
        true_traj = np.vstack([s_true, S2[seg][-1:]])      # 长度 T+1，逐帧对齐
        pred = wm.rollout(s_true[0], acts)
        T = min(a.horizon, len(true_traj) - 1, len(pred) - 1)
        err_q = np.abs(pred[1:T + 1, ARM_Q] - true_traj[1:T + 1, ARM_Q]).max(1)
        err_p = np.linalg.norm(pred[1:T + 1, CUBE_P] - true_traj[1:T + 1, CUBE_P], axis=1)
        rows.append((int(ep), err_q, err_p))
        curves.append((int(ep), true_traj[:T + 1], pred[:T + 1]))
        if a.verbose:
            print(f"    回合 {int(ep):3d} 连续段 {len(seg)} 步")
        marks = []
        for h in (10, 30, 60, T):
            if h <= T:
                marks.append(f"h{h}: {err_q[h - 1]:5.2f}° / {err_p[h - 1]*1000:6.1f}mm")
        print(f"  回合 {ep:3d}  " + "  ".join(marks))

    # 汇总：每个 horizon 上的中位/最差
    print("\n汇总（各回合在同一 horizon 上的误差，臂角用极大值、方块用欧氏距离）:")
    print("  horizon   臂角中位   臂角最差   方块中位   方块最差")
    for h in (1, 10, 30, 60, a.horizon):
        eq = [r[1][h - 1] for r in rows if len(r[1]) >= h]
        ep_ = [r[2][h - 1] for r in rows if len(r[2]) >= h]
        if not eq:
            continue
        print(f"  {h:5d}    {np.median(eq):7.2f}°  {max(eq):7.2f}°  "
              f"{np.median(ep_)*1000:7.2f}mm  {max(ep_)*1000:7.2f}mm")

    # ---- 画图（用 Pillow，cv2 画不了中文）----
    draw_plot(curves[0], rows[0], OUT_PNG)
    print(f"\n对比图 -> {OUT_PNG}")


def _font(size):
    from PIL import ImageFont
    for p in (r"C://Windows//Fonts//msyh.ttc", r"C://Windows//Fonts//simhei.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_plot(curve, row, path):
    from PIL import Image, ImageDraw
    ep, tr, pr = curve
    W, H = 860, 520
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f12, f14, f11 = _font(13), _font(15), _font(12)

    def axes(top, height, lo, hi, title, unit):
        left, right = 90, W - 40
        d.rectangle([left, top, right, top + height], outline=(180, 180, 180))
        for k in range(5):
            y = top + height * k / 4
            v = hi - (hi - lo) * k / 4
            d.line([left, y, right, y], fill=(235, 235, 235))
            d.text((left - 8, y - 7), f"{v:.1f}", font=f11, fill=(90, 90, 90), anchor="ra")
        d.text((left, top - 22), f"{title}（{unit}）", font=f14, fill=(30, 30, 30))
        return left, right, top, height, lo, hi

    def curve_pts(vals, box):
        left, right, top, height, lo, hi = box
        n = max(len(vals) - 1, 1)
        return [(left + (right - left) * i / n,
                 top + height * (1 - (v - lo) / max(hi - lo, 1e-9)))
                for i, v in enumerate(vals)]

    # 上：肩关节角
    qt, qp = tr[:, ARM_Q][:, 1], pr[:, ARM_Q][:, 1]
    lo, hi = float(min(qt.min(), qp.min())) - 2, float(max(qt.max(), qp.max())) + 2
    box = axes(56, 150, lo, hi, "肩关节角 shoulder_lift", "度")
    d.line(curve_pts(qt, box), fill=(40, 40, 40), width=3)
    d.line(curve_pts(qp, box), fill=(230, 120, 20), width=2)

    # 下：方块高度
    zt, zp = tr[:, CUBE_P][:, 2] * 1000, pr[:, CUBE_P][:, 2] * 1000
    lo2 = float(min(zt.min(), zp.min())) - 3
    hi2 = float(max(zt.max(), zp.max())) + 3
    box2 = axes(290, 150, lo2, hi2, "方块高度 cube z", "mm")
    d.line(curve_pts(zt, box2), fill=(40, 40, 40), width=3)
    d.line(curve_pts(zp, box2), fill=(230, 120, 20), width=2)

    # 图例与说明
    d.line([90, 470, 130, 470], fill=(40, 40, 40), width=3)
    d.text((138, 463), "MuJoCo 真值", font=f12, fill=(40, 40, 40))
    d.line([250, 470, 290, 470], fill=(230, 120, 20), width=2)
    d.text((298, 463), "世界模型开环预测", font=f12, fill=(230, 120, 20))
    d.text((90, 492), f"验证回合 ep{ep}，{len(tr)-1} 步（约 {(len(tr)-1)/30:.1f} 秒），"
                      f"末端误差 {row[1][-1]:.2f} 度 / {row[2][-1]*1000:.1f} mm",
           font=f11, fill=(110, 110, 110))
    img.save(path)


if __name__ == "__main__":
    main()
