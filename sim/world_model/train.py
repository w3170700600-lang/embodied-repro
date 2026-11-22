# -*- coding: utf-8 -*-
"""训练世界模型（学"给定状态和动作，下一步怎么变"）。

必须在装了 torch 的环境里跑（本机是 D:\\smolvla-env）：
    D:\\smolvla-env\\Scripts\\python.exe world_model/train.py

模型很小（25 → 256 → 256 → 19），因为数据和任务都小；重点是**接口和评估**：
    · 输入 = 当前状态(19) + 动作(6)
    · 输出 = 状态增量(19)（预测增量比直接预测绝对状态稳，因为大部分量几乎不变）
    · 训练目标 = MSE，按维度归一化，避免角度(deg)压过位置(m)

导出的 world_model/model.npz 是纯 numpy 的权重（激活函数 ReLU），
这样采集/推理环境（D:\\mujoco-env，没有 torch）也能直接前向。
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "rollouts.npz")
MODEL = os.path.join(HERE, "model.npz")

# 状态切片的含义（19 维）
SL = {
    "arm_q": slice(0, 5),        # 度
    "arm_dq": slice(5, 10),      # 度/秒
    "slide": slice(10, 11),      # 米
    "slide_dq": slice(11, 12),   # 米/秒
    "cube_p": slice(12, 15),     # 米
    "cube_q": slice(15, 19),     # 四元数
}


class MLP(nn.Module):
    def __init__(self, n_in, n_out, width=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, n_out),
        )

    def forward(self, x):
        return self.net(x)


def load_split(val_every=5):
    z = np.load(DATA)
    S, A, S2, E = z["S"], z["A"], z["S2"], z["E"]
    eps = np.unique(E)
    val_eps = set(eps[::val_every].tolist())
    m_val = np.array([e in val_eps for e in E])
    return (S[~m_val], A[~m_val], S2[~m_val], E[~m_val],
            S[m_val], A[m_val], S2[m_val], E[m_val])


def main():
    global DATA, MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA, help="训练数据 npz")
    ap.add_argument("--out", default=MODEL, help="导出模型 npz")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=256)
    a = ap.parse_args()
    DATA, MODEL = a.data, a.out

    S, A, S2, *_ = load_split()
    Sv, Av, S2v, Ev = load_split()[4:]
    print(f"训练样本 {len(S)}  验证样本 {len(Sv)}")

    X = np.concatenate([S, A], axis=1).astype(np.float32)
    Y = (S2 - S).astype(np.float32)
    Xv = np.concatenate([Sv, Av], axis=1).astype(np.float32)
    Yv = (S2v - Sv).astype(np.float32)

    x_mean, x_std = X.mean(0), X.std(0) + 1e-6
    # 输出按**物理量纲的固定尺度**缩放，不用逐维标准差。
    # 原因：slide_dq、cube_q 这些维度几乎不变（std 只有 1e-3），
    # 按 std 归一化会把个别离群点放大上千倍，验证损失直接失去意义（实测 781→6420）。
    scales = [
        np.full(5, 3.0),            # arm_q      度
        np.full(5, 100.0),          # arm_dq     度/秒
        np.full(1, 0.001),          # slide      米（1mm）
        np.full(1, 0.02),           # slide_dq   米/秒
        np.full(3, 0.005),          # cube_p     米（5mm）
        np.full(4, 0.05),           # cube_q     四元数分量
    ]
    if S.shape[1] >= 22:
        scales.append(np.full(3, 0.1))   # cube_v 米/秒（10cm/s）
    y_std = np.concatenate(scales).astype(np.float32)

    Xn = (X - x_mean) / x_std
    Yn = Y / y_std
    Xvn = (Xv - x_mean) / x_std
    Yvn = Yv / y_std

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = MLP(X.shape[1], Y.shape[1], a.width).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    lossf = nn.HuberLoss(delta=1.0)   # 对接触冲击造成的偶发大增量更稳

    tx = torch.tensor(Xn, device=dev)
    ty = torch.tensor(Yn, device=dev)
    vx = torch.tensor(Xvn, device=dev)
    vy = torch.tensor(Yvn, device=dev)

    n = len(tx)
    for it in range(1, a.steps + 1):
        idx = torch.randint(0, n, (a.batch,), device=dev)
        pred = model(tx[idx])
        loss = lossf(pred, ty[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 2000 == 0 or it == 1:
            with torch.no_grad():
                vl = lossf(model(vx), vy).item()
            print(f"  step {it:6d}  train {loss.item():.5f}  val {vl:.5f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}")

    # ---- 物理量纲上的误差 ----
    with torch.no_grad():
        pred = model(vx).cpu().numpy() * y_std
    true = Yv
    print("\n一步预测误差（验证集，按物理量纲；误差分布比均值更能说明问题）:")
    sl_all = dict(SL)
    if S.shape[1] >= 22:
        sl_all["cube_v"] = slice(19, 22)
    for k, sl in sl_all.items():
        e = np.abs(pred[:, sl] - true[:, sl])
        med = np.median(e.max(1))
        p90 = np.percentile(e.max(1), 90)
        if k == "arm_q":
            print(f"  {k:9s} 中位 {med:6.2f} 度    p90 {p90:6.2f} 度    （真值 |Δ| 中位 {np.median(np.abs(true[:, sl]).max(1)):5.2f} 度）")
        elif k in ("cube_p", "slide"):
            print(f"  {k:9s} 中位 {med*1000:6.2f} mm    p90 {p90*1000:6.2f} mm    （真值 |Δ| 中位 {np.median(np.abs(true[:, sl]).max(1))*1000:5.2f} mm）")
        else:
            print(f"  {k:9s} 中位 {med:6.3f}       p90 {p90:6.3f}       （真值 |Δ| 中位 {np.median(np.abs(true[:, sl]).max(1)):5.3f}）")

    # 零变化基线（"状态不变"）作对照
    print("\n对照：'状态完全不变'的基线（中位）:")
    for k in ("arm_q", "cube_p"):
        sl = SL[k]
        med = np.median(np.abs(true[:, sl]).max(1))
        unit = "度" if k == "arm_q" else "mm"
        val = med if k == "arm_q" else med * 1000
        print(f"  {k:9s} {val:6.2f} {unit}")

    # ---- 导出纯 numpy 权重 ----
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    np.savez(
        MODEL,
        w0=sd["net.0.weight"].T, b0=sd["net.0.bias"],
        w1=sd["net.2.weight"].T, b1=sd["net.2.bias"],
        w2=sd["net.4.weight"].T, b2=sd["net.4.bias"],
        x_mean=x_mean.astype(np.float32), x_std=x_std.astype(np.float32),
        y_std=y_std.astype(np.float32),
    )
    meta = {"n_in": int(X.shape[1]), "n_out": int(Y.shape[1]), "width": a.width,
            "activation": "relu", "steps": a.steps, "train_samples": int(len(X)),
            "val_samples": int(len(Sv))}
    meta_path = MODEL.replace(".npz", "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"\n导出 {MODEL}（{os.path.getsize(MODEL)/1e6:.2f} MB）")


if __name__ == "__main__":
    main()
