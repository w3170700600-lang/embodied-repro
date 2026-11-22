# -*- coding: utf-8 -*-
"""训练 18 维世界模型（官方 hinge 爪时代的状态定义）。

数据：out/wm_explore/explore.npz（200 集随机探索，6 万条转移，4ms 步长）
状态 18 维：[arm q(5) deg, arm dq(5) deg/s, gripper(deg), gripper_dq(deg/s),
            cube xyz(3) m, cube v(3) m/s]
动作 6 维：[arm5 目标角(deg), gripper 目标(deg)]
模型输出**状态增量**，前向一次 = s' = s + f(s,a)。

为什么必须重训：旧 model.npz 是 19 维（含 slide 关节）的滑移爪时代产物，
换官方 hinge 爪后状态定义完全不同，旧权重喂进去维度都对不上。

跑法：D:/smolvla-env/Scripts/python.exe world_model/train_hinge.py
产出：world_model/model_hinge.npz + _meta.json
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "out", "wm_explore", "explore.npz")
MODEL = os.path.join(HERE, "model_hinge.npz")

# 18 维切片
SL = {
    "arm_q": slice(0, 5),
    "arm_dq": slice(5, 10),
    "grip": slice(10, 11),
    "grip_dq": slice(11, 12),
    "cube_p": slice(12, 15),
    "cube_v": slice(15, 18),
}
# 按物理量纲给输出做尺度缩放（不用逐维 std：dq 的 std 比 q 大得多，
# 逐维归一化会让损失被速度维主导，位置精度学不出来）
SCALES = [np.full(5, 3.0), np.full(5, 100.0), np.full(1, 5.0),
          np.full(1, 200.0), np.full(3, 0.005), np.full(3, 0.1)]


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


def build_pairs(paths, val_every=5):
    """按 episode 切分，构造 (s_t, a_t, s_{t+1}) 并划分训练/验证集。

    必须按 episode 切，不能随机切帧——相邻帧几乎一样，随机切会让验证集
    "见过"训练集的下一条转移，指标虚高。

    支持多个数据文件（探索 + 抓取轨迹）：抓取轨迹的 episode 编号统一加偏移，
    避免和探索数据的编号撞上。
    """
    if isinstance(paths, str):
        paths = [paths]
    Ss, As, Es = [], [], []
    for pi, p in enumerate(paths):
        z = np.load(p)
        Ss.append(z["states"])
        As.append(z["actions"])
        Es.append(z["episode"].astype(np.int64) + pi * 1000000)
    S, A, E = np.concatenate(Ss), np.concatenate(As), np.concatenate(Es)
    eps = np.unique(E)
    val_eps = set(eps[::val_every].tolist())
    out = {}
    for tag, sel in (("tr", [e not in val_eps for e in E]), ("va", [e in val_eps for e in E])):
        idx = np.where(np.array(sel))[0]
        keep = np.array([i for i in idx if i + 1 < len(S) and E[i] == E[i + 1]])
        out[tag] = (S[keep], A[keep], S[keep + 1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--out", default=MODEL)
    ap.add_argument("--data", nargs="+", default=[DATA], help="训练数据 npz（可给多个）")
    a = ap.parse_args()

    d = build_pairs(a.data)
    S, A, S2 = d["tr"]
    Sv, Av, S2v = d["va"]
    print("训练样本 %d  验证样本 %d（按 episode 切分）" % (len(S), len(Sv)))

    X = np.concatenate([S, A], 1).astype(np.float32)
    Y = (S2 - S).astype(np.float32)
    Xv = np.concatenate([Sv, Av], 1).astype(np.float32)
    Yv = (S2v - Sv).astype(np.float32)

    x_mean, x_std = X.mean(0), X.std(0) + 1e-6
    y_std = np.concatenate(SCALES).astype(np.float32)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = MLP(X.shape[1], Y.shape[1], a.width).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    lossf = nn.HuberLoss(delta=1.0)

    tx = torch.tensor((X - x_mean) / x_std, device=dev)
    ty = torch.tensor(Y / y_std, device=dev)
    vx = torch.tensor((Xv - x_mean) / x_std, device=dev)
    vy = torch.tensor(Yv / y_std, device=dev)

    for it in range(1, a.steps + 1):
        idx = torch.randint(0, len(tx), (a.batch,), device=dev)
        loss = lossf(model(tx[idx]), ty[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 5000 == 0 or it == 1:
            with torch.no_grad():
                vl = lossf(model(vx), vy).item()
            print("  step %6d  train %.5f  val %.5f" % (it, loss.item(), vl))

    with torch.no_grad():
        pred = model(vx).cpu().numpy() * y_std
    print("\n=== 一步预测误差（验证集）===")
    for k, sl in SL.items():
        e = np.abs(pred[:, sl] - Yv[:, sl]).max(1)
        true_abs = np.abs(Yv[:, sl]).max(1)
        if k in ("cube_p", "grip"):
            unit, mul = ("mm", 1000) if k == "cube_p" else ("度", 1)
            print("  %-8s 中位 %6.2f %s   p90 %6.2f   max %6.2f   （真值变化中位 %5.2f）"
                  % (k, np.median(e) * mul, unit, np.percentile(e, 90) * mul, e.max() * mul,
                     np.median(true_abs) * mul))
        elif k == "arm_q":
            print("  %-8s 中位 %6.2f 度   p90 %6.2f   max %6.2f   （真值变化中位 %5.2f）"
                  % (k, np.median(e), np.percentile(e, 90), e.max(), np.median(true_abs)))
        else:
            print("  %-8s 中位 %6.4f      p90 %6.4f   max %6.4f"
                  % (k, np.median(e), np.percentile(e, 90), e.max()))

    # 多步开环 rollout 漂移：这是"能不能用来规划"的关键指标
    print("\n=== 多步开环 rollout 的方块位置漂移 ===")
    print("  %-8s %s" % ("步数", "位置误差 中位 / p90 (mm)"))
    with torch.no_grad():
        for nstep in (10, 25, 50, 100):
            errs = []
            # 在验证集里取若干集的开头，做连续 nstep 步 rollout
            starts = np.linspace(0, len(Sv) - nstep - 1, 40).astype(int)
            for st in starts:
                s = Sv[st].copy()
                for k in range(nstep):
                    x = np.concatenate([s, Av[st + k]]).astype(np.float32)
                    h = (x - x_mean) / x_std
                    h = np.maximum(h @ sd_w0(model) + sd_b0(model), 0)
                    h = np.maximum(h @ sd_w1(model) + sd_b1(model), 0)
                    s = s + (h @ sd_w2(model) + sd_b2(model)) * y_std
                errs.append(np.linalg.norm(s[12:15] - S2v[st + nstep - 1][12:15]) * 1000)
            errs = np.array(errs)
            print("  %-8d %6.2f / %6.2f" % (nstep, np.median(errs), np.percentile(errs, 90)))

    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    np.savez(a.out,
             w0=sd["net.0.weight"].T, b0=sd["net.0.bias"],
             w1=sd["net.2.weight"].T, b1=sd["net.2.bias"],
             w2=sd["net.4.weight"].T, b2=sd["net.4.bias"],
             x_mean=x_mean.astype(np.float32), x_std=x_std.astype(np.float32),
             y_std=y_std.astype(np.float32))
    with open(a.out.replace(".npz", "_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"n_in": int(X.shape[1]), "n_out": int(Y.shape[1]), "width": a.width,
                   "steps": a.steps, "train_samples": int(len(X)), "val_samples": int(len(Sv)),
                   "state_dim": 18, "action_dim": 6, "dt": 0.004}, f, ensure_ascii=False, indent=1)
    print("\n导出 %s（%.2f MB）" % (a.out, os.path.getsize(a.out) / 1e6))


_W = {}


def sd_w0(model):
    return model.net[0].weight.detach().cpu().numpy().T


def sd_b0(model):
    return model.net[0].bias.detach().cpu().numpy()


def sd_w1(model):
    return model.net[2].weight.detach().cpu().numpy().T


def sd_b1(model):
    return model.net[2].bias.detach().cpu().numpy()


def sd_w2(model):
    return model.net[4].weight.detach().cpu().numpy().T


def sd_b2(model):
    return model.net[4].bias.detach().cpu().numpy()


if __name__ == "__main__":
    main()
