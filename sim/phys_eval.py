# -*- coding: utf-8 -*-
"""批量成功率统计：随机种子跑 N 条物理 pick-and-place，统计成功率与失败模式。

跑法：D:/mujoco-env/Scripts/python.exe phys_eval.py --n 30
"""
import argparse
import collections
import time

from demo_multi import COLORS
from phys_demo import run_retry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=1000)
    a = ap.parse_args()

    rows, t0 = [], time.time()
    for i in range(a.n):
        tgt = COLORS[i % 3]
        res = run_retry(tgt, a.seed0 + i)
        rows.append(res)
        print("%2d  %-5s seed=%-5d %s  接触%2d 推移%5.1fmm 抬升%+6.1fmm 落盒%5.1fmm 误碰%5.1fmm 第%d次成功(%s)  [%.1fs]"
              % (i + 1, tgt, a.seed0 + i, "✓" if res["ok"] else "✗",
                 res["contacts"], res["grasp_push_mm"], res["lift_mm"],
                 res["bin_err_mm"], res["knock_mm"], res["attempt"], res.get("plan", "-"),
                 time.time() - t0), flush=True)

    n_ok = sum(1 for r in rows if r["ok"])
    print("\n==== 汇总 %d 条，用时 %.1f 分钟 ====" % (len(rows), (time.time() - t0) / 60))
    print("成功率 %d/%d = %.0f%%" % (n_ok, len(rows), 100 * n_ok / len(rows)))
    print("失败模式:", dict(collections.Counter(r["reason"] for r in rows if not r["ok"])))
    okr = [r for r in rows if r["ok"]]
    if okr:
        print("成功样本：接触 %.0f-%.0f 个 | 抬升 %.0f-%.0fmm | 落盒偏差 中位 %.1fmm 最大 %.1fmm"
              % (min(r["contacts"] for r in okr), max(r["contacts"] for r in okr),
                 min(r["lift_mm"] for r in okr), max(r["lift_mm"] for r in okr),
                 sorted(r["bin_err_mm"] for r in okr)[len(okr) // 2],
                 max(r["bin_err_mm"] for r in okr)))
    for c in COLORS:
        sub = [r for r in rows if r["target"] == c]
        print("  %-5s 成功 %d/%d" % (c, sum(1 for r in sub if r["ok"]), len(sub)))


if __name__ == "__main__":
    main()
