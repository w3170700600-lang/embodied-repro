# -*- coding: utf-8 -*-
"""分类搬取任务的评测脚本。

两种模式：

    --selftest        判据自检（默认）。用程序把物块直接摆到各个位置，验证
                      "进对盒 / 进错盒 / 留在桌上 / 卡在爪里" 四种判定都对，
                      并打印混淆矩阵。不依赖任何控制器，用来确认评测口径可信。

    --expert N        用 IK 专家控制器跑 N 轮。**目前不可用**：专家卡在夹爪
                      夹持标定上（见 README 的"已知问题"），仅作占位与调试入口。

    --policy PATH     预留：加载 LeRobot 策略，接口是
                      obs={"image": HxWx3 uint8, "qpos_deg": 6 维} → act 6 维（度）。

用法：
    D:/mujoco-env/Scripts/python.exe eval_sort.py
    D:/mujoco-env/Scripts/python.exe eval_sort.py --video
"""
import argparse
import os
import sys

import mujoco
import numpy as np

from sort_env import BIN_X, BIN_Y, BIN_H, COLORS, SortEnv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def place_block(env, color, xyz, settle=40):
    """把某个物块直接放到指定位置并让它静下来（仅用于判据自检）。"""
    a = env.qadr[color]
    env.data.qpos[a:a + 3] = xyz
    env.data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    q = env.get_q_deg()
    for _ in range(settle):
        env.set_action_deg(q)
        env.step()


def print_matrix(m, cols):
    print("        落到→ " + "".join(f"{c:>8s}" for c in cols))
    for i, c in enumerate(COLORS):
        print(f"  真值 {c:6s} " + "".join(f"{v:8d}" for v in m[i]))


def selftest():
    """每个用例都用全新环境，避免上一个用例的物块占着盒子。"""
    cases = [
        # (说明, 摆法, 期望每块落点)
        ("全部放对", [("red", "red"), ("green", "green"), ("blue", "blue")],
         {"red": "red", "green": "green", "blue": "blue"}, True),
        ("红块放进蓝盒（蓝块留桌上）", [("red", "blue"), ("green", "green")],
         {"red": "blue", "green": "green", "blue": "table"}, False),
        ("蓝块留在桌上", [("red", "red"), ("green", "green")],
         {"red": "red", "green": "green", "blue": "table"}, False),
        ("全部没动", [], {"red": "table", "green": "table", "blue": "table"}, False),
    ]

    ok_all = True
    for name, setup, expect, expect_ok in cases:
        env = SortEnv()
        env.reset(seed=0)
        for color, bin_name in setup:
            place_block(env, color, [BIN_X[bin_name], BIN_Y, 0.02])
        dest, correct, ok = env.check()
        good = all(dest[c] == expect[c] for c in COLORS) and ok == expect_ok
        print(f"\n[{name}]  {'通过' if good else '未通过'}")
        print("  判定:", dest)
        print("  期望:", expect, " 全对期望:", expect_ok, " 实得:", ok)
        if not good:
            ok_all = False

    # 卡在爪里：先把手臂抬起来，再把物块放到捏合点上
    from expert_ik import IKExpert
    env = SortEnv()
    env.reset(seed=0)
    ex = IKExpert(env)
    ex.move_to([0.20, -0.10, 0.16], ticks=24)   # 用 IK 把捏合点抬到盒沿以上
    tip = env.tip_pos().copy()
    print(f"  （抬到 tip z={tip[2]:.3f} m）")
    env.model.opt.gravity[:] = 0          # 关重力，物块才会"停"在爪里而不是掉下去
    place_block(env, "green", tip, settle=1)
    dest, correct, ok = env.check()
    good = dest["green"] == "jaws" and not ok
    print(f"\n[绿块卡在爪里]  {'通过' if good else '未通过'}")
    print("  判定:", dest, " 期望 green=jaws")
    if not good:
        ok_all = False

    print("\n判据自检:", "通过" if ok_all else "未通过")
    return 0 if ok_all else 1


def run_expert(n=1, video=False):
    from expert_ik import IKExpert

    env = SortEnv()
    ex = IKExpert(env)
    results = []
    for i in range(n):
        env.reset(seed=i)
        ex.run_sort()
        dest, correct, ok = env.check()
        results.append(ok)
        print(f"第 {i+1} 轮: {dest}  全对={ok}")
    print(f"\n专家成功率 {sum(results)}/{n}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", type=int, default=0, help="用 IK 专家跑 N 轮（当前不可用）")
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    if a.expert > 0:
        return run_expert(a.expert, a.video)
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
