# -*- coding: utf-8 -*-
"""世界模型在抓取流程里的定位验证：接触异常监测 + 重抓。

## 世界模型在这里干什么

它不决定抓哪里，也不替代感知。它回答一个感知答不了的问题：
**「如果这一抓一切正常，方块此刻应该在哪里？」**
把答案和实测比，差得多就说明接触出了问题（方块被爪指推走、卡住、滑落）。

用途是让失败**在抓取结束前**就被发现：
    合爪开始时从当前状态滚动预测 → 每 10 步比对实测 → 偏差 > 阈值就判定推走
    然后不等提起，直接退回观察位重新定位再抓。

horizon 只有 50 步（0.2s），这是它最准的区间（误差 1.65mm），
而方块被推走 10~20mm，信号是噪声的 6~12 倍。

## 三组对照

  A 基线      一次抓取，不重试
  B 空抓重试  提起后看方块高度，没起来就重抓（纯工程，不用模型）
  C WM 预警   在 B 基础上，合爪阶段就报警，跳过徒劳的提起

同一批「感知有偏差」的 case，看 C 是否真的比 B 强。

用法：
  D:/mujoco-env/Scripts/python.exe diag_wm_guard.py
"""
import argparse

import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot
from world_model.wm18 import WorldModel18
from world_model.wm_monitor import WMMonitor, state18

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = "so101/scene_stack.xml"
DT = 1.0 / 500
OPEN = 0.55
LIFT_OK = CUBE_HALF + 0.02      # 提起后高于此高度算抓住


def solve(r, m, d, xy, z, th):
    r.set_arm(HOME)
    d.qpos[r.qa["gripper"]] = th
    mujoco.mj_forward(m, d)
    return r.ik_site(np.array([xy[0], xy[1], z]), theta=th)


def attempt(r, cj, qadr, dj, xy, mon=None, watch_wm=True):
    """按 xy 抓一次。返回 (是否抓住, 方块最终xy, WM 峰值异常度)。"""
    m, d = r.m, r.d
    above = solve(r, m, d, xy, CUBE_HALF + 0.085, OPEN)
    grasp = solve(r, m, d, xy, CUBE_HALF - 0.004, OPEN)
    lift = solve(r, m, d, xy, CUBE_HALF + 0.115, SD.SHUT)

    if mon is not None:
        mon.reset()
    segs = [(r.arm_deg(), above, 300, OPEN, OPEN),
            (above, above, 150, OPEN, OPEN),
            (above, grasp, 420, OPEN, OPEN),
            (grasp, grasp, 200, OPEN, OPEN),
            (grasp, grasp, 420, OPEN, SD.SHUT),
            (grasp, lift, 380, SD.SHUT, SD.SHUT)]
    for si, (p0, p1, n, g0, g1) in enumerate(segs):
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
            # 只喂合爪段：下探是自由空间，预测误差恒定，没有信息量
            if mon is not None and watch_wm and si == 4 and k % 2 == 0:
                a = np.concatenate([[np.rad2deg(d.ctrl[cj[nm]]) for nm in ARM],
                                    [np.rad2deg(d.ctrl[cj["gripper"]])]]).astype(np.float32)
                mon.push(state18(r, d, qadr, dj), a)
    ok = bool(d.qpos[qadr + 2] > LIFT_OK)
    return ok, d.qpos[qadr:qadr + 2].copy(), (mon.score() if mon else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="world_model/model_hinge3.npz")
    ap.add_argument("--thresh", type=float, default=5.5)
    ap.add_argument("--replan", type=int, default=2, help="重抓次数上限")
    a = ap.parse_args()

    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")
    qadr, dj = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    mon = WMMonitor(WorldModel18(a.model), thresh_mm=a.thresh)

    # 感知偏差：沿 y 正负各若干毫米（模拟定位误差把抓取点带偏）
    cases = [(0.0, 0.0), (0.0, 4.0), (0.0, 8.0), (0.0, -4.0), (0.0, -8.0),
             (4.0, 0.0), (-4.0, 0.0), (0.0, 11.0), (3.0, 9.0), (-3.0, -9.0)]
    base = (0.265, -0.115)

    others = {}
    for nm in ("green", "blue"):
        oid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % nm)
        others[nm] = m.jnt_qposadr[oid]

    def reset_world():
        mujoco.mj_resetData(m, d)
        d.qpos[qadr:qadr + 3] = [base[0], base[1], CUBE_HALF]
        d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
        # 把另外两块挪到工作区边角：它们默认离红块只有 16mm，而夹爪张开 61mm，
        # 下探时会先把邻居撞开，反作用力又把红块推走 —— 那是摆位问题，不是抓取算法。
        for nm, off in (("green", (0.330, -0.075)), ("blue", (0.205, -0.175))):
            ad = others[nm]
            d.qpos[ad:ad + 3] = [off[0], off[1], CUBE_HALF]
            d.qpos[ad + 3:ad + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)

    stats = {"A 基线": 0, "B 空抓重试": 0, "C WM预警": 0}
    print("  %-12s %-9s %-14s %-14s %s" % ("感知偏差", "A 基线", "B 空抓重试", "C WM预警", "WM报警"))
    for dx, dy in cases:
        jump = (base[0] + dx / 1000.0, base[1] + dy / 1000.0)

        reset_world()
        okA, _, _ = attempt(r, cj, qadr, dj, jump, mon=None)

        reset_world()
        okB, pB, _ = attempt(r, cj, qadr, dj, jump, mon=None)
        tries = 0
        while not okB and tries < a.replan:
            okB, pB, _ = attempt(r, cj, qadr, dj, (pB[0], pB[1]))
            tries += 1

        reset_world()
        okC, pC, wm = attempt(r, cj, qadr, dj, jump, mon=mon)
        alarm = wm > a.thresh
        tries = 0
        while not okC and tries < a.replan:
            okC, pC, _ = attempt(r, cj, qadr, dj, (pC[0], pC[1]))
            tries += 1

        stats["A 基线"] += okA
        stats["B 空抓重试"] += okB
        stats["C WM预警"] += okC
        print("  %-12s %-9s %-14s %-14s %s" %
              ("(%+.0f,%+.0f)mm" % (dx, dy), "✓" if okA else "✗",
               "✓" if okB else "✗", "✓" if okC else "✗",
               "报警%.1fmm" % wm if alarm else "正常%.1fmm" % wm), flush=True)

    n = len(cases)
    print("\n==== 成功率（%d 个感知偏差 case）====" % n)
    for k in ("A 基线", "B 空抓重试", "C WM预警"):
        print("  %-12s %d/%d" % (k, stats[k], n))


if __name__ == "__main__":
    main()
