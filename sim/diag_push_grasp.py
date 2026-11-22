# -*- coding: utf-8 -*-
"""闭环验证：推方块 → 预测落点 → 追上去抓。

这是 B 路线（部分可观测）的第一个端到端任务：
  推完方块后机械臂必须抬起退开（否则挡住路径），这段耗时 0.6 秒；
  方块在这段时间里滑出 42mm。「拿着推完瞬间的位置去抓」会偏 17mm，
  超过 15mm 抓取容差 —— 这就是真实的失败。
  世界模型能从"刚被撞、还带着速度"的状态递推出最终停在哪（误差 1.9mm）。

三种方法各跑一遍独立的仿真（同样的初始条件），对比抓取成功率。
"""
import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot
from world_model.wm18 import WorldModel18

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = "so101/scene_stack.xml"
SETTLE = 150          # 预测 150 个 WM 步 = 0.6s（方块滑停的时间尺度）


def state18(r, d, qadr, dj):
    q = np.rad2deg([d.qpos[r.qa[n]] for n in ARM])
    dq = np.rad2deg([d.qvel[r.qa[n]] for n in ARM])
    return np.concatenate([q, dq,
                           [np.rad2deg(d.qpos[r.qa["gripper"]]),
                            np.rad2deg(d.qvel[r.qa["gripper"]])],
                           d.qpos[qadr:qadr + 3],
                           d.qvel[dj:dj + 3]]).astype(np.float32)


def do_push(r, cj, qadr, dj, x0, y0, speed_n=55):
    """撞一下并退开，返回 (s0, acts, i_hit)。方块此时还在滑。"""
    m, d = r.m, r.d
    mujoco.mj_resetData(m, d)
    d.qpos[qadr:qadr + 3] = [x0, y0, CUBE_HALF]
    d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
    r.set_arm(np.zeros(5))
    d.qpos[r.qa["gripper"]] = SD.SHUT
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    def solve(xy, z):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SD.SHUT
        mujoco.mj_forward(m, d)
        return r.ik_site(np.array([xy[0], xy[1], z]), theta=SD.SHUT)

    back = solve((x0, y0 - 0.060), CUBE_HALF + 0.055)
    low = solve((x0, y0 - 0.060), CUBE_HALF)
    hit = solve((x0, y0 - 0.012), CUBE_HALF)
    away = solve((x0, y0 - 0.060), CUBE_HALF + 0.110)

    segs = [(r.arm_deg(), back, 300, SD.SHUT, SD.SHUT),
            (back, low, 240, SD.SHUT, SD.SHUT),
            (low, hit, speed_n, SD.SHUT, SD.SHUT),
            (hit, away, 200, SD.SHUT, SD.SHUT)]
    S, A, seg_end = [], [], []
    for p0, p1, n, g0, g1 in segs:
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
            if k % 2 == 0:
                S.append(state18(r, d, qadr, dj))
                A.append(np.concatenate([[np.rad2deg(d.ctrl[cj[nm]]) for nm in ARM],
                                         [np.rad2deg(d.ctrl[cj["gripper"]])]]))
        seg_end.append(len(S))
    return np.array(S[seg_end[2]], np.float64), np.array(A[seg_end[2]:], np.float32)


def grab_at(r, cj, qadr, xy):
    """在 xy 处抓一次并提起，返回是否抓起。"""
    m, d = r.m, r.d
    tg = np.array([xy[0], xy[1], CUBE_HALF])

    def solve(dz, th=None):
        r.set_arm(HOME)
        d.qpos[r.qa["gripper"]] = SD.SHUT if th is None else th
        mujoco.mj_forward(m, d)
        return r.ik_site(tg + np.array([0, 0, dz]), theta=th)

    above = solve(0.085, SD.OPEN)
    grasp = solve(-0.004, SD.OPEN)
    lift = solve(0.095)
    segs = [(r.arm_deg(), above, 300, SD.OPEN, SD.OPEN),
            (above, above, 150, SD.OPEN, SD.OPEN),
            (above, grasp, 420, SD.OPEN, SD.OPEN),
            (grasp, grasp, 200, SD.OPEN, SD.OPEN),
            (grasp, grasp, 420, SD.OPEN, SD.SHUT),
            (grasp, lift, 380, SD.SHUT, SD.SHUT)]
    for p0, p1, n, g0, g1 in segs:
        for k in range(n):
            t = SD.ease((k + 1) / n)
            for j, nm in enumerate(ARM):
                d.ctrl[cj[nm]] = np.deg2rad(p0[j] + (p1[j] - p0[j]) * t)
            d.ctrl[cj["gripper"]] = g0 + (g1 - g0) * t
            mujoco.mj_step(m, d)
    return bool(d.qpos[qadr + 2] > CUBE_HALF + 0.02)


def main():
    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = SD.DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")]
    dj = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")]
    wm = WorldModel18("world_model/model_hinge3.npz")

    cases = [(0.250, -0.140), (0.235, -0.125), (0.265, -0.115),
             (0.245, -0.150), (0.275, -0.140)]
    methods = ("零阶保持", "线性外推", "世界模型")
    score = {k: 0 for k in methods}
    print("  %-6s %-10s %-28s %s" % ("位置", "实际滑行", "各方法的落点误差(mm)", "抓取结果"))
    for x0, y0 in cases:
        errs, oks = {}, {}
        for mi, name in enumerate(methods):
            s0, acts = do_push(r, cj, qadr, dj, x0, y0)
            t0 = s0[12:15].copy()
            if name == "零阶保持":
                pred = t0
            elif name == "线性外推":
                pred = t0 + s0[15:18] * 0.004 * SETTLE
            else:
                # 速度门控：撞击后方块几乎没获得速度 → 它根本没动，零阶保持最准。
                # WM 只负责"方块确实在滑"的情况（训练数据里全是这类，没见过"没撞动"）。
                # 实测缺这个门控时，方块明明只滑 0.6mm，WM 会预测它跑 50mm。
                v0 = float(np.linalg.norm(s0[15:18]))
                if v0 < 0.06:
                    pred = t0
                else:
                    pad = np.repeat(acts[-1:], max(0, SETTLE - len(acts)), axis=0)
                    seq = np.concatenate([acts, pad])[:SETTLE]
                    s = s0.copy()
                    for a in seq:
                        s = wm.step(s, a)
                    pred = s[12:15]
            # 等方块彻底停下，再按预测位置抓
            for _ in range(SETTLE * 2):
                mujoco.mj_step(m, d)
            truth = d.qpos[qadr:qadr + 3].copy()
            errs[name] = float(np.linalg.norm(pred[:2] - truth[:2]) * 1000)
            oks[name] = grab_at(r, cj, qadr, pred[:2])
            score[name] += oks[name]
        moved = float(np.linalg.norm(truth[:2] - np.array([x0, y0])) * 1000)
        print("  (%.3f,%.3f) %5.1fmm  %s  %s"
              % (x0, y0, moved,
                 " ".join("%s:%5.1f%s" % (n[:2], errs[n], "✓" if oks[n] else "✗") for n in methods),
                 ""), flush=True)

    print("\n==== 抓取成功率（5 个位置 × 3 方法）====")
    for n in methods:
        print("  %-10s %d/5" % (n, score[n]))


if __name__ == "__main__":
    main()
