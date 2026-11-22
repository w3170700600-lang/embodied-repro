# -*- coding: utf-8 -*-
"""采集"方块被撞后自由滑行"的数据。

为什么必须单独采：现有两份数据都不含这个分布——
  · explore.npz：随机动作驱动机械臂，方块偶尔被碰，但没有完整的"滑行→减速→停止"过程
  · grasp.npz：方块被抓着走，相对桌面几乎不动
所以 WM 在滑行段的预测误差高达 241mm（比"线性外推"的 586mm 好，但离可用差得远）。

场景：夹爪高速撞方块 → 立刻退开 → 方块靠摩擦滑行几百步。全程记录 18 维状态 + 动作。
"""
import argparse
import os
import random

import mujoco
import numpy as np

import stack_demo as SD
from demo_multi import CUBE_HALF
from demo_smooth import HOME, Robot

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = "so101/scene_stack.xml"


def state18(r, d, qadr, dj):
    q = np.rad2deg([d.qpos[r.qa[n]] for n in ARM])
    dq = np.rad2deg([d.qvel[r.qa[n]] for n in ARM])
    return np.concatenate([q, dq,
                           [np.rad2deg(d.qpos[r.qa["gripper"]]),
                            np.rad2deg(d.qvel[r.qa["gripper"]])],
                           d.qpos[qadr:qadr + 3],
                           d.qvel[dj:dj + 3]]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--half", type=float, default=0.015, help="方块半宽（米）")
    ap.add_argument("--out", default="out/wm_slide")
    a = ap.parse_args()

    r = Robot(SCENE)
    m, d = r.m, r.d
    m.opt.timestep = SD.DT
    cj = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")]
    dj = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_red_free")]

    HALF = a.half
    for c in ("red", "green"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_%s_geom" % c)
        if gid >= 0:
            m.geom_size[gid] = [HALF, HALF, HALF]
    print("方块半宽 %.0fmm" % (HALF * 1000))

    S, A, E = [], [], []
    for ep in range(a.n):
        rng = random.Random(3000 + ep)
        x0 = rng.uniform(0.225, 0.300)
        y0 = rng.uniform(-0.135, -0.105)
        # 既要"撞动了"也要"撞了但基本没动"——否则模型会学到「有撞击动作就会滑出去」
        # 这种虚假关联。实测缺这类样本时，撞得轻的方块明明没动，WM 也会预测它跑 50mm。
        if rng.random() < 0.45:
            speed_n = int(rng.randint(35, 55))          # 重撞
            hit_dy = rng.uniform(0.010, 0.014)
        else:
            speed_n = int(rng.randint(90, 190))         # 轻推/几乎没推动
            hit_dy = rng.uniform(0.016, 0.026)

        mujoco.mj_resetData(m, d)
        d.qpos[qadr:qadr + 3] = [x0, y0, HALF]
        d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
        r.set_arm(np.zeros(5))
        d.qpos[r.qa["gripper"]] = SD.SHUT      # 闭合的爪当"撞针"，接触面小
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)

        def solve(xy, z):
            r.set_arm(HOME)
            d.qpos[r.qa["gripper"]] = SD.SHUT
            mujoco.mj_forward(m, d)
            return r.ik_site(np.array([xy[0], xy[1], z]), theta=SD.SHUT)

        back = solve((x0, y0 - 0.060), HALF + 0.055)
        low = solve((x0, y0 - 0.060), HALF)
        hit = solve((x0, y0 - hit_dy), HALF)
        away = solve((x0, y0 - 0.060), HALF + 0.110)

        segs = [(r.arm_deg(), back, 300, SD.SHUT, SD.SHUT),
                (back, low, 200, SD.SHUT, SD.SHUT),
                (low, hit, speed_n, SD.SHUT, SD.SHUT),    # 撞
                (hit, away, 180, SD.SHUT, SD.SHUT),       # 退开
                (away, away, 620, SD.SHUT, SD.SHUT)]      # 静置，让方块滑完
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
                    E.append(ep)
        if (ep + 1) % 20 == 0:
            print("  已采 %d/%d 集，%d 条" % (ep + 1, a.n, len(S)), flush=True)

    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "slide.npz"),
                        states=np.array(S, np.float32), actions=np.array(A, np.float32),
                        episode=np.array(E, np.int32), dt=0.004)
    print("完成 %d 条 / %d 集" % (len(S), a.n))


if __name__ == "__main__":
    main()
