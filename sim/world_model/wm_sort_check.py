# -*- coding: utf-8 -*-
"""把分类搬取(sort)接上世界模型：检验"预演能不能预判方块会进哪个盒"。

为什么单独做这一段
------------------
分类搬取的抓取环节还没打通（eval_sort.py 自述"专家卡在夹持标定上"），
所以这里不假装能抓，而是只验证任务里**最有决策价值的一段**：
    方块在盒子上方被松开后，会落进哪个盒？

做法：把目标方块摆到指定位置（可带初速度），机械臂保持不动、夹爪张开，
用世界模型预演 30 步判"进哪个盒"，再用 MuJoCo 真值跑同样 30 步对账。

跑法：
    D:/mujoco-env/Scripts/python.exe world_model/wm_sort_check.py
"""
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
from wm_model import WorldModel, CUBE_P

SCENE = "so101/scene_sort_slide_flat.xml"
COLORS = ["red", "green", "blue"]
BIN_X = {"red": 0.150, "green": 0.225, "blue": 0.300}
BIN_Y = -0.235
BIN_HALF = 0.030
BIN_H = 0.025
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

# (说明, 颜色, 摆位, 初速度 m/s, 期望落点)
CASES = [
    ("红块在红盒上方", "red", [0.150, -0.235, 0.050], (0.0, 0.0), "red"),
    ("红块在绿盒上方", "red", [0.225, -0.235, 0.050], (0.0, 0.0), "green"),
    ("红块在蓝盒上方", "red", [0.300, -0.235, 0.050], (0.0, 0.0), "blue"),
    ("红块在桌上", "red", [0.220, -0.100, 0.017], (0.0, 0.0), "table"),
    ("红盒上方+朝绿盒初速", "red", [0.150, -0.235, 0.050], (0.30, 0.0), "?"),
]


def dof_ids(sim):
    m = sim.model
    return [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS]


def read_state(sim, dofs, color):
    """19 维：臂 5 角/5 角速 + slide/速度 + **目标方块** 位置3+四元数4。"""
    m, d = sim.model, sim.data
    q = np.rad2deg(d.qpos[sim.qid[:5]])
    dq = np.rad2deg(d.qvel[dofs[:5]])
    slide = float(d.qpos[sim.qid[5]])
    sdq = float(d.qvel[dofs[5]])
    a = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % color)]
    da = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % color)]
    cube = np.concatenate([d.qpos[a:a + 3], d.qpos[a + 3:a + 7], d.qvel[da:da + 3]])
    return np.concatenate([q, dq, [slide, sdq], cube]).astype(np.float32)


def set_block(sim, color, xyz, vel=(0.0, 0.0)):
    a = sim.model.jnt_qposadr[
        mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "block_%s_free" % color)]
    sim.data.qpos[a:a + 3] = xyz
    sim.data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    sim.data.qvel[a:a + 3] = [vel[0], vel[1], 0.0]
    mujoco.mj_forward(sim.model, sim.data)
    return a


def bin_of(p):
    """落点判盒：中心在盒内壁范围内且低于盒沿。"""
    if p[2] < BIN_H + 0.012:
        for c in COLORS:
            if abs(p[0] - BIN_X[c]) < BIN_HALF and abs(p[1] - BIN_Y) < BIN_HALF:
                return c
    return "table"


def main():
    sim = SlideSim(SCENE)
    dofs = dof_ids(sim)
    wm = WorldModel(os.path.join(HERE, "model_sort.npz"))
    steps = 30

    print("用例                    期望    预演判   真值判   预演-真值 XY 误差")
    ok_pred = ok_true = ok_agree = 0
    for name, color, xyz, vel, expect in CASES:
        sim.reset(A.ARM0, 0.018)                      # 臂在起始姿态、夹爪合拢
        set_block(sim, color, xyz, vel)
        s0 = read_state(sim, dofs, color)

        # 动作：臂保持不动，夹爪在 30 步内张开到 32mm
        acts = np.zeros((steps, 6), np.float32)
        acts[:, :5] = s0[:5]
        acts[:, 5] = np.linspace(s0[10], 0.032, steps)

        pred = wm.rollout(s0, acts)
        p_pred = pred[-1, CUBE_P]

        for i in range(steps):                        # MuJoCo 真值
            sim.cmd(acts[i, :5], float(acts[i, 5]))
            sim.step()
        p_true = read_state(sim, dofs, color)[CUBE_P]

        d_pred, d_true = bin_of(p_pred), bin_of(p_true)
        err = float(np.linalg.norm(p_pred[:2] - p_true[:2])) * 1000
        ok_pred += (d_pred == expect)
        ok_true += (d_true == expect)
        ok_agree += (d_pred == d_true)
        print("%-22s %5s  %5s   %5s   %7.1f mm" % (name, expect, d_pred, d_true, err))

    n = len(CASES)
    print("\n预演判对 %d/%d   真值判对 %d/%d   预演与真值一致 %d/%d" %
          (ok_pred, n, ok_true, n, ok_agree, n))
    print("注：第 5 条带水平初速度，用于检验模型能否预判'惯性漂移'。")


if __name__ == "__main__":
    main()
