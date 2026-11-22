# -*- coding: utf-8 -*-
"""SO-101 的 MuJoCo 环境封装：和真机同构的接口。

设计原则：**接口对齐真机**，这样以后把策略从真机搬到仿真（或反过来）只换一行。
    - 关节顺序：shoulder_pan → shoulder_lift → elbow_flex → wrist_flex → wrist_roll → gripper
    - 单位：对外用**度**（和 LeRobot 数据集、和真机命令一致），内部用弧度
    - 控制频率：30 Hz（真机就是 30fps）
    - 限幅：max_relative_target=10°，和真机 persistent_trial.py 一致

用法：
    from sim_env import SO101Sim
    env = SO101Sim()
    env.reset(q_deg=[5,-101,90,73,-16,3])
    for _ in range(30):
        env.set_action_deg([5,-101,90,73,-16,3])
        env.step()
    img = env.render()          # 480x640x3 uint8, RGB
"""
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "so101", "scene_task.xml")

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
START_POSE_DEG = [5.0, -101.0, 90.0, 73.0, -16.0, 3.0]   # 真机起始姿态
CUBE_FREE_JOINT = "cube_free"


class SO101Sim:
    def __init__(self, scene=SCENE, fps=30, substeps=10, width=640, height=480):
        self.model = mujoco.MjModel.from_xml_path(scene)
        self.data = mujoco.MjData(self.model)
        self.fps = fps
        self.substeps = substeps
        self.model.opt.timestep = 1.0 / (fps * substeps)   # 每步正好 1/fps 秒
        self.width, self.height = width, height

        self.act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS
        ]
        assert all(i >= 0 for i in self.act_ids), "执行器名字对不上"
        self.qpos_ids = [
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in JOINTS
        ]
        # 单方块场景有这个 freejoint；分类场景叫 block_*_free，用 free_qadr() 查
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, CUBE_FREE_JOINT)
        self.cube_qadr = self.model.jnt_qposadr[cid] if cid >= 0 else None

        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.max_rel = 10.0        # 度，单步限幅，和真机一致
        # 显式调用本类的方法：子类（SortEnv）的 reset 会用到子类自己还没初始化的字段
        SO101Sim.reset(self)

    # ---------- 状态 ----------
    def reset(self, q_deg=None, cube_xyz=None):
        mujoco.mj_resetData(self.model, self.data)
        q = np.array(START_POSE_DEG if q_deg is None else q_deg, float)
        self.data.qpos[self.qpos_ids] = np.deg2rad(q)
        self.data.ctrl[self.act_ids] = np.deg2rad(q)
        if cube_xyz is not None and self.cube_qadr is not None:
            self.data.qpos[self.cube_qadr:self.cube_qadr + 3] = cube_xyz
        mujoco.mj_forward(self.model, self.data)
        self.last_target = q.copy()
        return self.get_q_deg()

    def get_q_deg(self):
        return np.rad2deg(self.data.qpos[self.qpos_ids]).copy()

    def cube_pos(self):
        return self.data.qpos[self.cube_qadr:self.cube_qadr + 3].copy()

    def free_qadr(self, joint_name):
        """按名字取 freejoint 的 qpos 起始下标（位置 3 + 四元数 4）。"""
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            raise KeyError(f"没有这个关节: {joint_name}")
        return int(self.model.jnt_qposadr[jid])

    def body_pos(self, qadr):
        return self.data.qpos[qadr:qadr + 3].copy()

    def tip_pos(self):
        """夹爪捏合点（官方模型里的 gripperframe site）的世界坐标，米。"""
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        return self.data.site_xpos[sid].copy()

    # ---------- 控制 ----------
    def set_action_deg(self, target_deg, clamp=True):
        """写入目标关节角（度）。默认按 max_relative_target 限幅，和真机行为一致。"""
        tgt = np.array(target_deg, float)
        if clamp:
            cur = self.get_q_deg()
            tgt = cur + np.clip(tgt - cur, -self.max_rel, self.max_rel)
        self.last_target = tgt.copy()
        self.data.ctrl[self.act_ids] = np.deg2rad(tgt)
        return tgt

    def step(self, n=1):
        for _ in range(n):
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)
        return self.get_q_deg()

    # ---------- 观测 ----------
    def render(self, camera="front"):
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()


if __name__ == "__main__":
    import cv2

    env = SO101Sim()
    print("nq", env.model.nq, "nu", env.model.nu)
    print("起始关节角(度)", np.round(env.get_q_deg(), 1))
    print("捏合点(米)", np.round(env.tip_pos(), 3), " 方块(米)", np.round(env.cube_pos(), 3))
    for _ in range(60):                      # 保持 2 秒让方块落到桌面
        env.set_action_deg(env.get_q_deg())
        env.step()
    print("2 秒后 方块 z = %.4f m" % env.cube_pos()[2])
    img = env.render()
    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "init_view.png"), img[:, :, ::-1])
    print("已存", os.path.join(out, "init_view.png"), "画面均值 %.1f" % img.mean())
    env.close()
