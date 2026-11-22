# -*- coding: utf-8 -*-
"""一个基于 IK 的"专家控制器"，用来证明分类搬取任务在仿真里是可解的。

为什么需要它：
    光有场景和判据，无法区分"任务本身不可解"和"策略不行"。有了这个专家，
    先跑一遍拿到参考成功率（应该接近 100%），后面策略低于这个数才是策略的问题。
    它同时充当 `eval_sort.py` 的冒烟测试。

IK 做法：
    只解前 3 个关节（pan / lift / elbow）求末端位置，腕部两关节保持给定角度。
    3 个未知数对 3 维位置，正好定解；用阻尼最小二乘迭代，在**副本 MjData** 上算，
    不动真实状态，算完再下发目标让动力学去跟踪 —— 这样运动过程中照样有碰撞。
    注意：12 个 dof 里前 6 个是机械臂，后面是物块的 freejoint，不能碰。

用法：
    D:/mujoco-env/Scripts/python.exe expert_ik.py      # 只测可达性
"""
import os

import mujoco
import numpy as np

from sort_env import BIN_X, BIN_Y, BLOCK_HALF, COLORS, SortEnv

HERE = os.path.dirname(os.path.abspath(__file__))

# 腕部保持的角度（度）：取真机抓取姿态的中位数，保证爪口朝下
WRIST_GRASP = (73.0, -16.0)
GRIP_OPEN = 60.0
GRIP_CLOSE = 13.0
ARM_DOFS = 5          # pan/lift/elbow/wrist_flex/wrist_roll 参与 IK；只有夹爪开合固定

# 真机 56 条示范里抓取姿态的中位数 —— 用它当 IK 初值，避免收敛到"翻折穿模"的非法分支
SEED_GRASP = np.array([44.0, 45.5, -36.9, 74.1, -11.9, 13.0])


class IKExpert:
    def __init__(self, env):
        self.env = env
        self.m = env.model
        self.d = env.data
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.scratch = mujoco.MjData(self.m)      # 只用来算几何，不影响仿真
        # freejoint 的四元数默认是全 0（非法），会让 mj_forward 算出 NaN，必须置成单位四元数
        for j in range(self.m.njnt):
            if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                a = self.m.jnt_qposadr[j]
                self.scratch.qpos[a:a + 3] = [0.3, -0.2, 0.02]
                self.scratch.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        self.n_arm = 6
        # 前 3 个关节的真实限位（度）
        self.lo = np.rad2deg(self.m.jnt_range[:ARM_DOFS, 0])
        self.hi = np.rad2deg(self.m.jnt_range[:ARM_DOFS, 1])
        # 用真机抓取姿态标定工具朝向：IK 会同时对齐位置和这个朝向，
        # 否则夹爪外壳会斜着先撞上物块（实测把方块推走 25mm）
        self.calib_tool_rot(SEED_GRASP)

    # ---------- 几何 ----------
    def _site(self, q_arm, grip_deg, wrist_deg=None):
        """q_arm 是参与 IK 的 ARM_DOFS 个关节角（度），grip_deg 是夹爪开度。"""
        s = self.scratch
        q6 = list(q_arm) + [grip_deg] if len(q_arm) == 5 else list(q_arm) + list(wrist_deg) + [grip_deg]
        s.qpos[self.env.qpos_ids] = np.deg2rad(q6)
        mujoco.mj_forward(self.m, s)
        return s.site_xpos[self.sid].copy(), s

    def _tool_rot(self, q6):
        """给定 6 个关节角，返回 gripperframe 的 3x3 姿态矩阵。"""
        s = self.scratch
        s.qpos[self.env.qpos_ids] = np.deg2rad(q6)
        mujoco.mj_forward(self.m, s)
        return s.site_xmat[self.sid].reshape(3, 3).copy()

    def calib_tool_rot(self, demo_q):
        """用真机示范的抓取姿态，取它的**工具轴**当目标。

        为什么只对齐一根轴：这是 5 自由度机械臂，位置 3 + 工具轴 2 = 5 个约束，
        正好定解。要对齐完整 6D 姿态是做不到的，硬要会牺牲位置精度（实测残差 33mm）。
        """
        R = self._tool_rot(np.asarray(demo_q, float))
        self.axis_target = R[:, 2] / np.linalg.norm(R[:, 2])
        return self.axis_target

    def _solve_one(self, target, wrist_deg, grip_deg, q, iters, tol, lam, step_max):
        q[3], q[4] = np.asarray(wrist_deg, float)   # 只作为初值，IK 会改
        q[5] = grip_deg
        q[:ARM_DOFS] = np.clip(q[:ARM_DOFS], self.lo, self.hi)
        target = np.asarray(target, float)
        ax = getattr(self, "axis_target", None)
        w_ax = 0.06                       # 轴误差权重（rad 量纲，和米要配平）
        for _ in range(iters):
            pos, s = self._site(q[:ARM_DOFS], grip_deg)
            e_pos = target - pos
            if ax is not None:
                zc = s.site_xmat[self.sid].reshape(3, 3)[:, 2]
                e_ax = np.cross(zc, ax) * w_ax
                err = np.concatenate([e_pos, e_ax])
            else:
                err = e_pos
            if np.linalg.norm(e_pos) < tol:
                break
            J = np.zeros((3, self.m.nv))
            Jr = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, s, J, Jr, self.sid)
            J3 = J[:, :ARM_DOFS].copy()
            if ax is not None:
                J3 = np.vstack([J3, Jr[:, :ARM_DOFS]])
            at_hi = (q[:ARM_DOFS] >= self.hi - 1e-6)
            at_lo = (q[:ARM_DOFS] <= self.lo + 1e-6)
            dq0 = J3.T @ np.linalg.solve(J3 @ J3.T + lam * np.eye(J3.shape[0]), err)
            for i in range(ARM_DOFS):
                if (at_hi[i] and dq0[i] > 0) or (at_lo[i] and dq0[i] < 0):
                    J3[:, i] = 0.0
            if not np.any(J3):
                break
            dq = J3.T @ np.linalg.solve(J3 @ J3.T + lam * np.eye(J3.shape[0]), err)
            m = np.abs(dq).max()
            if m > step_max:
                dq *= step_max / m
            q[:ARM_DOFS] = np.clip(np.rad2deg(np.deg2rad(q[:ARM_DOFS]) + dq), self.lo, self.hi)
        pos, _ = self._site(q[:ARM_DOFS], grip_deg)
        return q, float(np.linalg.norm(target - pos))

    def solve_ik(self, target, wrist_deg=WRIST_GRASP, grip_deg=GRIP_OPEN,
                 seed=None, iters=150, tol=0.003, lam=3e-3, step_max=0.20):
        """返回 (6 个关节角(度), 残差米)。带关节限位 + 多初值，避免收敛到非法分支。"""
        seeds = [seed]
        if seed is None:
            seeds = [SEED_GRASP,                      # 真机抓取姿态（首选）
                     np.array(list(SEED_GRASP[:3]) + [WRIST_GRASP[0], WRIST_GRASP[1], grip_deg]),
                     np.array(self.env.get_q_deg())]
        best_q, best_e = None, 9e9
        for sd in seeds:
            q, e = self._solve_one(target, wrist_deg, grip_deg, np.array(sd, float),
                                   iters, tol, lam, step_max)
            if e < best_e:
                best_q, best_e = q, e
            if best_e < tol:                          # 够好了就停
                break
        return best_q, best_e

    # ---------- 动作原语 ----------
    def move_to(self, target, wrist_deg=WRIST_GRASP, grip_deg=GRIP_OPEN, ticks=22, **kw):
        """IK 求目标关节角，再让动力学跟踪 ticks 步（每步 1/30 秒）。"""
        q, err = self.solve_ik(target, wrist_deg, grip_deg, **kw)
        for _ in range(ticks):
            self.env.set_action_deg(q)
            self.env.step()
        return err

    def move_line(self, p_from, p_to, grip_deg, n=6, ticks=4):
        """笛卡尔直线分段移动。

        为什么不能只给起终点：只下发两个 IK 解、让关节插值，指尖走的是**弧线**，
        会扫过物块（实测接近位移 12~66mm）。按直线切 6 段、每段重新解 IK，
        指尖才真的走直线。
        """
        p_from = np.asarray(p_from, float)
        p_to = np.asarray(p_to, float)
        q = self.env.get_q_deg()
        for i in range(1, n + 1):
            pt = p_from + (p_to - p_from) * (i / n)
            q, _ = self.solve_ik(pt, grip_deg=grip_deg, seed=q)
            for _ in range(ticks):
                self.env.set_action_deg(q)
                self.env.step()

    def set_gripper(self, deg, ticks=14):
        q = self.env.get_q_deg()
        q[5] = deg
        for _ in range(ticks):
            self.env.set_action_deg(q)
            self.env.step()

    def pick(self, color, grasp_z=0.012, retract=0.10, lift_z=0.12):
        """抓一个物块：沿工具轴退到预抓位 → 直线插入 → 合爪 → 竖直抬起。

        真机的抓取是**从前方水平插入**（工具轴近水平），不是从上方垂直下降；
        从上方下降会让夹爪外壳先压到物块。
        """
        p = self.env.block_pos(color)
        grasp = np.array([p[0], p[1], grasp_z])
        pre = grasp - self.axis_target * retract
        self.move_to(pre, grip_deg=GRIP_OPEN, ticks=20)
        self.move_line(pre, grasp, GRIP_OPEN, n=7, ticks=4)
        self.set_gripper(GRIP_CLOSE, ticks=14)
        up = np.array([grasp[0], grasp[1], lift_z])
        self.move_line(grasp, up, GRIP_CLOSE, n=6, ticks=5)
        return np.linalg.norm(self.env.block_pos(color) - self.env.tip_pos()) < 0.045

    def place(self, color, hover=0.105, drop_z=0.048, lift_z=0.115):
        """放到对应盒子上方 → 下降 → 开爪放下 → 抬起。"""
        xy = (BIN_X[color], BIN_Y)
        self.move_to([xy[0], xy[1], hover], grip_deg=GRIP_CLOSE, ticks=24)
        self.move_to([xy[0], xy[1], drop_z], grip_deg=GRIP_CLOSE, ticks=16)
        self.set_gripper(GRIP_OPEN, ticks=14)
        self.move_to([xy[0], xy[1], lift_z], grip_deg=GRIP_OPEN, ticks=16)

    def run_sort(self, order=None):
        """完整跑一遍：逐个抓取并放进同色盒子。"""
        for c in (order or COLORS):
            self.pick(c)
            self.place(c)


if __name__ == "__main__":
    env = SortEnv()
    env.reset(seed=0)
    ex = IKExpert(env)

    targets = []
    for c in COLORS:
        p = env.block_pos(c)
        targets.append((f"抓 {c}", [p[0], p[1], 0.006]))
        targets.append((f"放 {c}", [BIN_X[c], BIN_Y, 0.048]))
    targets.append(("起始", [0.15, -0.01, 0.01]))

    print("可达性测试（残差是 IK 目标与实际的差，>10mm 说明这个点够不到）:")
    for name, t in targets:
        q, err = ex.solve_ik(t)
        flag = "OK " if err < 0.010 else "!! "
        print(f"  {flag}{name:8s} 目标 {np.round(t,3)}  残差 {err*1000:5.1f}mm")
