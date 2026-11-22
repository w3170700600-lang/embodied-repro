"""保持"位置 + 工具朝向"的 5 自由度 IK。

为什么需要
----------
`move_site` 只解前 3 个关节（肩/肘），腕部角度冻结。可 6 轴臂的关节是串起来的：
底座一转，工具坐标系的朝向就整体转了。实测抬升 10mm 的过程中，这一项让夹爪
倾斜了 7°，方块被带着翻倒、脱手。

这里用数值雅可比同时约束：
    · 末端位置 3 个分量（gripperframe 站点）
    · 工具**完整姿态** 3 个分量（三根轴一起，用叉乘和作为小角度误差）
只有锁住完整姿态才行：只锁 +x 轴的话，剩下的"绕指轴自转"没人管，
实测抬升过程中爪子绕指轴转了 120°，夹爪直接转出了方块。
5 个关节对 6 个约束是超定的，靠 DLS 求最小二乘 + 外层迭代补偿位置误差。
"""
import numpy as np
import mujoco

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


class ToolIK:
    def __init__(self, sim, site="gripperframe"):
        self.sim = sim
        self.m = sim.model
        self.d = sim.data
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, site)
        self.dof = [self.m.jnt_dofadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                    for n in ARM]
        # 每推进一小段就回调一次，方便外部（GUI）实时刷新画面
        self.on_step = None
        # **独立的草稿 data**：IK 要反复把候选关节角写进去做前向。
        # 早先直接写 self.d（就是正在跑的那份仿真状态），每解一次 IK 就把机械臂
        # "瞬移"到解上，实测单次跳变最大 14.3°、一个下降段里 >1° 的瞬移 536 次，
        # 画面看起来就是剧烈抖动，而且下一帧物理从被改写过的状态继续积分。
        self.scratch = mujoco.MjData(self.m)
        self._prev_ok = None
        # 关节真实限位（度）。**必须夹住**：wrist_flex 上限只有 95°，
        # 而"抬高 70mm"这个目标需要 104°，超出后伺服一直顶在限位上，
        # 求解器为了满足限位约束给整条臂反向冲量 —— 这是"抖"的第二个来源。
        rng = np.array([self.m.jnt_range[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                        for n in ARM])
        self.lo = np.rad2deg(rng[:, 0])
        self.hi = np.rad2deg(rng[:, 1])

    def fk(self, arm_deg, slide):
        """在**草稿 data** 上前向，绝不碰正在跑的仿真状态。"""
        d = self.scratch
        d.qpos[self.sim.qid[:5]] = np.deg2rad(arm_deg)
        d.qpos[self.sim.qid[5]] = slide
        mujoco.mj_forward(self.m, d)
        return (d.site_xpos[self.sid].copy(),
                d.site_xmat[self.sid].reshape(3, 3).copy())

    def solve(self, target, R_target, seed_arm, slide, iters=150,
              tol_pos=4e-4, tol_ax=0.01, w_ax=0.25, lam=3e-3, step_max=0.06,
              max_dev=25.0):
        """解 IK，**并且锁在当前构型附近**。

        早先的版本有两个致命问题，画面表现就是"整条臂乱抖"：
          1. 阻尼 λ=3e-4 太小。J 是 6×5（超定），J·Jᵀ 接近奇异，最小二乘步长会炸，
             方向也不可信 → 解沿零空间漂移，最后跑到完全不同的分支
             （实测下降段里 shoulder_lift 从 −47° 跳到 +76°、wrist_roll 到 −157°）。
          2. 没有"留在原分支"的约束。同一个末端位姿在 5 自由度臂上有多个解，
             每次重解都可能换一个，于是相邻两帧下发的手臂姿态天差地别。
        现在：λ 提到 3e-3、每步最多 3.4°、加零空间回拉（把 q 拉回 seed 方向）、
        并且把解硬性限制在 seed ±max_dev 以内。
        """
        m, d = self.m, self.scratch
        q0 = np.array(seed_arm, float, copy=True)
        q = q0.copy()
        R_target = np.asarray(R_target, float)
        Jp = np.zeros((3, m.nv))
        Jr = np.zeros((3, m.nv))
        n = q.size
        Jpinv = None
        for _ in range(iters):
            pos, R = self.fk(q, slide)
            e_pos = np.asarray(target, float) - pos
            e_ax = 0.5 * (np.cross(R[:, 0], R_target[:, 0])
                          + np.cross(R[:, 1], R_target[:, 1])
                          + np.cross(R[:, 2], R_target[:, 2]))
            if np.linalg.norm(e_pos) < tol_pos and np.linalg.norm(e_ax) < tol_ax:
                break
            mujoco.mj_jacSite(m, d, Jp, Jr, self.sid)
            J = np.vstack([Jp[:, self.dof], w_ax * Jr[:, self.dof]])
            e = np.concatenate([e_pos, w_ax * e_ax])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(J.shape[0]), e)
            # 零空间：把关节往 seed 拉，防止换分支
            Jpinv = np.linalg.pinv(J, rcond=1e-3)
            null = np.eye(n) - Jpinv @ J
            dq = dq + null @ (np.deg2rad(q0 - q) * 0.12)
            mx = np.abs(dq).max()
            if mx > step_max:
                dq *= step_max / mx
            q = q + np.rad2deg(dq)
            q = np.clip(q, q0 - max_dev, q0 + max_dev)     # 不许离开当前构型太远
            q = np.clip(q, self.lo, self.hi)               # 也不许超出关节行程
        pos, R = self.fk(q, slide)
        e_ax = 0.5 * (np.cross(R[:, 0], R_target[:, 0])
                      + np.cross(R[:, 1], R_target[:, 1])
                      + np.cross(R[:, 2], R_target[:, 2]))
        return q, float(np.linalg.norm(np.asarray(target, float) - pos)), float(np.linalg.norm(e_ax))

    def reach(self, target, R_target, seed_arm, slide):
        """只回答"够不够得着"：返回残差（米）。用于选悬停高度。"""
        q, e, _ = self.solve(target, R_target, seed_arm, slide,
                             max_dev=120.0, tol_pos=2e-4)
        return float(e)

    def move(self, sim, target, R_target, slide, ticks=24, rounds=3, tol=0.0008):
        """闭环移动到 target（每轮按实测误差修正目标，吃掉伺服稳态误差）。"""
        arm = np.rad2deg(self.d.qpos[self.sim.qid[:5]]).copy()
        tgt = np.asarray(target, float).copy()
        for _ in range(rounds):
            arm_new, ep, ea = self.solve(tgt, R_target, arm, slide)
            # 解如果离当前构型太远（换分支），宁可用上一步的目标，也不要让手臂大甩
            if np.abs(arm_new - arm).max() > 12.0 and self._prev_ok is not None:
                arm_new = arm + np.clip(arm_new - arm, -12.0, 12.0)
            self._prev_ok = arm_new.copy()
            arm = arm_new
            for _ in range(ticks):
                sim.cmd(arm, slide)
                sim.step()
                if self.on_step is not None:
                    self.on_step()
            pos, _ = self.fk(np.rad2deg(self.d.qpos[self.sim.qid[:5]]), slide)
            err = np.asarray(target, float) - pos
            if np.linalg.norm(err) < tol:
                break
            tgt = tgt + err
        return arm, float(np.linalg.norm(np.asarray(target, float) - pos))
