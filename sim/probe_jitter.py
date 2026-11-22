# -*- coding: utf-8 -*-
"""量化"乱抖"：把动作序列跑一遍，逐步记录关节速度、跳变、接触力波动。

三个要区分的量：
  1. 跳变（teleport）：某一步 qpos 变化远超物理积分可能产生的量。来源是外部直接写 qpos。
  2. 高频抖动：关节速度的符号翻转率 + 相邻步速度差的均方根。
  3. 接触抖动：法向力逐步变化的标准差。
"""
import numpy as np
import mujoco

import auto_grasp_flat as A
import grasp_panel as P
from grasp_slide import SlideSim
from ik_tool import ToolIK


class Recorder:
    def __init__(self, sim, ik):
        self.sim = sim
        self.m, self.d = sim.model, sim.data
        self.ik = ik
        self.rows = []
        self.teleports = []          # [(发生时的行号, 跳变度数)]
        self._orig_fk = ik.fk
        ik.fk = self._fk

    def _fk(self, arm_deg, slide):
        before = self.d.qpos[self.sim.qid[:5]].copy()
        out = self._orig_fk(arm_deg, slide)
        after = self.d.qpos[self.sim.qid[:5]].copy()
        self.teleports.append((len(self.rows), float(np.abs(np.rad2deg(after - before)).max())))
        return out

    def step(self):
        q0 = self.d.qpos[self.sim.qid[:5]].copy()
        v0 = self.d.qvel[: self.m.nv].copy()
        self.sim.step()
        q1 = self.d.qpos[self.sim.qid[:5]].copy()
        v1 = self.d.qvel[: self.m.nv].copy()
        self.rows.append((q1, v1, q0, v0, A.cube_pos(self.sim).copy(),
                          self._pad_force()))

    def _pad_force(self):
        m, d = self.m, self.d
        tot = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or ""
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or ""
            if "cube" not in b1 + b2:
                continue
            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f6)
            tot += abs(f6[0])
        return tot

    def report(self, name):
        if not self.rows:
            print(f"{name}: 没有数据")
            return
        V = np.array([r[1][self._armdofs()] for r in self.rows])      # (N, 5)
        F = np.array([r[5] for r in self.rows])
        C = np.array([r[4] for r in self.rows])
        # 速度符号翻转率（只看明显运动的）
        spd = np.abs(V)
        flips = 0
        tot = 0
        for j in range(V.shape[1]):
            s = np.sign(V[:, j])
            mask = spd[:, j] > 0.05
            if mask.sum() < 3:
                continue
            prev = s[mask][0]
            for x in s[mask][1:]:
                if x != prev and x != 0:
                    flips += 1
                    prev = x
                tot += 1
        jerk = np.abs(np.diff(V, axis=0)).max(axis=0) if len(V) > 1 else np.zeros(5)
        tp = np.array([v for _, v in self.teleports]) if self.teleports else np.zeros(1)
        print(f"\n=== {name} ===")
        print(f"  步数 {len(self.rows)}   IK 调用 {len(self.teleports)}")
        print(f"  ** 外部写入造成的单次最大跳变: {tp.max():6.1f}°  "
              f"(中位 {np.median(tp):.2f}°, >1° 的次数 {int((tp > 1).sum())})")
        print(f"  关节速度 RMS(deg/s): {np.round(np.rad2deg(np.sqrt((V**2).mean(0))), 1)}")
        print(f"  相邻步速度突变的峰值(deg/s): {np.round(np.rad2deg(jerk), 1)}")
        print(f"  速度符号翻转率: {flips / max(tot, 1) * 100:.1f}%  （>30% 就是高频抖）")
        if F.max() > 0:
            print(f"  接触法向力: 均值 {F[F > 0].mean():.2f}N  逐步波动的 std "
                  f"{np.diff(F).std():.2f}N  峰峰 {F.max() - F.min():.2f}N")
        print(f"  方块位置逐步抖动 RMS(mm): {np.round(C.std(0) * 1000, 2)}")

    def _armdofs(self):
        return [self.m.jnt_dofadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]


def run_once(hold_enabled=True, record_every_phase=True):
    sim = SlideSim(A.SCENE)
    ik = ToolIK(sim)
    rec = Recorder(sim, ik)
    slot = [None]
    sim.reset(A.ARM0, A.OPEN_MM / 1000.0, A.CUBE0.tolist(), cube_quat=A.CUBE_Q.tolist())
    for _ in range(60):
        sim.cmd(A.ARM0, A.OPEN_MM / 1000.0)
        rec.step()

    state = {"t": ""}
    phase_start = {"i": 0, "t": ""}
    phases = []
    for arm, slide, n in P.grasp_sequence(sim, ik, hold_enabled,
                                          lambda t: state.__setitem__("t", t), slot):
        for _ in range(n):
            if slot[0] is not None and slot[0].on:
                slot[0].update()
            sim.cmd(arm, slide)
            rec.step()
        if state["t"] != phase_start["t"]:
            if phase_start["t"]:
                phases.append((phase_start["t"], phase_start["i"], len(rec.rows)))
            phase_start = {"t": state["t"], "i": len(rec.rows)}
    phases.append((phase_start["t"], phase_start["i"], len(rec.rows)))

    # 分段报告
    all_rows = rec.rows
    for tag, i0, i1 in phases:
        if i1 - i0 < 5:
            continue
        rec.rows = all_rows[i0:i1]
        saved = rec.teleports
        rec.teleports = [(r, v) for r, v in saved if i0 <= r < i1]
        rec.report(f"{tag}  ({i0}-{i1})")
        rec.teleports = saved
    rec.rows = all_rows
    rec.report("整段")
    return (A.cube_pos(sim)[2] - A.CUBE0[2]) * 1000


if __name__ == "__main__":
    for hold in (True, False):
        print(f"\n\n########## 保持模式={hold} ##########")
        dz = run_once(hold)
        print(f"\n结果：抬升 {dz:+.0f} mm")
