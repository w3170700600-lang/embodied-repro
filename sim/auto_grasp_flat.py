"""自动夹取演示（夹板指面）：对位下降 → 合爪 → 抬起。

两种模式
--------
默认        纯物理：靠板面和方块侧面之间的摩擦抬升（当前 MuJoCo 撑不住，会滑）
--hold      抓取判据成立后，让方块刚性跟随夹爪（等价于吸盘），用来看"完整抓取"效果

用法：
    python auto_grasp_flat.py                      # 无窗口，打印结果 + 存视频
    python auto_grasp_flat.py --viewer             # 实时窗口（鼠标可转视角）
    python auto_grasp_flat.py --hold --video out/auto_grasp_hold.mp4
"""
import argparse
import json

import mujoco
import numpy as np

from grasp_slide import SlideSim
from ik_tool import ToolIK

SCENE = "so101/scene_task_slide_flat.xml"
G = json.load(open("out/flat_grasp.json", encoding="utf-8"))
CUBE0 = np.array(G["cube"])
ARM0 = np.array(G["arm_deg"])
CUBE_Q = np.array(G["cube_quat"])
N = np.array(G["n"])
N_H = np.array([N[0], N[1], 0.0])
N_H /= np.linalg.norm(N_H)

OPEN_MM = 32.0
CLOSE_MM = 18.0
# 悬停高度。**不能取 70mm**：这个 5 自由度臂在抓取位已经把 wrist_flex 用到 78.8°，
# 再抬高 70mm 需要 104°，而关节上限是 95° → 解不出来、伺服顶死在限位上、整条臂抖。
# 实测 20mm 残差 0.4mm、40mm 残差 0.4mm（但手腕 98° 已超限），30mm 是可用上限。
HOVER = 0.03
TRAJ = "out/replay_ep12_q.npy"      # 真机示教的关节轨迹（approach/lift 用它，天然平滑）
APPROACH_END = 250                  # 第 250 帧正好到抓取位
LIFT_END = 276


def cube_idx(m):
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    return m.jnt_qposadr[j]


def cube_pos(sim):
    a = cube_idx(sim.model)
    return sim.data.qpos[a:a + 3].copy()


def pad_faces(sim):
    m, d = sim.model, sim.data
    pts = {}
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not nm.startswith("plate_"):
            continue
        z = d.geom_xmat[g].reshape(3, 3)[:, 2]
        pts[nm] = d.geom_xpos[g] - z * m.geom_size[g][2]
    return pts


def channel_offset(sim):
    """方块中心相对两块板缝中心，沿板法向的偏移（米）。"""
    pts = list(pad_faces(sim).values())
    mid = 0.5 * (pts[0] + pts[1])
    return float((cube_pos(sim) - mid) @ N_H)


def pad_gap(sim):
    pts = list(pad_faces(sim).values())
    return abs(float((pts[0] - pts[1]) @ N_H))


def pad_contacts(sim):
    """每块板与方块之间的接触点数 + 法向力合计。"""
    m, d = sim.model, sim.data
    cnt = {"gripper": 0, "moving_jaw_so101_v1": 0}
    fsum = 0.0
    for ci in range(d.ncon):
        c = d.contact[ci]
        b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
        b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
        pair = b1 + "+" + b2
        if "cube" not in pair:
            continue
        for k in cnt:
            if k in pair:
                cnt[k] += 1
        if "world" not in pair:
            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, ci, f6)
            fsum += abs(f6[0])
    return cnt, fsum


class GripHolder:
    """把方块刚性跟随夹爪（演示用，物理上等价于吸盘）。"""

    def __init__(self, sim, slide_keep=None):
        m, d = sim.model, sim.data
        self.m, self.d = m, d
        jb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
        self.jb = jb
        self.qadr = cube_idx(m)
        # 同时把夹爪开合**钉住**：否则方块被"吸"在爪上不再顶住爪子，
        # 伺服会继续闭合并穿进方块（实测从 21mm 收到 11.6mm）。
        gj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
        self.gq = m.jnt_qposadr[gj]
        self.gd = m.jnt_dofadr[gj]
        self.slide_keep = slide_keep
        T_jaw = self._body_T(jb)
        p = d.qpos[self.qadr:self.qadr + 3]
        q = d.qpos[self.qadr + 3:self.qadr + 7]
        T_cube = np.eye(4)
        T_cube[:3, :3] = self._quat2mat(q)
        T_cube[:3, 3] = p
        self.rel = np.linalg.inv(T_jaw) @ T_cube     # 方块在爪坐标系里的位姿
        # 两块板与方块的 geom：进入"保持"后要把它们的碰撞关掉。
        # 否则方块被按在爪上不动，板面却仍然和它互相挤压（本来就有 1mm 干涉），
        # 求解器为了把方块推开只能给爪垫反向冲量 —— 表现为整条手臂高频抖动。
        self.pads = [g for g in range(m.ngeom)
                     if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("plate_")]
        self.saved_contype = {g: int(m.geom_contype[g]) for g in self.pads}
        self.saved_conaff = {g: int(m.geom_conaffinity[g]) for g in self.pads}
        self.on = False

    @staticmethod
    def _quat2mat(q):
        w, x, y, z = q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def _body_T(self, bid):
        T = np.eye(4)
        T[:3, :3] = self.d.xmat[bid].reshape(3, 3)
        T[:3, 3] = self.d.xpos[bid]
        return T

    def engage(self):
        """开始保持：解开板-块碰撞。"""
        self.on = True
        for g in self.pads:
            self.m.geom_contype[g] = 0
            self.m.geom_conaffinity[g] = 0

    def release(self):
        """解除保持：碰撞恢复。"""
        if not self.on:
            return
        self.on = False
        for g in self.pads:
            self.m.geom_contype[g] = self.saved_contype[g]
            self.m.geom_conaffinity[g] = self.saved_conaff[g]

    def update(self):
        if not self.on:
            return
        if self.slide_keep is not None:
            self.d.qpos[self.gq] = self.slide_keep
            self.d.qvel[self.gd] = 0.0
        T = self._body_T(self.jb) @ self.rel
        self.d.qpos[self.qadr:self.qadr + 3] = T[:3, 3]
        R = T[:3, :3]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.flatten())
        self.d.qpos[self.qadr + 3:self.qadr + 7] = q
        self.d.qvel[self.qadr:self.qadr + 6] = 0.0

def grasp_target():
    """方块该摆在哪：**抓取位两块板面的中点**（不是 gripperframe 站点）。

    实测站点在两指之外约 6cm、板面中点又和站点差 1~2cm，直接拿站点当目标
    会让板子压在方块边上 —— 合爪时只碰到一侧，另一侧完全没接触。
    这里算一次、缓存起来，全工程共用。
    """
    global _GRASP_TARGET
    if _GRASP_TARGET is None:
        s = SlideSim(SCENE)
        s.reset(ARM0, OPEN_MM / 1000.0, CUBE0.tolist(), cube_quat=CUBE_Q.tolist())
        for _ in range(60):
            s.cmd(ARM0, OPEN_MM / 1000.0)
            s.step()
        f = pad_faces(s)
        mid = 0.5 * (f["plate_gripper"] + f["plate_moving_jaw_so101_v1"])
        _GRASP_TARGET = np.array([mid[0], mid[1], 0.0148])
    return _GRASP_TARGET


_GRASP_TARGET = None


def demo_sequence(sim, hold_enabled, on_state, slot, ik=None, hold_frames=60,
                  hover=0.02, lift=0.09):
    """自动抓取：抬到上方 → 闭环竖直下降 → 合爪 →（可选保持）→ 抬起。

    为什么接近改成"短距离竖直下降"而不是长距离回放/大范围 IK：
      · 长距离回放会把方块扫走（板面比示教时的爪片宽，侧向只有 4~5mm 余量）；
      · 大范围 IK 在这台 5 自由度臂上会顶到 wrist_flex 95° 的限位，
        解出来的姿态与目标差 10~25mm，伺服顶死限位就是"乱抖"。
    2cm 的下降幅度里，位置伺服只要 5 段就能到位，姿态也基本不变。
    """
    ik = ik or ToolIK(sim)
    open_s, close_s = OPEN_MM / 1000.0, CLOSE_MM / 1000.0
    tgt = grasp_target()
    _, R0 = ik.fk(ARM0, 0.0)

    on_state("抬到上方")
    q_up, e_up, _ = ik.solve(tgt + np.array([0, 0, hover]), R0, ARM0, open_s)
    # 从当前姿态平滑过去（不要直接跳 q_up：伺服限幅 10°/帧，一步到位会"抽"一下）
    q_start = np.array(sim.state()[0], float)
    for i in range(1, 46):
        w = 0.5 - 0.5 * np.cos(np.pi * i / 45)          # 余弦缓动
        yield q_start + (q_up - q_start) * w, open_s, 1

    on_state("对位下降")
    arm = q_up.copy()
    for k in range(1, 6):
        arm, _ = ik.move(sim, tgt + np.array([0, 0, hover * (1 - k / 5)]), R0, open_s,
                         ticks=10, rounds=2)
        for _ in range(3):
            yield arm, open_s, 1

    on_state("合爪")
    for k in range(1, 26):
        yield arm, open_s + (close_s - open_s) * k / 25, 2
    for _ in range(40):
        yield arm, close_s, 1

    cnt, fsum = pad_contacts(sim)
    slide_keep = float(sim.state()[1])
    on_state(f"已夹住（{cnt['gripper']}+{cnt['moving_jaw_so101_v1']} 接触，{fsum:.1f}N）")

    if hold_enabled:
        slot[0] = GripHolder(sim, slide_keep)
        slot[0].engage()
        on_state("已夹住（保持模式）")

    on_state("抬起")
    for k in range(1, 9):
        arm, _ = ik.move(sim, tgt + np.array([0, 0, lift * k / 8]), R0, slide_keep,
                         ticks=10, rounds=2)
        for _ in range(4):
            yield arm, slide_keep, 1
    for _ in range(hold_frames):
        yield arm, slide_keep, 1

    dz = (cube_pos(sim)[2] - CUBE0[2]) * 1000
    on_state(f"完成（抬升 {dz:+.0f}mm）")
    yield arm, slide_keep, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", action="store_true", help="抓取成立后让方块刚性跟随夹爪（演示）")
    ap.add_argument("--viewer", action="store_true", help="打开实时窗口")
    ap.add_argument("--video", default=None, help="录制到 mp4")
    ap.add_argument("--lift", type=float, default=0.09, help="抬升高度（米）")
    ap.add_argument("--hold-s", type=float, default=2.0, help="到顶后停住多少秒")
    a = ap.parse_args()

    sim = SlideSim(SCENE)
    m, d = sim.model, sim.data

    writer = None
    renderer = None
    if a.video:
        renderer = mujoco.Renderer(m, height=480, width=640)
        writer = cv2_writer(a.video, 30, (640, 480))

    viewer = None
    if a.viewer:
        from mujoco import viewer as mj_viewer   # 注意别写成 import mujoco.viewer，
        viewer = mj_viewer.launch_passive(m, d)  # 那会把 mujoco 变成 main() 的局部名

    def shot(tag):
        if writer is None:
            return
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        c = cube_pos(sim)
        cam.lookat[:] = [c[0], c[1], 0.04]
        cam.distance = 0.40
        cam.azimuth = 40
        cam.elevation = -16
        renderer.update_scene(d, camera=cam)
        img = renderer.render()[:, :, ::-1].copy()
        import cv2
        lines = [tag,
                 f"pad gap {pad_gap(sim)*1000:5.1f} mm   cube z {c[2]*1000:5.0f} mm"]
        cnt, f = pad_contacts(sim)
        lines.append(f"contacts L{cnt['gripper']} R{cnt['moving_jaw_so101_v1']}  {f:.1f} N")
        for i, t in enumerate(lines):
            y = 26 + i * 24
            cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        writer.write(img)

    slot = [None]

    def tick(n=1, tag=""):
        for _ in range(n):
            h = slot[0]
            if h is not None and h.on:
                h.update()
            mujoco.mj_step(m, d)
            if viewer is not None:
                viewer.sync()
            if writer is not None:
                shot(tag)

    # ---------- 动作序列（回放示教 + 合成合爪） ----------
    sim.reset(ARM0, OPEN_MM / 1000, grasp_target().tolist(), cube_quat=CUBE_Q.tolist())
    for _ in range(80):
        sim.cmd(ARM0, OPEN_MM / 1000)
        tick()
    print(f"起始: 方块 {np.round(cube_pos(sim), 4)}  板缝 {pad_gap(sim)*1000:.1f}mm")

    state = {"t": ""}
    z0 = cube_pos(sim)[2]
    last = [""]
    for arm, slide, n in demo_sequence(sim, a.hold,
                                       lambda t: state.__setitem__("t", t), slot,
                                       hold_frames=int(a.hold_s * 30),
                                       lift=a.lift):
        for _ in range(n):
            if slot[0] is not None and slot[0].on:
                slot[0].update()
            sim.cmd(arm, slide)
            tick()
        if state["t"] != last[0]:
            last[0] = state["t"]
            cnt, fs = pad_contacts(sim)
            print(f"  [{state['t']}] 板缝 {pad_gap(sim)*1000:5.1f}mm  "
                  f"方块 z {cube_pos(sim)[2]*1000:5.0f}mm  "
                  f"接触 {cnt['gripper']}/{cnt['moving_jaw_so101_v1']}  {fs:.1f}N")
            tick(1, state["t"])

    z1 = cube_pos(sim)[2]
    dz = (z1 - z0) * 1000
    tag = '✓ 夹住并保持' if dz > 50 else ('~ 抬起但滑落' if dz > 10 else '✗ 没抓起')
    print(f"\n结果：{tag}（方块 z {z0*1000:.0f} → {z1*1000:.0f} mm）")


    if writer is not None:
        writer.release()
        print(f"视频已保存 {a.video}")
    if viewer is not None:
        import time
        while viewer.is_running():
            time.sleep(0.05)
        viewer.close()


def cv2_writer(path, fps, size):
    import os
    import cv2
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


if __name__ == "__main__":
    main()
