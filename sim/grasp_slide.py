"""平动夹爪（slide）的抓取测试。

和之前的区别：gripper 通道现在是**米**（0~0.09），不是角度。所以不能再用
sim_env.set_action_deg 那一套（它把 deg 转 rad），这里单独写控制循环。

抓取时序是合成的：
    张开 slide=0.06 接近 → 到抓取位后收到 slide≈0.029（对 30mm 方块留 1mm 干涉）→ 抬起
手臂 5 个通道仍然照抄示教轨迹。
"""
import argparse

import mujoco
import numpy as np

HERE = "."
TRAJ = "out/replay_ep12_q.npy"
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

SCENES = {
    "task": "so101/scene_task_slide.xml",
    "sort": "so101/scene_sort_slide.xml",
    "grip": "so101/scene_task_grip.xml",
    "sort_grip": "so101/scene_sort_grip.xml",
}


class SlideSim:
    def __init__(self, scene, cube_joint="cube_free"):
        self.cube_joint = cube_joint
        self.model = mujoco.MjModel.from_xml_path(scene)
        self.data = mujoco.MjData(self.model)
        # 视觉补偿：视觉body无碰撞，直接同步 qpos = k*slide + b（让张口与物理夹板间距一致）
        # 标定（calibrate_jaw_visual.py）：爪尖间隙 = 20.7mm + 1.44mm/deg
        # 锚点：slide 0.016(抓30mm方块)→4°，slide 0.060(全开)→12°
        # 上限受视觉连续性约束：俯视图里 >15° 爪尖投影会脱离本体轮廓，看着像掉了一块
        # → k=16.1 rad/m, b=-0.188 rad
        self.visual_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "jaw_visual_hinge")
        self.visual_k = 3.17
        self.visual_b = 0.019
        self.sub = 10
        self.model.opt.timestep = 1.0 / (30 * self.sub)
        self.qid = [self.model.jnt_qposadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM + ("gripper",)]
        self.cid = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                    for n in ARM + ("gripper",)]
        self.max_arm_step = 10.0        # 度/步，和真机限幅一致
        self.max_slide_step = 0.008     # 米/步

    def reset(self, arm_deg, slide, cube_xyz=None, cube_quat=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qid[:5]] = np.deg2rad(arm_deg)
        self.data.ctrl[self.cid[:5]] = np.deg2rad(arm_deg)
        self.data.qpos[self.qid[5]] = slide
        self.data.ctrl[self.cid[5]] = slide
        if cube_xyz is not None:
            j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.cube_joint)
            if j < 0:
                raise KeyError("场景里没有关节 %s（可用 --cube-joint 指定）" % self.cube_joint)
            a = self.model.jnt_qposadr[j]
            self.data.qpos[a:a + 3] = cube_xyz
            self.data.qpos[a + 3:a + 7] = [1, 0, 0, 0] if cube_quat is None else cube_quat
        mujoco.mj_forward(self.model, self.data)
        self._sync_visual()

    def _sync_visual(self):
        """把视觉hinge角同步到 k*slide+b（纯视觉body，不影响物理）。"""
        if self.visual_joint >= 0:
            a = self.model.jnt_qposadr[self.visual_joint]
            self.data.qpos[a] = self.visual_k * float(self.data.qpos[self.qid[5]]) + self.visual_b

    def state(self):
        arm = np.rad2deg(self.data.qpos[self.qid[:5]]).copy()
        return arm, float(self.data.qpos[self.qid[5]])

    def cmd(self, arm_deg, slide):
        arm = np.asarray(arm_deg, float)
        cur, cur_s = self.state()
        arm = cur + np.clip(arm - cur, -self.max_arm_step, self.max_arm_step)
        slide = cur_s + float(np.clip(slide - cur_s, -self.max_slide_step, self.max_slide_step))
        self.data.ctrl[self.cid[:5]] = np.deg2rad(arm)
        self.data.ctrl[self.cid[5]] = slide

    def step(self):
        for _ in range(self.sub):
            mujoco.mj_step(self.model, self.data)
            self._sync_visual()

    def cube_z(self):
        j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.cube_joint)
        if j < 0:
            return float("nan")
        return float(self.data.qpos[self.model.jnt_qposadr[j] + 2])


def run(scene, block_xy, slide_open=0.060, slide_close=0.029,
        close_from=232, close_to=256, stop=274, hold_s=3.0, verbose=True):
    traj = np.load(TRAJ).astype(float)
    sim = SlideSim(scene)
    sim.reset(traj[0][:5], slide_open, [block_xy[0], block_xy[1], 0.017])

    n = min(stop, len(traj))
    peak = sim.cube_z()
    z0 = peak
    for i in range(n):
        if i < close_from:
            s = slide_open
        elif i < close_to:
            s = slide_open + (slide_close - slide_open) * (i - close_from) / (close_to - close_from)
        else:
            s = slide_close
        sim.cmd(traj[i][:5], s)
        sim.step()
        peak = max(peak, sim.cube_z())
    z_stop = sim.cube_z()

    for _ in range(int(hold_s * 30)):
        sim.cmd(traj[n - 1][:5], s)
        sim.step()
    z_hold = sim.cube_z()
    if verbose:
        print(f"  方块 {block_xy}  slide 开 {slide_open*1000:.0f}→{slide_close*1000:.0f}mm  "
              f"峰值 {(peak-z0)*1000:+5.0f}mm  停下 {z_stop:.3f}  停 {hold_s:.0f}s 后 {z_hold:.3f}  "
              + ("✓ 抓住" if z_hold > 0.05 else ("抬起但滑落" if peak - z0 > 0.04 else "没抓起来")))
    return peak - z0, z_stop, z_hold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="task", choices=sorted(SCENES))
    ap.add_argument("--block", nargs=2, type=float, default=[0.245, -0.195])
    ap.add_argument("--slide-close", nargs="*", type=float, default=[0.026, 0.029, 0.032])
    ap.add_argument("--cube-joint", default="cube_free")
    a = ap.parse_args()

    print(f"场景 {SCENES[a.scene]}")
    for sc in a.slide_close:
        run(SCENES[a.scene], a.block, slide_close=sc)


if __name__ == "__main__":
    main()


def scan():
    scene = SCENES["task"]
    print("    y\\x " + "".join(f"{x:>6.3f}" for x in np.arange(0.225, 0.2651, 0.005)))
    for y in np.arange(-0.215, -0.1749, 0.005):
        row = ""
        for x in np.arange(0.225, 0.2651, 0.005):
            peak, zs, zh = run(scene, (x, y), slide_close=0.029, hold_s=2.0, verbose=False)
            row += "  ✓  " if zh > 0.05 else ("  ~  " if peak > 0.04 else "  .  ")
        print(f"  {y:+.3f} {row}")
