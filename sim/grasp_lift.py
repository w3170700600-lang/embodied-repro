"""升降台版夹持测试：把整条手臂装在一个竖直滑台上做纯平移。

为什么再做这一版
----------------
前面用 5 自由度 IK 抬升时，总会在抬的瞬间把方块弄掉。为了把"夹持力不够"和
"手臂抬升过程引入了扰动"彻底分开，这里给机器人的根 body（base）加一个竖直
滑台关节，抬升时**所有关节角一律不动**，末端严格竖直平移。

如果这一版能夹住，就说明指面和摩擦都没问题，问题在抬升轨迹；
如果还是掉，那就是夹持本身的问题。
"""
import os

import mujoco
import numpy as np

SRC = "so101/scene_task_slide_flat.xml"
DST = "so101/scene_task_slide_lift.xml"


def build():
    spec = mujoco.MjSpec.from_file(SRC)
    base = [b for b in spec.bodies if b.name == "base"][0]
    j = base.add_joint()
    j.name = "lift"
    j.type = mujoco.mjtJoint.mjJNT_SLIDE
    j.axis = [0.0, 0.0, 1.0]
    j.range = [-0.05, 0.35]
    j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    spec.compile()
    spec.to_file(DST)
    m = mujoco.MjModel.from_xml_path(DST)
    print(f"已生成 {DST}  nq={m.nq} (原 13)  lift 关节存在="
          f"{mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'lift') >= 0}")


def main(lift_mm=120.0, close_mm=20.0, open_mm=32.0, hold_s=3.0, rate_mm_s=25.0):
    import json

    from grasp_slide import SlideSim

    G = json.load(open("out/flat_grasp.json", encoding="utf-8"))
    CUBE0, ARM0 = np.array(G["cube"]), np.array(G["arm_deg"])
    CUBE_Q = np.array(G["cube_quat"])

    sim = SlideSim(DST)
    m, d = sim.model, sim.data
    lj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "lift")
    la = m.jnt_qposadr[lj]
    ld = m.jnt_dofadr[lj]

    def set_lift(z):
        """把滑台当成运动学约束：直接写位置并清零速度。"""
        d.qpos[la] = z
        d.qvel[ld] = 0.0

    def step(z):
        for _ in range(sim.sub):
            set_lift(z)
            mujoco.mj_step(m, d)
        set_lift(z)

    def cube_z():
        jj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        return float(d.qpos[m.jnt_qposadr[jj] + 2])

    def fn():
        tot = 0.0
        for ci in range(d.ncon):
            c = d.contact[ci]
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
            if "cube" in b1 + b2 and b1 != "world" and b2 != "world":
                f6 = np.zeros(6)
                mujoco.mj_contactForce(m, d, ci, f6)
                tot += abs(f6[0])
        return tot

    sim.reset(ARM0, open_mm / 1000.0, CUBE0.tolist(), cube_quat=CUBE_Q.tolist())
    set_lift(0.0002)
    for _ in range(60):
        sim.cmd(ARM0, open_mm / 1000.0)
        step(0.0002)
    for k in range(1, 26):
        sim.cmd(ARM0, (open_mm + (close_mm - open_mm) * k / 25) / 1000.0)
        step(0.0002)
    for _ in range(50):
        sim.cmd(ARM0, close_mm / 1000.0)
        step(0.0002)

    z0 = cube_z()
    print(f"夹住后: 方块 z={z0:.4f}  法向力 {fn():.1f}N  "
          f"夹爪 slide={d.qpos[sim.qid[5]]*1000:.1f}mm")

    n_steps = max(1, int(lift_mm / rate_mm_s * 30))
    print(f"\n滑台以 {rate_mm_s:.0f}mm/s 上升到 {lift_mm:.0f}mm（{n_steps} 帧）")
    print("  滑台mm  方块z     法向力")
    for i in range(1, n_steps + 1):
        z = 0.0002 + lift_mm / 1000.0 * i / n_steps
        sim.cmd(ARM0, close_mm / 1000.0)
        step(z)
        if i % max(1, n_steps // 10) == 0 or i == n_steps:
            print(f"  {z*1000:5.0f}  {cube_z():.4f}  {fn():5.1f}N")
    z_lift = cube_z()
    for _ in range(int(hold_s * 30)):
        sim.cmd(ARM0, close_mm / 1000.0)
        step(0.0002 + lift_mm / 1000.0)
    z_hold = cube_z()
    print(f"\n升到顶 z 后停 {hold_s:.0f}s：方块 z={z_hold:.4f}")
    print(f"抬升 {(z_lift-z0)*1000:+.0f}mm，停住后 {(z_hold-z0)*1000:+.0f}mm  "
          + ("✓ 夹住了" if z_hold - z0 > 0.05 else
             ("~ 抬起来但滑落" if z_lift - z0 > 0.05 else "✗ 没抓起")))
    return z_lift - z0, z_hold - z0


if __name__ == "__main__":
    if not os.path.exists(DST):
        build()
    main()
