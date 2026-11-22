"""最小场景扫参数：两块平行板夹住方块竖直平移，看方块被带走多少。

目的：在没有任何机械臂/Servo/IK 干扰的情况下，找出"能把方块带起来"的接触参数组合。
"""
import numpy as np
import mujoco


def make(condim=6, cone="elliptic", impratio=10, noslip=0, lift_speed=0.025):
    xml = f"""
<mujoco>
  <option cone="{cone}" impratio="{impratio}" noslip_iterations="{noslip}"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1" pos="0 0 0"/>
    <body name="cube" pos="0 0 0.015">
      <freejoint name="cf"/>
      <geom type="box" size="0.015 0.015 0.015" mass="0.03"
            friction="1.2 0.05 0.001" condim="{condim}"/>
    </body>
    <body name="lift" pos="0 0 0.015">
      <joint name="lz" type="slide" axis="0 0 1"/>
      <geom type="box" size="0.002 0.011 0.009" pos="-0.0155 0 0"
            friction="1.2 0.01 0.001" condim="{condim}"/>
      <geom type="box" size="0.002 0.011 0.009" pos="0.0155 0 0"
            friction="1.2 0.01 0.001" condim="{condim}"/>
    </body>
  </worldbody>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "lz")
    la, ld = m.jnt_qposadr[j], m.jnt_dofadr[j]
    cq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cf")]
    dt = m.opt.timestep
    for _ in range(300):
        mujoco.mj_step(m, d)
    z0 = float(d.qpos[cq + 2])
    # 让滑台匀速上升 15mm
    n = int(0.015 / (lift_speed * dt * 10))
    for _ in range(n):
        for _ in range(10):
            d.qpos[la] += lift_speed * dt
            d.qvel[ld] = lift_speed
            mujoco.mj_step(m, d)
    return (float(d.qpos[cq + 2]) - z0) * 1000, float(d.qpos[la]) * 1000


if __name__ == "__main__":
    print(" condim  cone      impratio noslip  方块抬升   滑台升到")
    cases = [
        (3, "pyramidal", 1, 0), (3, "elliptic", 1, 0),
        (6, "pyramidal", 1, 0), (6, "elliptic", 1, 0),
        (6, "elliptic", 10, 0), (6, "elliptic", 10, 5),
        (6, "pyramidal", 10, 0), (4, "pyramidal", 1, 0),
        (4, "elliptic", 10, 0),
    ]
    for condim, cone, imp, ns in cases:
        dz, zl = make(condim, cone, imp, ns)
        print(f"  {condim:3d}   {cone:9s} {imp:6.0f}  {ns:4d}   {dz:+7.1f}mm  {zl:6.1f}mm")
