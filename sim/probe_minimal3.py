"""最小场景二维扫描：干涉量 × 摩擦系数，看方块能不能被板子带起来。"""
import numpy as np
import mujoco

TMPL = """
<mujoco>
  <option cone="elliptic" impratio="{imp}" noslip_iterations="5"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1" pos="0 0 0"/>
    <body name="cube" pos="0 0 0.015">
      <freejoint name="cf"/>
      <geom type="box" size="0.015 0.015 0.015" mass="0.03"
            friction="{mu} 0.05 0.001" condim="6"/>
    </body>
    <body name="lift" pos="0 0 0.015">
      <joint name="lz" type="slide" axis="0 0 1"/>
      <geom type="box" size="0.002 0.011 0.009" pos="{negx} 0 0"
            friction="{mu} 0.01 0.001" condim="6"/>
      <geom type="box" size="0.002 0.011 0.009" pos="{posx} 0 0"
            friction="{mu} 0.01 0.001" condim="6"/>
    </body>
  </worldbody>
</mujoco>"""


def trial(gap_mm=30.0, mu=1.2, imp=10, speed=0.02):
    """gap_mm = 两板内表面间距（方块 30mm）。"""
    x = gap_mm / 2000.0 + 0.002          # 板心 = 半缝 + 板半厚
    m = mujoco.MjModel.from_xml_string(
        TMPL.format(negx=f"{-x:.6f}", posx=f"{x:.6f}", mu=mu, imp=imp))
    d = mujoco.MjData(m)
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "lz")
    la, ld = m.jnt_qposadr[j], m.jnt_dofadr[j]
    cq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cf")]
    dt = m.opt.timestep
    for _ in range(300):
        mujoco.mj_step(m, d)
    z0 = float(d.qpos[cq + 2])
    lid = [g for g in range(m.ngeom)
           if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) == "lift"]
    pz0 = float(d.geom_xpos[lid[0]][2])
    for _ in range(40):
        for _ in range(10):
            d.qpos[la] += speed * dt
            d.qvel[ld] = speed
            mujoco.mj_step(m, d)
    pz1 = float(d.geom_xpos[lid[0]][2])
    return (float(d.qpos[cq + 2]) - z0) * 1000, (pz1 - pz0) * 1000


if __name__ == "__main__":
    print("干涉量 = 30mm - 缝宽。板真的上升了吗？方块跟了吗？")
    print(" 缝宽mm  干涉mm  mu   板上升   方块上升")
    for gap in (29.8, 29.0, 28.0, 26.0):
        for mu in (0.6, 1.2, 3.0):
            dz, dl = trial(gap_mm=gap, mu=mu)
            print(f"  {gap:5.1f}  {30-gap:5.1f}  {mu:4.1f}  {dl:6.1f}mm  {dz:+7.1f}mm")
