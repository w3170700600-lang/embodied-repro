"""夹住时逐个数接触点：落在方块的哪个面、法向朝哪、单点力多大。

之前把 10 个接触的 |法向力| 加总得到 14N，但执行器只出 2.1N —— 说明这些接触在互相抵消，
或者法向压根不是压在方块侧面。必须逐个看。
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
OPEN, CLOSE = 0.036, 0.018

sim = SlideSim(SCENES["task"])
m, d = sim.model, sim.data
sim.reset(TRAJ[0][:5], OPEN, [0.245, -0.195, 0.017])
for i in range(232):
    sim.cmd(TRAJ[i][:5], OPEN)
    sim.step()
arm = TRAJ[231][:5].copy()
for _ in range(45):
    sim.cmd(arm, OPEN)
    sim.step()
for k in range(1, 26):
    sim.cmd(arm, OPEN + (CLOSE - OPEN) * k / 25)
    sim.step()
for _ in range(40):
    sim.cmd(arm, CLOSE)
    sim.step()

j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
adr = m.jnt_qposadr[j]
c = d.qpos[adr:adr + 3].copy()
print(f"方块中心 {np.round(c,4)}   边长 30mm  -> 表面 x[{c[0]-0.015:.3f},{c[0]+0.015:.3f}] "
      f"y[{c[1]-0.015:.3f},{c[1]+0.015:.3f}] z[{c[2]-0.015:.3f},{c[2]+0.015:.3f}]")
print(f"slide 实际 {d.qpos[sim.qid[5]]*1000:.1f}mm   执行器力 {d.actuator_force[5]:+.2f}N\n")

print(f"{'#':>2} {'对方':<20}{'接触点':>28}{'相对中心的偏移mm':>22}{'法向':>18}{'法向力N':>8}")
net = np.zeros(3)
for ci in range(d.ncon):
    ct = d.contact[ci]
    n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[ct.geom1]) or "world"
    n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[ct.geom2]) or "world"
    if "cube" not in n1 + n2:
        continue
    other = n2 if "cube" in n1 else n1
    f6 = np.zeros(6)
    mujoco.mj_contactForce(m, d, ci, f6)
    nrm = ct.frame[:3].copy()
    if "cube" in n2:          # 让法向统一为"从方块指向对方"
        nrm = -nrm
    net += nrm * f6[0]
    print(f"{ci:2d} {other[:20]:<20}{np.round(ct.pos,4)}"
          f"{str(np.round((ct.pos - c) * 1000, 0)):>22}"
          f"{str(np.round(nrm, 2)):>18}{f6[0]:8.2f}")
print(f"\n法向力的净合力 {np.round(net,2)} N（模长 {np.linalg.norm(net):.2f}N）")
print(f"方块自重 {0.03*9.81:.2f}N")
