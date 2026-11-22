"""停住阶段逐帧看：方块还和谁接触、接触法向朝哪、z 怎么变。

法向是关键：如果法向有较大的向下分量，说明爪面是斜的，方块会被"挤"下去。
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

traj = np.load("out/replay_ep12_q.npy").astype(float)
sim = SlideSim(SCENES["task"])
m, d = sim.model, sim.data
sim.reset(traj[0][:5], 0.036, [0.245, -0.195, 0.017])
for i in range(266):
    s = 0.036 if i < 232 else (0.036 + (0.018 - 0.036) * (i - 232) / 24 if i < 256 else 0.018)
    sim.cmd(traj[i][:5], s)
    sim.step()

print("停住阶段：q 是关节指令保持不动")
print(f"{'帧':>4}{'方块z':>8}{'slide':>8}   接触（对方 body / 法向 z 分量 / 穿透）")
for k in range(0, 61, 5):
    for _ in range(5):
        sim.cmd(traj[265][:5], 0.018)
        sim.step()
    rows = []
    for c_i in range(d.ncon):
        c = d.contact[c_i]
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
        pair = n1 + " " + n2
        if "cube" not in pair:
            continue
        other = n2 if "cube" in n1 else n1
        rows.append(f"{other[:18]:18s} nz={c.frame[2]:+.2f} 穿透={c.dist*1000:.1f}mm")
    print(f"{k*5:4d}{sim.cube_z():8.3f}{d.qpos[sim.qid[5]]*1000:8.1f}   " +
          (" | ".join(rows) if rows else "（无接触）"))
