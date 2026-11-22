"""诊断"为什么抓不住"：分清三件事——夹紧力不够 / 滑动摩擦不够 / 方块被转动带出去。

要测的量：
  1. 接触法向力 N（用 mj_contactForce 取每个接触的 6 维力，第 1 个分量是法向）
  2. 方块姿态（四元数→翻滚/俯仰角）和角速度：若在转，说明是被力矩带出去的，不是滑动
  3. 执行器实际输出力、slide 实际位置
  4. MuJoCo 实际采用的接触摩擦系数（d.contact[k].friction，是两根几何体合成后的结果）
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
OPEN, CLOSE = 0.036, 0.018


def quat_to_rp(q):
    w, x, y, z = q
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    return roll, pitch


def run(verbose=True, hold_s=4.0):
    sim = SlideSim(SCENES["task"])
    m, d = sim.model, sim.data
    sim.reset(TRAJ[0][:5], OPEN, [0.245, -0.195, 0.017])
    for i in range(232):
        sim.cmd(TRAJ[i][:5], OPEN)
        sim.step()
    arm = TRAJ[231][:5]
    for _ in range(45):
        sim.cmd(arm, OPEN)
        sim.step()
    for k in range(1, 26):
        sim.cmd(arm, OPEN + (CLOSE - OPEN) * k / 25)
        sim.step()
    for _ in range(60):
        sim.cmd(arm, CLOSE)
        sim.step()
    for i in range(256, 280):
        sim.cmd(TRAJ[i][:5], CLOSE)
        sim.step()

    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    adr = m.jnt_qposadr[j]
    das = m.jnt_dofadr[j]

    print(f"{'t(s)':>5}{'方块z':>8}{'翻滚':>7}{'俯仰':>7}{'角速度':>8}"
          f"{'法向力N':>9}{'摩擦μ':>7}{'执行器力':>9}{'slide':>8}")
    for k in range(int(hold_s * 4) + 1):
        for _ in range(7):
            sim.cmd(TRAJ[279][:5], CLOSE)
            sim.step()
        cube = d.qpos[adr:adr + 3].copy()
        quat = d.qpos[adr + 3:adr + 7].copy()
        omega = np.linalg.norm(d.qvel[das + 3:das + 6])
        roll, pitch = quat_to_rp(quat)
        nsum = 0.0
        mu_eff = []
        for ci in range(d.ncon):
            c = d.contact[ci]
            n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
            if "cube" not in n1 + n2:
                continue
            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, ci, f6)
            nsum += abs(f6[0])
            mu_eff.append(c.friction[0])
        print(f"{k*0.25:5.2f}{cube[2]:8.3f}{roll:7.1f}{pitch:7.1f}"
              f"{np.degrees(omega):8.1f}{nsum:9.2f}"
              f"{(np.mean(mu_eff) if mu_eff else 0):7.2f}"
              f"{abs(d.actuator_force[5]):9.2f}{d.qpos[sim.qid[5]]*1000:8.1f}")
    return sim


if __name__ == "__main__":
    print("== 停住阶段逐 0.25 秒 ==")
    run()
