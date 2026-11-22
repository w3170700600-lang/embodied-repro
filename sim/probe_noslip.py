"""试 MuJoCo 的 noslip 迭代（专治"静摩擦不足"）。

现象：夹紧力 14N、摩擦系数 1.2，可抬升瞬间方块纹丝不动、爪子贴着方块滑上去。
N 和 μ 都远远够（14N vs 自重 0.29N），说明不是参数不够，而是求解器没有把
"静摩擦"解出来 —— MuJoCo 默认 noslip_iterations=0，只解滑动摩擦，
接触在切向上会被允许缓慢滑移。打开它再试。
"""
import mujoco
import numpy as np

from grasp_slide import SlideSim, SCENES
from grasp_slide5 import move_site, normal_force, quat_rp

TRAJ = np.load("out/replay_ep12_q.npy").astype(float)
OPEN, CLOSE = 0.036, 0.018


def run(noslip=0, solref=None, condim=None, friction=None, lift=0.10, hold_s=3.0, verbose=True):
    sim = SlideSim(SCENES["task"])
    m, d = sim.model, sim.data
    m.opt.noslip_iterations = noslip
    jc = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    # 找到方块 geom
    cg = [g for g in range(m.ngeom)
          if "cube" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "")]
    if solref is not None:
        for g in cg:
            m.geom_solref[g] = solref
    if condim is not None:
        for g in cg:
            m.geom_condim[g] = condim
    if friction is not None:
        for g in cg:
            m.geom_friction[g] = [friction, 0.05, 0.001]

    sim.reset(TRAJ[0][:5], OPEN, [0.245, -0.195, 0.017])
    z0 = sim.cube_z()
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
    f_grip = normal_force(sim)

    for k in range(1, 11):
        arm = move_site(sim, np.array([0, 0, lift / 10]), arm, CLOSE, rounds=3)
        for _ in range(10):
            sim.cmd(arm, CLOSE)
            sim.step()
    z_up = sim.cube_z()
    for _ in range(int(hold_s * 30)):
        sim.cmd(arm, CLOSE)
        sim.step()
    z_hold = sim.cube_z()
    if verbose:
        print(f"  noslip={noslip:<3} solref={'默认' if solref is None else solref} "
              f"condim={'原' if condim is None else condim} μ={'原' if friction is None else friction}"
              f" | 夹紧 {f_grip:5.1f}N  抬完 z={z_up:.3f}  停 {hold_s:.0f}s 后 z={z_hold:.3f}  "
              + ("✓ 抓住" if z_hold > 0.05 else "✗"))
    return z_hold


if __name__ == "__main__":
    print("先把 noslip 打开看效果")
    for ns in (0, 1, 5, 20):
        run(noslip=ns)
