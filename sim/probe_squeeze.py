"""抬起来之后再收紧夹爪，看能不能抓住。

思路：示教里合爪角是 13.3°（对 30mm 方块只压 1mm），勉强能提起来但一停就滑。
改成"先按示教夹住 → 抬到位 → 再把夹爪收到更小的角度"，用二次收紧维持夹持。
"""
import numpy as np

from sim_env import SO101Sim

traj = np.load("out/replay_ep12_q.npy").astype(float)
STOP = 266


def run(squeeze_to, squeeze_frames=20, hold_s=3.0):
    e = SO101Sim(scene="so101/scene_task_pad.xml")
    e.reset(q_deg=traj[0], cube_xyz=[0.239, -0.195, 0.017])
    for i in range(STOP):
        e.set_action_deg(traj[i])
        e.step()
    z_stop = e.cube_pos()[2]
    q = traj[STOP - 1].copy()
    q0 = q[5]
    for k in range(1, squeeze_frames + 1):
        qq = q.copy()
        qq[5] = q0 + (squeeze_to - q0) * k / squeeze_frames
        e.set_action_deg(qq)
        e.step()
    ang = e.get_q_deg()[5]
    z_sq = e.cube_pos()[2]
    for _ in range(int(hold_s * 30)):
        e.set_action_deg(qq)
        e.step()
    z_hold = e.cube_pos()[2]
    return z_stop, ang, z_sq, z_hold


print("目标合爪角   停下z   收紧后实测   收紧后z   停3秒后z   结果")
for target in (13.3, 10.0, 7.0, 4.0, 1.0, -2.0):
    zs, ang, zq, zh = run(target)
    tag = "抓住" if zh > 0.05 else "滑落"
    print(f"   {target:5.1f}°   {zs:.3f}   {ang:6.1f}°      {zq:.3f}    {zh:.3f}    {tag}")
