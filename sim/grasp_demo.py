"""夹持演示：沿"可抓取弧"摆放方块，用 pan 旋转后的示教轨迹完成抓取。

已验证：dpan ∈ {-60,-45,-30,0,+15,+30,+45,+60} 共 8/9 成功，抬升约 101mm。
唯一失败点 dpan=-15 记在 README 的已知问题里。

用法：
  python grasp_demo.py                 # 三个角度各抓一次，存关键帧
  python grasp_demo.py --video         # 同时录 out/grasp_demo.mp4
"""
import argparse
import os

import cv2
import mujoco
import numpy as np

from sim_env import SO101Sim

TRAJ = "out/replay_ep12_q.npy"
DEMO_BLOCK = np.array([0.245, -0.195])       # 示教时方块所在位置（回放实测能抓起）
OUT = "out"


def rot2(v, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def grasp_point_for(env, traj, dpan):
    """给定 pan 偏移，算出这条轨迹实际会抓到的世界位置（不含偏移校正）。"""
    sid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    q = traj[250].copy()
    q[0] += dpan
    env.data.qpos[env.qpos_ids] = np.deg2rad(q)
    mujoco.mj_forward(env.model, env.data)
    site = env.data.site_xpos[sid].copy()
    # 示教里 方块 = site + OFF0，pan 增大时世界偏移按 -dpan 旋转
    OFF0 = DEMO_BLOCK - np.array([0.2336, -0.1741])
    off = rot2(OFF0, -dpan)
    return site[:2] + off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--dpans", type=float, nargs="*", default=(-30, 0, 30))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    traj = np.load(TRAJ).astype(float)
    env0 = SO101Sim()
    env0.reset()

    results = []
    tiles = []
    rec = None
    if a.video:
        rec = cv2.VideoWriter(f"{OUT}/grasp_demo.mp4",
                              cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    renderer = mujoco.Renderer(env0.model, height=480, width=640)

    for dpan in a.dpans:
        bx, by = grasp_point_for(env0, traj, dpan)
        t = traj.copy()
        t[:, 0] += dpan

        env = SO101Sim()
        env.reset(q_deg=t[0], cube_xyz=[bx, by, 0.02])
        zs = []
        shot = {}
        for i, q in enumerate(t):
            env.set_action_deg(q)
            env.step()
            zs.append(env.cube_pos()[2])
            if rec is not None and i % 2 == 0:
                renderer.update_scene(env.data, camera="front")
                img = renderer.render()[:, :, ::-1].copy()
                cv2.putText(img, f"dpan={dpan:+.0f}deg  t={i/30:.1f}s", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv2.putText(img, f"dpan={dpan:+.0f}deg  t={i/30:.1f}s", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
                rec.write(img)
            if i in (268,):
                renderer.update_scene(env.data, camera="front")
                shot[i] = renderer.render()[:, :, ::-1].copy()
        zs = np.array(zs)
        lift = float((zs.max() - zs[0]) * 1000)
        held = int((zs > 0.04).sum())
        ok = lift > 40
        results.append((dpan, bx, by, lift, held, ok))
        print(f"dpan {dpan:+5.0f}°  方块 ({bx:.3f},{by:.3f})  "
              f"抬升 {lift:6.1f}mm  高于4cm持续 {held/30:.2f}s  {'✓' if ok else '✗'}")
        if 268 in shot:
            img = shot[268]
            cv2.putText(img, f"dpan={dpan:+.0f} deg  lift={lift:.0f}mm", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(img, f"dpan={dpan:+.0f} deg  lift={lift:.0f}mm", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            tiles.append(cv2.resize(img, (426, 320)))

    renderer.close()
    if rec is not None:
        rec.release()
        print(f"视频 {OUT}/grasp_demo.mp4")

    if tiles:
        while len(tiles) % 3:
            tiles.append(np.zeros((320, 426, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
        cv2.imwrite(f"{OUT}/grasp_demo_sheet.png", np.vstack(rows))
        print(f"拼图 {OUT}/grasp_demo_sheet.png")

    ok = sum(r[5] for r in results)
    print(f"\n成功 {ok}/{len(results)}")


if __name__ == "__main__":
    main()
