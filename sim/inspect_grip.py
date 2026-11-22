"""夹爪特写：把镜头推到爪口，看方块相对两爪的真实位置。

用法：
  python inspect_grip.py            # 用当前场景默认姿态，四个视角
  python inspect_grip.py --pose     # 走到方块上方再拍
"""
import argparse
import os

import cv2
import mujoco
import numpy as np

from sort_env import SortEnv
from expert_ik import IKExpert, GRIP_OPEN, GRIP_CLOSE

OUT = "out"


def shoot(env, lookat, dist, azim, elev, path, tag, extra_lines=()):
    r = mujoco.Renderer(env.model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = azim
    cam.elevation = elev
    r.update_scene(env.data, camera=cam)
    img = r.render()[:, :, ::-1].copy()
    r.close()

    y = 24
    for line in (tag, *extra_lines):
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        y += 22
    cv2.imwrite(path, img)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", action="store_true", help="先走到红块上方再拍")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    env = SortEnv()
    env.reset(seed=0)
    tip = env.tip_pos()
    blk = env.block_pos("red")

    if a.pose:
        ex = IKExpert(env)
        ex.move_to([blk[0], blk[1], 0.07], grip_deg=GRIP_OPEN, ticks=24)
        tip = env.tip_pos()

    print(f"tip(站点) = {np.round(tip, 4)}")
    print(f"红块      = {np.round(blk, 4)}")
    print(f"距离      = {np.linalg.norm(tip - blk) * 1000:.1f} mm")

    tag = f"site={np.round(tip,3)} block={np.round(blk,3)} d={np.linalg.norm(tip-blk)*1000:.0f}mm"
    shoot(env, tip, 0.20, 140, -18, f"{OUT}/grip_front.png",
          "front  azim140 elev-18 d=20cm", [tag])
    shoot(env, tip, 0.20, 50, -18, f"{OUT}/grip_back.png",
          "back   azim50  elev-18 d=20cm", [tag])
    shoot(env, tip, 0.20, 0, -70, f"{OUT}/grip_top.png",
          "top    azim0   elev-70 d=20cm", [tag])
    shoot(env, tip, 0.14, 90, -6, f"{OUT}/grip_side.png",
          "side   azim90  elev-6  d=14cm", [tag])

    print("已存 out/grip_{front,back,top,side}.png")
    print(f"夹爪角 {env.get_q_deg()[5]:.1f}°")


if __name__ == "__main__":
    main()
