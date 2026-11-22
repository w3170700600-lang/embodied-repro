"""把手臂送到方块正上方不同高度，各拍一张特写，看爪子相对方块的位置。"""
import cv2
import mujoco
import numpy as np

from sort_env import SortEnv
from calib_pick import ik_site


def shoot(env, lookat, dist, azim, elev, path, lines=()):
    r = mujoco.Renderer(env.model, height=420, width=560)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = azim
    cam.elevation = elev
    r.update_scene(env.data, camera=cam)
    img = r.render()[:, :, ::-1].copy()
    r.close()
    y = 22
    for line in lines:
        cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        y += 20
    cv2.imwrite(path, img)


def main():
    env = SortEnv()
    env.reset(seed=0)
    blk = env.block_pos("red").copy()
    print(f"红块 {np.round(blk,4)}")
    tiles = []
    for zs in (0.09, 0.05, 0.02, 0.00):
        env.reset(seed=0)
        q, err = ik_site(env, np.array([blk[0], blk[1], zs]))
        q[5] = 70.0
        for _ in range(100):
            if np.abs(env.get_q_deg() - q).max() < 1.5:
                break
            env.set_action_deg(q)
            env.step()
        sid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        site = env.data.site_xpos[sid].copy()
        b = env.block_pos("red")
        p = f"out/pose_z{int(zs*1000):+03d}.png"
        shoot(env, site, 0.26, 130, -14, p,
              [f"z_site={zs:+.3f}  site={np.round(site,3)}",
               f"block={np.round(b,3)}  moved={np.linalg.norm(b[:2]-blk[:2])*1000:.0f}mm"])
        tiles.append(cv2.imread(p))
        print(f"z={zs:+.2f} site={np.round(site,3)} 方块移动 {np.linalg.norm(b[:2]-blk[:2])*1000:.0f}mm")

    h, w = tiles[0].shape[:2]
    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite("out/pose_ladder.png", sheet)
    print("拼图 out/pose_ladder.png")


if __name__ == "__main__":
    main()
