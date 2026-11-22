"""给两爪补平面爪垫，生成 so101/scene_sort_pad.xml。

背景：官方 MJCF 的爪片是弧形的，实测 30mm 方块只被咬住顶部 3mm（接触点 z=0.028，
方块中心 0.015），回放里抬到 101mm 就掉，摆放容忍度只有 ±4mm。
爪垫位置直接用示教帧里的真实接触点（out/pads.json），面法向取接触法向，
这样接触从"圆弧点"变成"平面"，才是能夹住东西的几何。
"""
import json
import os

import mujoco
import numpy as np

import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "so101/scene_sort.xml"
DST = SRC.replace(".xml", "_pad.xml")
if len(sys.argv) > 2:
    PADS = sys.argv[2]
PADS = sys.argv[2] if len(sys.argv) > 2 else "out/pads.json"

# 爪垫尺寸（半长，米）：12mm × 12mm 见方、2mm 厚
PAD_HALF = (0.007, 0.007, 0.001)


def quat_from_z(n):
    """把局部 +z 对齐到 n 的四元数。"""
    n = np.asarray(n, float)
    n /= np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    c = float(z @ n)
    if c > 0.999999:
        return np.array([1.0, 0, 0, 0])
    if c < -0.999999:
        return np.array([0.0, 1, 0, 0])
    axis = np.cross(z, n)
    axis /= np.linalg.norm(axis)
    ang = np.arccos(c)
    s = np.sin(ang / 2)
    return np.array([np.cos(ang / 2), *(axis * s)])


def build():
    with open(PADS, encoding="utf-8") as f:
        pads = json.load(f)
    spec = mujoco.MjSpec.from_file(SRC)

    for body_name, info in pads.items():
        body = [b for b in spec.bodies if b.name == body_name]
        assert body, f"找不到 body {body_name}"
        body = body[0]
        p = np.array(info["pos"], float)
        n = np.array(info["normal"], float)
        n /= np.linalg.norm(n)
        # 沿法向往外挪 1mm，让爪垫内表面正好落在原接触点上
        p = p + n * PAD_HALF[2]
        g = body.add_geom()
        g.name = f"pad_{body_name}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = list(PAD_HALF)
        g.pos = p.tolist()
        g.quat = quat_from_z(n).tolist()
        g.condim = 6
        g.friction = [1.5, 0.005, 0.0001]
        g.rgba = [0.15, 0.75, 0.95, 1.0]
        print(f"{body_name}: 爪垫局部 pos {np.round(p,4)}  法向 {np.round(n,3)}")

    spec.compile()          # to_file 需要先编译
    spec.to_file(DST)
    print(f"已生成 {DST}")

    m = mujoco.MjModel.from_xml_path(DST)
    print(f"编译通过 nq={m.nq} nu={m.nu} ngeom={m.ngeom}")
    for g in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if n.startswith("pad_"):
            print(f"  {n}: type={m.geom_type[g]} size={np.round(m.geom_size[g],4)}"
                  f" condim={m.geom_condim[g]} contype={m.geom_contype[g]}")


if __name__ == "__main__":
    os.makedirs("so101", exist_ok=True)
    build()
