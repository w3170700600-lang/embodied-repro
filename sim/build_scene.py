# -*- coding: utf-8 -*-
"""生成两个 MuJoCo 场景：

    so101/scene_task.xml   单方块抓取（第一版，用来回放真机轨迹验证物理）
    so101/scene_sort.xml   分类搬取（3 个彩色物块 + 3 个分类盒）

两个场景共用同一个官方机器人模型 so101_new_calib.xml。

**场景必须和 so101_new_calib.xml 放在同一目录**：include 里的 meshdir="assets"
是相对"含 include 的那个文件"的目录解析的，放到上层目录会报找不到 stl。

用法：
    D:/mujoco-env/Scripts/python.exe build_scene.py
"""
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "so101")

# ---------------------------------------------------------------- 场景参数
# 方块位置是**物理标定**出来的（sweep_grasp.py 网格搜索）：
# 拿真机 ep12 的关节轨迹回放，扫 0.235~0.305 × -0.215~-0.145，
# 只有 (0.245, -0.195) 能把方块夹起来（抬升 107mm）。
# 注意：URDF 里的 gripperframe 站点不是两爪中间，直接用它当方块位置会推走方块。
CUBE_XY = (0.245, -0.195)
CUBE_HALF = 0.015         # 3cm
TABLE_TOP = 0.0

# 分类场景：三色物块 + 三个分类盒
COLORS = {
    "red":   "0.72 0.13 0.13",
    "green": "0.10 0.62 0.16",
    "blue":  "0.13 0.27 0.76",
}
BLOCK_HALF = 0.015        # 3cm 方块
BIN_X = {"red": 0.150, "green": 0.225, "blue": 0.300}
BIN_Y = -0.235
BIN_INNER = 0.060         # 内壁 6cm
BIN_WALL = 0.005
BIN_H = 0.025             # 边高 2.5cm（做浅盘，机械臂才够得进去）

# 物块初始散布区（真机工作空间内：x 0.10~0.34, y -0.27~0.04）
PICK_X = (0.130, 0.310)
PICK_Y = (-0.140, -0.060)

CAM_SINGLE = ((0.10, -0.62, 0.40), (0.235, -0.181, 0.015))
CAM_SORT = ((0.115, -0.575, 0.355), (0.205, -0.130, 0.055))


def cam_xyaxes(campos, lookat, up=(0.0, 0.0, 1.0)):
    """算相机的 right/up 轴（MuJoCo 相机 x=右 y=上 z=朝后）。

    mujoco 4.0 里没有 mju_lookAt 了，这里按定义算：
        z = normalize(campos - lookat);  x = normalize(up × z);  y = z × x
    """
    z = np.array(campos, float) - np.array(lookat, float)
    z /= np.linalg.norm(z)
    x = np.cross(np.array(up, float), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return " ".join(f"{v:.6f}" for v in np.concatenate([x, y]))


HEAD = """<mujoco model="{name}">
  <include file="so101_new_calib.xml" />

  <visual>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.35 0.35 0.35" specular="0.05 0.05 0.05" />
    <global azimuth="150" elevation="-18" />
    <quality shadowsize="2048" />
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.35 0.4 0.45" rgb2="0.05 0.05 0.06"
             width="512" height="3072" />
    <texture type="2d" name="desk" builtin="flat" rgb1="0.12 0.12 0.13" width="512" height="512" />
    <material name="desk" texture="desk" rgba="0.16 0.16 0.17 1" reflectance="0.05" />
    <material name="bin_mat" rgba="0.30 0.30 0.32 1" />
{materials}  </asset>

  <worldbody>
    <light pos="0.2 -0.3 1.2" dir="0 0.25 -1" directional="true" diffuse="0.7 0.7 0.7" />
    <light pos="-0.4 -0.6 0.8" dir="0.4 0.6 -1" directional="true" diffuse="0.25 0.25 0.28" />

    <!-- 桌面：顶面正好在 z=0，与真机底座同高 -->
    <geom name="table" type="box" pos="0.15 -0.15 -0.02"
          size="0.45 0.45 0.02" material="desk" friction="0.9 0.02 0.001" />
{body}
{camera}
  </worldbody>
</mujoco>
"""


def single_body():
    mats = ('    <material name="cube_green" rgba="0.10 0.62 0.16 1" />\n')
    body = f"""
    <!-- 3cm 绿色方块：位置来自物理标定 -->
    <body name="cube" pos="{CUBE_XY[0]} {CUBE_XY[1]} {TABLE_TOP + CUBE_HALF}">
      <freejoint name="cube_free" />
      <geom name="cube_geom" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}"
            material="cube_green" friction="1.2 0.05 0.001" mass="0.03"
            condim="4" solref="0.004 1" />
    </body>
"""
    return mats, body


def sort_body():
    mats = ""
    for c, rgb in COLORS.items():
        mats += f'    <material name="mat_{c}" rgba="{rgb} 1" />\n'

    body = ""
    hw = BIN_INNER / 2
    # ---- 分类盒：底板 + 四面墙（静态 geom，不参与动力学）
    for c, cx in BIN_X.items():
        body += f"\n    <!-- {c} 分类盒 -->\n"
        body += (f'    <geom name="bin_{c}_floor" type="box" pos="{cx:.4f} {BIN_Y} 0.0025" '
                 f'size="{hw + BIN_WALL:.4f} {hw + BIN_WALL:.4f} 0.0025" '
                 f'material="mat_{c}" friction="0.9 0.02 0.001" />\n')
        for sx in (-1, 1):
            body += (f'    <geom type="box" pos="{cx + sx * (hw + BIN_WALL / 2):.4f} {BIN_Y} '
                     f'{BIN_H / 2 + 0.005:.4f}" size="{BIN_WALL / 2:.4f} {hw + BIN_WALL:.4f} '
                     f'{BIN_H / 2:.4f}" material="bin_mat" friction="0.8 0.02 0.001" />\n')
        for sy in (-1, 1):
            body += (f'    <geom type="box" pos="{cx:.4f} {BIN_Y + sy * (hw + BIN_WALL / 2):.4f} '
                     f'{BIN_H / 2 + 0.005:.4f}" size="{hw + BIN_WALL:.4f} {BIN_WALL / 2:.4f} '
                     f'{BIN_H / 2:.4f}" material="bin_mat" friction="0.8 0.02 0.001" />\n')

    # ---- 三个物块（初始位置由环境 reset 随机化）
    xs = [PICK_X[0] + i * (PICK_X[1] - PICK_X[0]) / 2 for i in range(3)]
    for c, x in zip(COLORS, xs):
        body += f"""
    <body name="block_{c}" pos="{x:.4f} {PICK_Y[1]} {BLOCK_HALF}">
      <freejoint name="block_{c}_free" />
      <geom name="block_{c}_geom" type="box" size="{BLOCK_HALF} {BLOCK_HALF} {BLOCK_HALF}"
            material="mat_{c}" friction="1.2 0.05 0.001" mass="0.03"
            condim="4" solref="0.004 1" />
    </body>"""
    return mats, body


def emit(name, mats, body, cam, fname):
    (cp, cl) = cam
    cam_xml = (f'    <!-- 斜俯视：物块、分类盒、机械臂同时在画面内 -->\n'
               f'    <camera name="front" pos="{cp[0]} {cp[1]} {cp[2]}"\n'
               f'            xyaxes="{cam_xyaxes(cp, cl)}" fovy="{58 if name == "so101_sort" else 55}" />')
    xml = HEAD.format(name=name, materials=mats, body=body, camera=cam_xml)
    path = os.path.join(OUT_DIR, fname)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(xml)
    m = mujoco.MjModel.from_xml_path(path)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    print(f"{fname:18s} nq={m.nq:3d} nu={m.nu} nbody={m.nbody:2d} "
          f"执行器 {names[0]}...{names[-1]}  "
          f"关节 {[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(6, m.njnt)]}")
    return m


def main():
    b1 = single_body()
    b2 = sort_body()
    m1 = emit("so101_task", b1[0], b1[1], CAM_SINGLE, "scene_task.xml")
    m2 = emit("so101_sort", b2[0], b2[1], CAM_SORT, "scene_sort.xml")
    assert m1.nu == m2.nu == 6, "执行器数量不对"
    print("OK")


if __name__ == "__main__":
    main()
