# -*- coding: utf-8 -*-
"""保留slide物理，只修视觉：移动爪视觉mesh改挂到hinge视觉body。

物理：plate_moving_jaw 碰撞板仍在 slide body 上（平行夹持，分类3/3不变）
视觉：移动爪 mesh 移到新 body，hinge 关节通过 equality 跟随 slide 位移，
      张开时像剪刀绕轴摆开（不飞）。
"""
import os

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "so101")
SRC = "scene_sort_cube30.xml"
DST = "scene_sort_visual.xml"
s = open(os.path.join(HERE, SRC), encoding="utf-8").read()

# 1) 从 slide body 里删掉视觉 mesh（保留 collision mesh 和 plate）
visual_line = ('<geom class="visual" pos="0 0 0.0189" quat="1 0 0 0" '
               'material="moving_jaw_so101_v1_material" mesh="moving_jaw_so101_v1"/>')
assert visual_line in s, "没找到移动爪视觉mesh"
s = s.replace(visual_line, "", 1)

# 1b) slide body 里的 collision mesh 虽 contype=0，但 group=3 仍会渲染（就是"飞"的元凶）
#     它不参与物理（物理靠 plate_moving_jaw），直接删掉
coll_line = ('<geom class="collision" pos="0 0 0.0189" quat="1 0 0 0" type="mesh" '
             'contype="0" conaffinity="0" material="moving_jaw_so101_v1_material" mesh="moving_jaw_so101_v1"/>')
assert coll_line in s, "没找到collision mesh"
s = s.replace(coll_line, "", 1)

# 2) 在 gripper body 内、slide body 之后插入视觉 body
#    hinge 关节 axis 0 0 1（局部），通过 equality 跟随 slide 位移
#    标定(calibrate_jaw_visual.py): 爪尖间隙=20.7mm+1.44mm/deg, 物理板距=12.2+0.945*slide(mm)
# 视觉body位置 = 物理slide body的局部pos/quat（对齐版），这样闭合时视觉与物理重合
VISUAL_BODY = (
    '\n                <body name="jaw_visual" pos="0.0202 0.0188 -0.0234" '
    'quat="0.707107 0.707107 0 0">'
    '\n                  <joint name="jaw_visual_hinge" type="hinge" axis="0 0 1" '
    'range="-0.3 1.6" limited="false" damping="0.001"/>'
    '\n                  <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-9 1e-9 1e-9"/>'
    '\n                  <geom class="visual" pos="0 0 0.0189" quat="1 0 0 0" '
    'material="moving_jaw_so101_v1_material" mesh="moving_jaw_so101_v1"/>'
    '\n                </body>\n'
)
anchor = '                  <geom name="plate_moving_jaw_so101_v1"'
idx = s.index(anchor)
# slide body 的闭合标签：plate 行之后第一个独立成行的 16空格 </body>
close = s.index('\n                </body>', idx)
insert_at = close + len('\n                </body>')   # 闭合标签之后
s = s[:insert_at] + VISUAL_BODY + s[insert_at:]

# 3) 不用 equality（视觉body无执行器，软约束拉不动）；
#    改由 SlideSim 在 reset/cmd 里直接同步 qpos = 11.58*slide - 0.110。场景保持纯净。
EQ = ''
s = s.replace('  <actuator>', EQ + '  <actuator>', 1)
open(os.path.join(HERE, DST), "w", encoding="utf-8", newline="\n").write(s)
print("生成", DST)

import mujoco
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, DST))
print("nq=%d nu=%d njnt=%d neq=%d" % (m.nq, m.nu, m.njnt, m.neq))
j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "jaw_visual_hinge")
print("visual hinge type=%d" % m.jnt_type[j])
