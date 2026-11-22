# -*- coding: utf-8 -*-
"""从 cube30(slide) 生成 hinge 版分类场景：恢复原始 hinge 关节+body几何。

保留：平板指面(物理夹持)、力矩±15、盒壁10mm、30mm方块、3色盒。
改动：moving_jaw body pos/quat 回原始，joint slide→hinge，actuator gripper 改角度。
平板指面 pos 暂用原始 flat_fingers 值，后续标定再调。
"""
import os, re
HERE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'so101')
SRC='scene_sort_cube30.xml'; DST='scene_sort_hinge.xml'
s=open(os.path.join(HERE,SRC),encoding='utf-8').read()

# 1) moving_jaw body pos/quat 恢复原始
s=s.replace('<body name="moving_jaw_so101_v1" pos="0.020334 0.018832 -0.013698" quat="0.707107 0.707107 -1.85362e-08 1.85362e-08">',
            '<body name="moving_jaw_so101_v1" pos="0.0202 0.0188 -0.0234" quat="0.707107 0.707107 -1.85362e-08 1.85362e-08">',1)
# 2) joint slide -> hinge
old='<joint name="gripper" class="sts3215" type="slide" range="0 0.09" axis="0.974561 -0.224124 0"/>'
new='<joint name="gripper" class="sts3215" type="hinge" axis="0 0 1" range="-0.17453297762778586 1.7453291995659765"/>'
assert old in s
s=s.replace(old,new,1)
# 3) actuator gripper: forcerange ±15, ctrlrange 角度
s=re.sub(r'(<position[^>]*name="gripper"[^>]*forcerange=")[^"]*("\s+ctrlrange=")[^"]*(")',
         r'\g<1>-15 15\g<2>-0.17453 1.74533\g<3>',s)
# 4) 平板指面 pos 恢复原始 flat 值（未数值对齐）
s=s.replace('pos="-0.0006664 0.0013630 -0.0799924"','pos="-0.0019706 0.00133819 -0.0875388"',1)
s=s.replace('pos="-0.0073829 -0.0538381 0.0187647"','pos="-0.00868711 -0.0613841 0.0187895"',1)
open(os.path.join(HERE,DST),'w',encoding='utf-8',newline='\n').write(s)
print('生成',DST)
# 验证加载
import mujoco
m=mujoco.MjModel.from_xml_path(os.path.join(HERE,DST))
j=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,'gripper')
print('joint type=%d(2=slide,3=hinge) range=%s'%(m.jnt_type[j],__import__('numpy').round(m.jnt_range[j],3)))
