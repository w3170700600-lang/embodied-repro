# -*- coding: utf-8 -*-
"""把 slide 夹爪轴改成水平（去掉 0.105 的 z 分量），消除"合爪时板升降"的耦合。"""
import os
import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "so101")
OLD = 'axis="0.969135 -0.222876 0.105373"'
v = np.array([0.969135, -0.222876, 0.0])
v /= np.linalg.norm(v)
NEW = 'axis="%.6f %.6f 0"'.replace("%.6f", "%.6f") % (v[0], v[1])

def build(src, dst):
    s = open(os.path.join(HERE, src), encoding="utf-8").read()
    if OLD not in s:
        print("  未找到原 axis，跳过", src)
        return
    s = s.replace(OLD, NEW)
    open(os.path.join(HERE, dst), "w", encoding="utf-8", newline="\n").write(s)
    print("  %s -> %s  axis=%s" % (src, dst, NEW))

if __name__ == "__main__":
    build("scene_task_grip.xml", "scene_task_grip2.xml")
    build("scene_sort_grip.xml", "scene_sort_grip2.xml")
