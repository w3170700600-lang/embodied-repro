# -*- coding: utf-8 -*-
"""把移动爪整体抬高 7mm，消除两板高度差（原 -7.1mm）。"""
import os

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "so101")
SRC, DST = "scene_task_grip2.xml", "scene_task_grip4.xml"
OLD = '<body name="moving_jaw_so101_v1" pos="0.0202 0.0188 -0.0234"'
NEW = '<body name="moving_jaw_so101_v1" pos="0.0202 0.0188 -0.0164"'

def main():
    s = open(os.path.join(HERE, SRC), encoding="utf-8").read()
    if OLD not in s:
        print("!! 未找到移动爪 body 定义")
        return
    s = s.replace(OLD, NEW)
    open(os.path.join(HERE, DST), "w", encoding="utf-8", newline="\n").write(s)
    print("生成 %s（移动爪 +7mm）" % DST)

if __name__ == "__main__":
    main()
