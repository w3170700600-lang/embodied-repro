# -*- coding: utf-8 -*-
"""把方块缩到 20mm，看三个能放得下。"""
import os

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "so101")
SRC, DST = "scene_task_grip6.xml", "scene_task_grip7.xml"
OLD = 'name="cube_geom" size="0.015 0.015 0.015"'
NEW = 'name="cube_geom" size="0.010 0.010 0.010"'

def main():
    s = open(os.path.join(HERE, SRC), encoding="utf-8").read()
    if OLD not in s:
        print("!! 未找到 cube_geom")
        return
    open(os.path.join(HERE, DST), "w", encoding="utf-8", newline="\n").write(s.replace(OLD, NEW))
    print("生成 %s（方块 30mm -> 20mm）" % DST)

if __name__ == "__main__":
    main()
