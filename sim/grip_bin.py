# -*- coding: utf-8 -*-
"""给 task_grip 场景加一个目标盒（4 面墙，60mm 内腔，25mm 高）。"""
import os

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "so101")
SRC, DST = "scene_task_grip.xml", "scene_task_bin.xml"
BIN = (0.150, -0.235)

WALL = ('    <geom name="%s" type="box" size="%s" pos="%s" '
        'friction="0.9 0.05 0.001" rgba="0.30 0.30 0.32 1"/>\n')

def main():
    s = open(os.path.join(HERE, SRC), encoding="utf-8").read()
    if "target_bin" in s:
        print("已存在盒子，跳过")
        return
    body = ['    <body name="target_bin" pos="%.4f %.4f 0">\n' % BIN]
    body.append(WALL % ("bin_n", "0.033 0.004 0.0125", "0 0.033 0.0125"))
    body.append(WALL % ("bin_s", "0.033 0.004 0.0125", "0 -0.033 0.0125"))
    body.append(WALL % ("bin_e", "0.004 0.033 0.0125", "0.033 0 0.0125"))
    body.append(WALL % ("bin_w", "0.004 0.033 0.0125", "-0.033 0 0.0125"))
    body.append("    </body>\n")
    s = s.replace("  </worldbody>", "".join(body) + "  </worldbody>", 1)
    open(os.path.join(HERE, DST), "w", encoding="utf-8", newline="\n").write(s)
    print("生成 %s（盒子在 %.3f,%.3f，内腔 58mm）" % (DST, *BIN))

if __name__ == "__main__":
    main()
