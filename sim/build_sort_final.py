# -*- coding: utf-8 -*-
"""生成最终分类场景：对齐指板（grip6）+ 20mm 方块 + 3 色盒。"""
import os
import re

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "so101")

# task_grip6 的对齐指板 pos（已验证两板等高 15mm）
PAD_POS = {
    "plate_gripper": "pos=\"-0.0006664 0.0013630 -0.0799924\"",
    "plate_moving_jaw_so101_v1": "pos=\"-0.0073829 -0.0538381 0.0187647\"",
}


def main():
    s = open(os.path.join(HERE, "scene_sort_grip2.xml"), encoding="utf-8").read()

    # 1) 移植对齐指板
    for name, newpos in PAD_POS.items():
        pat = r'(<geom name="%s"[^>]*?)pos="[^"]+"' % name
        s, n = re.subn(pat, r'\1' + newpos, s, count=1)
        print("  指板 %-28s 替换 %d 处" % (name, n))

    # 1b) moving_jaw body pos 也要移植（align_jaw 的关键对齐量）
    oldj = '<body name="moving_jaw_so101_v1" pos="0.0202 0.0188 -0.0234"'
    newj = '<body name="moving_jaw_so101_v1" pos="0.020334 0.018832 -0.013698"'
    if oldj in s:
        s = s.replace(oldj, newj, 1)
        print("  moving_jaw body pos 已对齐")

    # 1c) forcerange 也要移植（±3.35 会让抓取位下垂 6°）
    n_fr = s.count('forcerange="-3.35 3.35"')
    s = s.replace('forcerange="-3.35 3.35"', 'forcerange="-15 15"')
    print("  forcerange ±3.35 -> ±15  替换 %d 处" % n_fr)

    # 1d) 盒壁降到 10mm：25mm 盒壁会挡住夹爪从上方抓取盒区方块
    # 盒壁 geom: size="0.0025 0.035 0.0125" pos="X Y 0.0175"
    #         或 size="0.035 0.0025 0.0125" pos="X Y 0.0175"
    n_wall = 0
    for sz in ('0.0025 0.035 0.0125', '0.035 0.0025 0.0125'):
        n_wall += s.count('size="%s"' % sz)
    s = s.replace('size="0.0025 0.035 0.0125"', 'size="0.0025 0.035 0.005"')
    s = s.replace('size="0.035 0.0025 0.0125"', 'size="0.035 0.0025 0.005"')
    # 所有盒壁 pos 的 z: 0.0175 -> 0.0075（用正则，覆盖不同的 x/y）
    import re as _re
    s, n_pos = _re.subn(r'(pos="[^"]+?) 0\.0175"', r'\1 0.0075"', s)
    print("  盒壁 25mm -> 10mm: size %d 处, pos %d 处" % (n_wall, n_pos))

    # 2) 方块 30mm -> 20mm，mass 0.03 -> 0.012（按体积比例）
    s = s.replace('size="0.015 0.015 0.015" type="box" condim="4"',
                  'size="0.010 0.010 0.010" type="box" condim="4"')
    s = s.replace('solref="0.004" mass="0.03" material="mat_',
                  'solref="0.004" mass="0.009" material="mat_')

    dst = os.path.join(HERE, "scene_sort_final.xml")
    open(dst, "w", encoding="utf-8", newline="\n").write(s)
    print("生成 %s" % dst)
    print("  方块 20mm / 9g，指板对齐 15mm，3 色盒保留")


if __name__ == "__main__":
    main()
