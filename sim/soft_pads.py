# -*- coding: utf-8 -*-
"""软指垫：缩短板长（让板底离开桌面）+ 软化接触。直接改 XML 文本，位置不动。

根因：板 34mm 长，合爪时移动板角点伸到 z=-0.34mm（桌面以下），被桌面顶住，
3.35N 夹紧力推不动 slide，合爪整个卡死。
"""
import os

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "so101")
PAIRS = [("scene_task_slide_flat.xml", "scene_task_grip.xml"),
         ("scene_sort_slide_flat.xml", "scene_sort_grip.xml")]

SIZE_OLD = ['size="0.017 0.009 0.00225"', 'size="0.017 0.009 0.002"']
SIZE_NEW = ['size="0.011 0.009 0.00225"', 'size="0.011 0.009 0.002"']
SOL_OLD = 'solref="0.004" solimp="0.95 0.99"'
SOL_NEW = 'solref="0.006 1" solimp="0.85 0.95 0.003 0.5 2"'
FRIC_OLD = 'friction="1.2 0.01 0.001"'
FRIC_NEW = 'friction="2.0 0.05 0.001"'


def build(src, dst, soft=True):
    s = open(os.path.join(HERE, src), encoding="utf-8").read()
    n = 0
    for o, nw in zip(SIZE_OLD, SIZE_NEW):
        if o in s:
            s = s.replace(o, nw)
            n += 1
    if soft:
        s = s.replace(SOL_OLD, SOL_NEW).replace(FRIC_OLD, FRIC_NEW)
    # 执行器力矩上限：原来 ±3.35 太小，手臂下垂 8.8° 到不了方块高度
    s = s.replace('forcerange="-3.35 3.35"', 'forcerange="-15 15"')
    # 夹爪 body 与桌面不产生碰撞：板底离桌只有 1.7mm，合爪时会被桌面顶死
    # **关键**：两块板沿长轴平移 1.2mm，让板底从 -1.4mm 抬到约 -0.1mm。
    # 实测这是唯一能同时满足"板底不穿透桌面"和"板覆盖方块中部"的位置：
    #   dx=0     板底 -1.4mm → 板被桌面顶死，合爪卡住，方块 z 不动
    #   dx=0.0012 板底 -0.1mm → 抓住，抬升 121~137mm
    #   dx>=0.0014 板底 >20mm → 夹空，方块不动
    DX = 0.0012
    s = s.replace('pos="-0.0019706 0.00133819 -0.0875388"',
                  'pos="%.7f 0.00133819 -0.0875388"' % (-0.0019706 + DX))
    s = s.replace('pos="-0.00868711 -0.0613841 0.0187895"',
                  'pos="%.8f -0.0613841 0.0187895"' % (-0.00868711 + DX))
    # 桌面低摩擦：板底必然贴着桌面滑，高摩擦会让合爪被锁死
    s = s.replace('type="box" friction="0.9 0.02 0.001"', 'type="box" friction="0.05 0.02 0.001"')
    if "<contact>" not in s:
        s = s.replace("<equality>",
                      '<contact>\n    <exclude body1="gripper" body2="world"/>\n  </contact>\n\n  <equality>', 1)
    open(os.path.join(HERE, dst), "w", encoding="utf-8", newline="\n").write(s)
    print("  %s -> %s  (改 size %d 处%s)" % (src, dst, n, ", +软化接触" if soft else ""))


def main():
    build(PAIRS[0][0], PAIRS[0][1], soft=True)
    build(PAIRS[1][0], PAIRS[1][1], soft=True)


if __name__ == "__main__":
    main()
