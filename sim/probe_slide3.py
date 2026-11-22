"""扫平动夹爪的开/合开口：找到既不推走方块、又能夹住的组合。

经验换算：两爪间距 ≈ slide × 1.4（slide 30mm 时间距约 42mm），
所以对 30mm 方块，合爪目标 ≈ 21mm；接近时用 32~40mm。
"""
import numpy as np

from grasp_slide import run, SCENES

scene = SCENES["task"]
print(f"{'张开':>6}{'合上':>6}{'峰值':>8}{'停下':>7}{'停2s后':>8}   结果")
best = None
for op in (0.032, 0.036, 0.040):
    for cl in (0.018, 0.021, 0.024):
        peak, zs, zh = run(scene, (0.245, -0.195), slide_open=op, slide_close=cl,
                           hold_s=2.0, verbose=False)
        tag = "✓ 抓住" if zh > 0.05 else ("抬起但滑落" if peak > 0.04 else "没抓起来")
        print(f"{op*1000:6.0f}{cl*1000:6.0f}{peak*1000:+8.0f}{zs:7.3f}{zh:8.3f}   {tag}")
        if best is None or zh > best[0]:
            best = (zh, op, cl)
print(f"\n最好：张开 {best[1]*1000:.0f}mm 合 {best[2]*1000:.0f}mm -> 停住后 z={best[0]:.3f}")
