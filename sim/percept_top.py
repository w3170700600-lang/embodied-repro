# -*- coding: utf-8 -*-
"""顶面结构分割：从"颜色连通域 bbox"改为"顶面四边形 → 对角线交点"。

为什么改（实测根因）：
  原来的 bbox 中心法把方块和**同色盒壁**当成一个连通域（实测 93×99、面积 2496），
  中心被拉向盒壁 → 定位偏 15mm+ → 抓空。混合方案剩余 3/10 失败里 2 例是它。

结构性修复的三层：
  1. 形状先验排除：盒壁是**静止的已知刚体**，位置固定 → 用世界坐标投影出盒区多边形，
     直接从掩码里剔除。真机上等价于开机时标一次盒区（相机固定、盒子不动）。
  2. 亮度分层取顶面：顶面法向 +z 正对顶光，亮度 255/226/255；
     侧面法向水平，164/141/174。阈值按色固定，落在两峰之间。
  3. 射影几何取中心：正方形顶面对角线的交点在**任何**射影变换下仍是四边形对角线交点，
     所以"拟合顶面四边形 → 求对角线交点"给出的是顶面中心投影的**精确**解，
     不像 bbox/质心那样随可见侧面面积漂移（那正是原来偏 5~15mm 的来源）。

遮挡处理：夹爪靠近时会挡住顶面。所以接管前先把臂抬回停靠位（HOME）再检测。
"""
import cv2
import numpy as np

IMG = 512

# 色相区间（OpenCV H 是 0–180）。**H 由材质决定，与光照强度/色温无关**——
# 实测红 H=0、绿 H=64、蓝 H=113，在亮度±40%、暖光、冷光、强侧光下几乎不动。
# 旧的固定 RGB 阈值（r>110 & r>g+45）只是"在这套渲染参数下刚好成立"的经验值，
# 真机换相机/换曝光就废，而且亮度降 40% 时绿块召回从 97% 掉到 90%。
HSV_RANGE = {"red": ((0, 14), (160, 180)), "green": ((35, 90),), "blue": ((95, 140),)}
# S_MIN 必须够高：灰桌面在暖光/冷光下 S 会升到 ~90 且色相正好滑进红/蓝区间，
# 实测 S_MIN=60 时整张桌子（16 万像素）被当成红方块。而三色方块的 S 中位 208、p5 169，
# 纯色塑料和灰布面之间有很宽的间隙，取 150 两边都安全。
S_MIN, V_MIN = 150, 30
TOP_FRAC = 0.72      # 顶面亮度阈值 = 该色掩码内 V 的 98 分位 × 该比例
MIN_AREA = 150
# 顶面应占整块方块的 40%~55%（实测）。超过这个比例说明侧面混进顶面了
# （光照过曝使顶面/侧面亮度比失效），此时改用几何法。
TOP_FRAC_MAX = 0.70


def color_mask(img, color):
    """按色相取该色像素。饱和度/亮度门限放得很宽松——它们只是用来去掉灰白区域，
    真正的"是不是顶面"由后面的亮度分层判断。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mk = np.zeros(h.shape, bool)
    for lo, hi in HSV_RANGE[color]:
        mk |= (h >= lo) & (h <= hi)
    return mk & (s >= S_MIN) & (v >= V_MIN)


def otsu(vals):
    """一维 Otsu 阈值（uint8 域）。"""
    a = np.clip(vals, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(a.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


def lum(img):
    return img.astype(np.int16).max(axis=2)


def diag4(p):
    """按凸包顺序给出 4 顶点，返回对角线 p0-p2 与 p1-p3 的交点。"""
    a, b, c, d = p[0], p[2], p[1], p[3]
    r, s = b - a, d - c
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return None
    t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den
    return a + t * r


def quad_center(cnt):
    """轮廓 → 四边形 → 对角线交点；拟合不出四边形返回 None。"""
    peri = cv2.arcLength(cnt, True)
    for eps in (0.02, 0.04, 0.06, 0.08):
        ap = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(ap) == 4 and cv2.isContourConvex(ap):
            return diag4(ap.reshape(4, 2).astype(float))
    return None


def geom_center(comp):
    """几何法取顶面中心：不依赖任何亮度。

    正方体在俯视相机下的投影是六边形——顶面四边形 + 朝相机侧面的梯形，共享"前上"两点。
    按 y 排序后 **y 最小的 4 点正是顶面四角**（后上左/右，前上左/右），
    最下面 2 点属于侧面底边。求这 4 点的对角线交点即可。
    用它的场合：光照使顶面过曝到 255、顶面/侧面亮度比失效时（亮度法会把侧面一起算进顶面）。
    """
    cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    for eps in (0.012, 0.02, 0.03, 0.045):
        ap = cv2.approxPolyDP(cnt, eps * peri, True).reshape(-1, 2)
        if len(ap) >= 5:          # 至少五边形才说明看得到侧面，上 4 点法才成立
            break
    else:
        return None
    q = ap[np.argsort(ap[:, 1])[:4]].astype(float)
    if len(q) < 4:
        return None
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return diag4(q)


def exclude_mask(shape, polys):
    """把若干凸多边形（盒区投影）从掩码里扣掉。"""
    mk = np.ones(shape[:2], np.uint8)
    for p in polys:
        cv2.fillPoly(mk, [p.astype(np.int32)], 0)
    return mk.astype(bool)


def bin_polys_from_image(img, colors, pad=3, min_area=30):
    """从一张**空盒图**里自动提取盒区多边形，取代"知道盒子世界坐标和尺寸"的假设。

    盒壁围成 U 形，对该色所有像素取凸包正好是盒区外接四边形（含内部空腔）。
    外扩 pad 像素兜住抗锯齿边缘——实测与真值投影的 IoU 0.75，略大一圈，
    但定位误差与真值盒区完全一致（中位 0.61px，零漏检），方向是安全的。

    要求：拍这张图时盒子是空的、方块不在视野里。真机上就是开机时的自然状态。
    """
    out = []
    for c in colors:
        mk = color_mask(img, c).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mk, 8)
        keep = np.zeros_like(mk)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] >= min_area:
                keep[lab == k] = 1
        pts = cv2.findNonZero(keep)
        if pts is None:
            out.append(None)
            continue
        hull = cv2.convexHull(pts).astype(np.int32)
        if pad:
            m2 = np.zeros(mk.shape, np.uint8)
            cv2.fillPoly(m2, [hull], 1)
            m2 = cv2.dilate(m2, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
            hull = cv2.convexHull(cv2.findNonZero(m2)).astype(np.int32)
        out.append(hull)
    return out


def top_candidates(img, color, excl=None):
    """返回该色所有"顶面"候选 [(cx, cy, area, ok)]。

    顺序：色相掩码 → 扣盒区 → 取整块连通域 → **顶面定位（亮度法 / 几何法自动切换）**
          → 形状门限 → 对角线交点。

    为什么两套方法自动切换：
      正常光照下顶面/侧面亮度比很稳定（红 164/255、绿 141/226、蓝 174/255），
      用 0.72·Vmax 切一刀既准又快（实测像素误差中位 0.57px）。
      但光照变强时顶面先过曝到 255 饱和，侧面还在往上走，这个比值就失效，
      亮度法会把侧面并进顶面 → 偏 8~15px。
      判据用"顶面面积 / 整块面积"：正常在 0.40~0.55，侧面混入会冲到 0.8 以上，
      这时改用纯几何的几何法（不碰亮度），代价是精度降到 ~1.7px，但不会崩。
    """
    mk = color_mask(img, color)
    if excl is not None:
        mk &= excl
    if not mk.any():
        return []
    mk = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mk, 8)
    V = lum(img)
    out = []
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if a < MIN_AREA:
            continue
        if not (12 <= w <= 90 and 10 <= h <= 80):
            continue
        comp = (lab == k)
        vmax = float(np.percentile(V[comp], 98))
        top = comp & (V >= TOP_FRAC * vmax)
        top = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(bool)
        c0, ok = None, True
        if top.sum() >= 0.15 * a and top.sum() <= TOP_FRAC_MAX * a:
            cnts, _ = cv2.findContours(top.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                c0 = quad_center(max(cnts, key=cv2.contourArea))
        if c0 is None:
            c0 = geom_center(comp)
            ok = False
        if c0 is None:
            continue
        out.append((float(c0[0]), float(c0[1]), int(a), ok))
    return out


def pick(cands, hint=None):
    """从候选里挑目标：取面积最大（同色盒壁已扣掉，同场只有一个该色方块）。

    hint 仅在面积接近（±20%）时用来打破平局 —— 策略位置只准到 30mm 量级，
    但足以区分画面里相距 50mm 以上的两块同色物。
    """
    if not cands:
        return None
    if hint is None:
        return max(cands, key=lambda c: c[2])
    best = max(cands, key=lambda c: c[2])
    close = [c for c in cands if c[2] > 0.8 * best[2]]
    if len(close) > 1:
        return min(close, key=lambda c: np.hypot(c[0] - hint[0], c[1] - hint[1]))
    return best


def bin_signature(polys):
    """盒区指纹：每色的质心 (cx, cy) 与面积。用于**相机位姿自检**。

    为什么需要它：实测相机只要绕 z 转 2°，单应就失配到 16~20mm（超过抓取容差），
    而转 2° 在画面上几乎看不出来。盒壁是静止刚体，所以"盒壁的像素位置变了"
    就是"相机被挪动/碰歪了"的直接证据——比任何外观检查都可靠。
    """
    out = []
    for p in polys:
        if p is None:
            out.append(None)
            continue
        M = cv2.moments(p)
        if M["m00"] <= 0:
            out.append(None)
            continue
        out.append((M["m10"] / M["m00"], M["m01"] / M["m00"], float(cv2.contourArea(p))))
    return out


def signature_drift(ref, cur):
    """返回 (最大质心偏移px, 最大面积变化比例)。null 项跳过。"""
    dp, da = 0.0, 0.0
    for a, b in zip(ref, cur):
        if a is None or b is None:
            continue
        dp = max(dp, float(np.hypot(a[0] - b[0], a[1] - b[1])))
        if a[2] > 0:
            da = max(da, abs(b[2] - a[2]) / a[2])
    return dp, da


class WorldMap:
    """像素 → 桌面世界坐标：单应变换 + 最近邻残差表。

    单应是物理模型（顶面共面），残差表补的是"四边形拟合在不同位置系统性偏 0.5~1px"
    这部分（来自轮廓抗锯齿与 approxPolyDP 切角），4 邻域反距离加权插值。
    """

    def __init__(self, color, tag="out/calib_top_%s.npz"):
        z = np.load(tag % color)
        self.H = z["H"]
        self.pix = z["pix"]
        self.res = z["resid"]

    def __call__(self, px, py):
        q = self.H @ np.array([px, py, 1.0])
        xy = q[:2] / q[2]
        d = np.hypot(self.pix[:, 0] - px, self.pix[:, 1] - py)
        k = np.argsort(d)[:4]
        w = 1.0 / np.maximum(d[k], 1.0)
        return xy + (self.res[k] * w[:, None]).sum(0) / w.sum()
