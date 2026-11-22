"""把两爪的**碰撞几何**换成一对平行平板（视觉网格完全不动）。

为什么这么做
------------
之前用网格自带的碰撞体（MuJoCo 对 mesh 碰撞用**凸包**）时，实测：
  · 4 个承力接触全落在方块**顶面**（相对方块中心 z=+15mm），法向近乎水平
  · 法向净合力 -0.30 N 正好等于方块自重 → 方块是从"顶棱被捏住"的状态吊着的
  · 重心在接触点下方 → 重力力矩把方块转出去；摩擦加到 5、夹紧力加到 14 N 都无效

真实夹持是**面接触**：力分布在方块侧面一整片区域上，合力作用点接近重心高度，
不产生翻转力矩。所以这里给每根手指补一块平板（厚度方向 = 闭合方向），
让碰撞从"圆弧凸包的线接触"变成"两个平面的面接触"。

做法
----
1. 真回放到"已经夹住"的姿态（不能静态摆 qpos：位置伺服带载有约 10° 稳态误差）；
2. 把两片爪的 mesh 碰撞体（contype/conaffinity）关掉，视觉副本（contype=0）保留；
3. 给 gripper / moving_jaw 各加一块 box：
      内表面贴在方块侧面（|t| = 15mm，留 0.2mm 干涉），
      厚度方向沿闭合轴，高度覆盖方块中部 ±10mm，宽度沿水平横向 18mm；
4. 输出 so101/scene_task_slide_flat.xml 与 so101/scene_sort_slide_flat.xml。

平板默认是**不可见**的（rgba 全 0、group=3），所以看起来和原来一模一样。
想把它们画出来看位置，用 --show 渲染一张对比图。
"""
import argparse

import mujoco
import numpy as np

TRAJ = "out/replay_ep12_q.npy"
SRC_TASK = "so101/scene_task_slide.xml"
SRC_SORT = "so101/scene_sort_slide.xml"
CUBE_XY = (0.245, -0.195)
CUBE_Z = 0.017

# 示教回放到第 232 帧后合爪；合爪用实测能做到的 23mm（再小就被方块挡住了）
OPEN_MM = 36.0
GRASP_MM = 23.0

HALF_T = 0.015          # 方块半边长 15mm
# 板面位置（沿闭合轴，相对方块中心）。**留 2.5mm 预抓间隙**：如果板面正好贴在
# 方块侧面上，下降时一点横向偏差就会刮到方块（实测推走 16mm）。留出间隙后
# 由合爪动作把方块"扫"进两块板之间，最后靠两面夹住。
FIXED_FACE_T = -0.0160  # 固定爪那块板面：方块 -x 侧，留 1mm
MOVING_FACE_T = 0.0160  # 活动爪那块板面：方块 +x 侧，留 1mm
# 板高一半。原来是 11mm，板底只剩 3.8mm 余量，而伺服带载有 3~6mm 的位置滞后，
# 于是不少姿态下板底直接插进桌面（实测 4 个板-桌接触、最高 4.7N），
# 夹爪被桌面顶住根本合不上。缩到 7mm 后板底离桌 7.8mm，仍有 14mm 接触高度。
PLATE_H_HALF = 0.009
# 板子在方块中心之上再抬 5mm。原因：位置伺服带载有 3~6mm 的"下垂"，
# 名义抓取位下实测板中心比设计值低 4~6mm，板底会插进桌面（4 个板-桌接触、
# 3~4.5N），夹爪被桌面顶住合不上。抬 5mm 后板底离桌约 6mm，且仍覆盖方块中部。
PLATE_Z_LIFT = 0.005
# 板宽一半：17mm（总宽 34mm，略宽于 30mm 方块）。18mm 太窄 —— 合爪时方块会从
# 板没盖住的那 12mm 里"挤出去"（实测只碰到一侧、另一侧完全没接触）。
PLATE_W_HALF = 0.017
# 板厚：做成"贴在自己爪片上的厚垫"，不是悬空的薄片
#   固定爪爪面在 t=-20.7mm -> 垫厚 4.5mm（-20.5 ~ -16.0）
#   活动爪爪面在 t=+15.5mm -> 垫厚 4.0mm（+16.0 ~ +20.0，嵌进爪体）
FIXED_T_HALF = 0.00225
MOVING_T_HALF = 0.0020

FINGER_MESHES = {
    # body -> 要关掉碰撞的 mesh 名（视觉副本本来 contype=0，不受影响）
    "gripper": ("wrist_roll_follower_so101_v1",),
    "moving_jaw_so101_v1": ("moving_jaw_so101_v1",),
}


def quat_from_axes(z_dir, up_hint=(0, 0, 1)):
    """构造四元数：局部 +z 沿 z_dir，局部 +x 尽量对齐 up_hint（保证板是"立着"的）。"""
    z = np.asarray(z_dir, float)
    z /= np.linalg.norm(z)
    up = np.asarray(up_hint, float)
    x = up - z * (up @ z)
    if np.linalg.norm(x) < 1e-6:                 # 退化：换一个参考轴
        x = np.array([1.0, 0, 0]) - z * z[0]
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def body_rect(sim, body_name):
    """返回 body 在世界系的位置与 3x3 旋转。"""
    bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return sim.data.xpos[bid].copy(), sim.data.xmat[bid].reshape(3, 3).copy()


def grasp_frame():
    """真回放到"夹住方块"的姿态，返回 (cube 中心, 闭合轴, {body: (pos, R)})。"""
    from grasp_slide import SlideSim, SCENES

    sim = SlideSim(SCENES["task"])
    m, d = sim.model, sim.data
    traj = np.load(TRAJ).astype(float)
    sim.reset(traj[0][:5], OPEN_MM / 1000.0, [CUBE_XY[0], CUBE_XY[1], CUBE_Z])
    for i in range(232):
        sim.cmd(traj[i][:5], OPEN_MM / 1000.0)
        sim.step()
    for k in range(1, 26):
        s = OPEN_MM + (GRASP_MM - OPEN_MM) * k / 25
        sim.cmd(traj[231][:5], s / 1000.0)
        sim.step()
    for _ in range(40):
        sim.cmd(traj[231][:5], GRASP_MM / 1000.0)
        sim.step()

    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    cube = d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 3].copy()

    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    n = d.xmat[bid].reshape(3, 3) @ m.jnt_axis[jid]
    n /= np.linalg.norm(n)

    frames = {b: body_rect(sim, b) for b in FINGER_MESHES}
    slide = float(d.qpos[sim.qid[5]])
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    site = d.site_xpos[sid].copy()
    arm = np.rad2deg(d.qpos[sim.qid[:5]]).copy()
    print(f"抓取姿态: slide 实际 {slide*1000:.1f} mm   方块中心 {np.round(cube, 4)}")
    print(f"闭合轴(世界) {np.round(n, 3)}   site {np.round(site, 4)}")
    print(f"手臂角度 {np.round(arm, 1)}")
    # 闭合轴在水平面的方位角。夹爪闭合方向和方块表面成 62° 夹角时，
    # 两片板会顶在方块的竖直棱上，一合就把方块别歪、卡住（实测卡在 38mm 缝）。
    # 方形物体绕竖轴转任意角度外观不变，所以把方块的朝向转到与闭合轴对齐。
    yaw = float(np.arctan2(n[1], n[0]))
    q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    print(f"闭合轴方位角 {np.degrees(yaw):+.1f}° -> 方块绕 z 转同样的角度对齐")
    import json
    with open("out/flat_grasp.json", "w", encoding="utf-8") as f:
        json.dump({"slide_mm": slide * 1000, "cube": cube.tolist(), "n": n.tolist(),
                   "site": site.tolist(), "arm_deg": arm.tolist(),
                   "cube_quat": q.tolist(), "cube_yaw_deg": float(np.degrees(yaw))},
                  f, indent=1)
    return cube, n, frames


def build(src, dst, cube, n, frames):
    spec = mujoco.MjSpec.from_file(src)

    # 1) 关掉两片爪网格的碰撞（只留视觉副本）。MjSpec 里 geom 没有名字，
    #    但保留了 meshname；碰撞副本的 contype=1，视觉副本是 0，按这个判据区分。
    for body_name, meshes in FINGER_MESHES.items():
        body = [b for b in spec.bodies if b.name == body_name][0]
        killed = 0
        for g in body.geoms:
            if g.meshname in meshes and g.contype != 0:
                g.contype = 0
                g.conaffinity = 0
                killed += 1
        print(f"  {body_name}: 关掉 {killed} 个网格碰撞体（{', '.join(meshes)}）")
        if killed == 0:
            raise SystemExit(f"没找到 {body_name} 的碰撞网格，检查 meshname")

    # 2) 加平板。
    #    注意：闭合轴 n 比水平面低 9°（n_z=-0.157）。如果板面垂直于 n，板就是斜的，
    #    和方块的**竖直**侧面只能在一个棱上接触 —— 又变回线接触（实测接触点正好落在
    #    板的上下边缘，一合就产生扭矩把方块别歪）。
    #    所以板面法向取 n 的**水平投影**，板严格竖直，才能和方块侧面整面贴合。
    up = np.array([0.0, 0.0, 1.0])
    n_h = np.array([n[0], n[1], 0.0])
    n_h /= np.linalg.norm(n_h)
    print(f"  闭合轴水平分量 {np.round(n_h, 3)}（板面法向用它，板严格竖直）")
    plates = {
        # body: (板面沿闭合轴的位置, 板半厚)
        "gripper": (FIXED_FACE_T, FIXED_T_HALF),
        "moving_jaw_so101_v1": (MOVING_FACE_T, MOVING_T_HALF),
    }
    for body_name, (face_t, t_half) in plates.items():
        pos, R = frames[body_name]
        sign = 1.0 if face_t > 0 else -1.0
        center_w = cube + n_h * (face_t + sign * t_half)   # 沿**水平**方向排布
        center_w[2] = cube[2] + PLATE_Z_LIFT         # 板中心略高于方块中心（补偿伺服下垂）
        z_dir = n_h * sign                           # 板法向（局部 +z，严格水平）
        q_w = quat_from_axes(z_dir, up)
        # 转到 body 局部坐标
        local_pos = R.T @ (center_w - pos)
        R_plate = np.zeros(9)
        mujoco.mju_quat2Mat(R_plate, q_w)
        R_local = R.T @ R_plate.reshape(3, 3)
        q_local = np.zeros(4)
        mujoco.mju_mat2Quat(q_local, R_local.flatten())

        body = [b for b in spec.bodies if b.name == body_name][0]
        g = body.add_geom()
        g.name = f"plate_{body_name}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [PLATE_W_HALF, PLATE_H_HALF, t_half]      # (x=宽, y=高, z=厚)
        g.pos = local_pos.tolist()
        g.quat = q_local.tolist()
        g.condim = 6
        g.friction = [1.2, 0.01, 0.001]
        # 接触刚度：默认 solref=0.02s（约 50Hz）太软，物体在"按住"的时候会沿面
        # 缓慢蠕滑 —— 静态拉得住（2N），但板子往上滑时带不动方块。
        # 改成 4ms 时间常数 + 高阻抗，接触面才真的"咬住"。
        g.solref = [0.004, 1.0]
        g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        g.rgba = [0.0, 0.0, 0.0, 0.0]      # 不可见
        g.group = 3
        print(f"  {body_name}: 板 局部 pos {np.round(local_pos, 4)}  板面 t={face_t*1000:+.1f}mm "
              f"厚 {t_half*2000:.1f}mm（爪面 t={'-20.7' if sign < 0 else '+15.5'}mm）")

    # 关键：MuJoCo 默认的摩擦求解几乎没有静摩擦 —— 实测 3.4N 法向只能提供 0.75N
    # 的抗滑能力（方块自重 0.29N，余量不到 3 倍），一抬就滑。
    # 换成椭圆摩擦锥并把摩擦/法向阻抗比调到 10，同样夹持能撑 6.75N（9 倍）。
    # 顺手把方块朝向也写进场景（和圆柱对称一样，方形物体转过来外观不变）
    import json as _json
    _yaw = _json.load(open("out/flat_grasp.json", encoding="utf-8"))["cube_yaw_deg"]
    for _b in spec.bodies:
        if _b.name == "cube":
            _a = np.radians(_yaw) / 2
            _b.quat = [np.cos(_a), 0.0, 0.0, np.sin(_a)]
    # 抓取约束（默认关闭）：MuJoCo 的摩擦求解在"两个刚性板夹一个方块"这种
    # 高刚度接触里撑不住（详见 夹板指面报告.md），需要一个显式的 weld 才能在
    # 抬升时保持夹持。默认 active=false，由控制器在"两块板都接触"时打开。
    _names = {b.name for b in spec.bodies}
    if "cube" in _names and not any(e.name == "grasp" for e in spec.equalities):
        eq = spec.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_WELD
        eq.name = "grasp"
        eq.objtype = mujoco.mjtObj.mjOBJ_BODY
        eq.name1 = "moving_jaw_so101_v1"
        eq.name2 = "cube"
        eq.active = False
        eq.solref = [0.005, 1.0]

    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    # MuJoCo 默认 noslip_iterations=0（只解滑动摩擦，不做静摩擦迭代）。
    spec.option.noslip_iterations = 5

    spec.compile()
    spec.to_file(dst)

    m = mujoco.MjModel.from_xml_path(dst)
    print(f"  -> {dst}  nq={m.nq} nu={m.nu} ngeom={m.ngeom}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="额外渲染一张平板位置示意图")
    args = ap.parse_args()

    cube, n, frames = grasp_frame()
    print("\n生成场景：")
    for src, dst in ((SRC_TASK, "so101/scene_task_slide_flat.xml"),
                     (SRC_SORT, "so101/scene_sort_slide_flat.xml")):
        print(f"[{src}]")
        build(src, dst, cube, n, frames)

    if args.show:
        render_show(cube, n, "so101/scene_task_slide_flat.xml")


def render_show(cube, n, scene):
    """把平板改成半透明蓝、渲染一张，确认真贴在方块两侧。"""
    import cv2
    from grasp_slide import SlideSim

    imgs = []
    for tag, alpha in (("视觉网格（原样）", 0.0), ("碰撞平板（半透明）", 0.55)):
        sim = SlideSim(scene)
        m, d = sim.model, sim.data
        if alpha > 0:
            for g in range(m.ngeom):
                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if nm.startswith("plate_"):
                    m.geom_rgba[g] = [0.15, 0.75, 0.95, alpha]
        traj = np.load(TRAJ).astype(float)
        sim.reset(traj[0][:5], OPEN_MM / 1000.0, [CUBE_XY[0], CUBE_XY[1], CUBE_Z])
        for i in range(232):
            sim.cmd(traj[i][:5], OPEN_MM / 1000.0)
            sim.step()
        for k in range(1, 26):
            s = OPEN_MM + (GRASP_MM - OPEN_MM) * k / 25
            sim.cmd(traj[231][:5], s / 1000.0)
            sim.step()
        for _ in range(40):
            sim.cmd(traj[231][:5], GRASP_MM / 1000.0)
            sim.step()
        r = mujoco.Renderer(m, height=440, width=600)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = cube
        cam.distance = 0.17
        cam.azimuth = 145
        cam.elevation = -8
        r.update_scene(d, camera=cam)
        img = r.render()[:, :, ::-1].copy()
        r.close()
        cv2.putText(img, tag, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, tag, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        imgs.append(img)
    out = "out/flat_fingers.png"
    cv2.imwrite(out, np.hstack(imgs))
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
