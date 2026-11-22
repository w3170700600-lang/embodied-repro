"""把 moving_jaw 的 hinge 关节换成 slide（平动），形状不动。

为什么只要换关节：
  原来两片弧形爪是绕轴"摆"过来的，合爪时爪面会跟着倾斜 ~13°，方块就沿这个斜面滑下去。
  换成平动后，两片爪的朝向**始终不变**、只是平移，爪面天然保持平行 —— 滑落的成因消失，
  而且不需要额外加爪垫（形状保持原样，和真机一致）。

平动轴怎么定：用示教抓取帧里"两爪真实接触点的连线方向"，转成 moving_jaw 的局部坐标。
这样 slide=0 就是原来的"合死"位置，slide=s 就等于把开口撑开 s 米。

用法：
    python slide_jaw.py          # 生成 so101/so101_slide.xml + scene_task_slide.xml + scene_sort_slide.xml
    python slide_jaw.py --dry    # 只打印轴和参数，不写文件
"""
import argparse
import os
import re

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT = os.path.join(HERE, "so101", "so101_new_calib.xml")
SCENE_TASK = os.path.join(HERE, "so101", "scene_task.xml")
SCENE_SORT = os.path.join(HERE, "so101", "scene_sort.xml")
TRAJ = os.path.join(HERE, "out", "replay_ep12_q.npy")
FRAME = 250        # 示教里"已经夹住、方块还在桌面上"的那一帧
CUBE_XY = (0.245, -0.195)   # 回放能抓起来的位置（原爪片，未加爪垫）
CUBE_Z = 0.02
SLIDE_MAX = 0.090  # 最大开口 9cm（原 hinge 100° 时约 107mm，这里取同量级）


def closing_axis_in_jaw():
    """返回 (轴在 moving_jaw 局部坐标下的单位向量, 世界方向, 两爪接触间距, 命中帧)。

    做法：整条示教轨迹回放一遍，找"两爪同时碰到方块"的帧（取最稳的那一帧），
    用那一帧两爪接触点的连线当平动轴。
    注意必须真回放：位置伺服带载有约 10° 稳态误差，静态摆姿势的几何对不上。
    """
    from sim_env import SO101Sim

    traj = np.load(TRAJ).astype(float)
    env = SO101Sim()
    env.reset(q_deg=traj[0], cube_xyz=[CUBE_XY[0], CUBE_XY[1], CUBE_Z])
    m, d = env.model, env.data

    best = None
    for i in range(len(traj)):
        env.set_action_deg(traj[i])
        env.step()
        cf, cm = [], []
        for k in range(d.ncon):
            c = d.contact[k]
            n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or "world"
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or "world"
            pair = n1 + " " + n2
            # 注意用子串判断：body 名是 moving_jaw_so101_v1，元组精确匹配会永远为假
            if "cube" not in pair:
                continue
            if "gripper" in pair:
                cf.append(c.pos.copy())
            if "moving_jaw" in pair:
                cm.append(c.pos.copy())
        if cf and cm and env.cube_pos()[2] > 0.03:      # 已经夹离桌面
            best = (i, np.mean(cf, axis=0), np.mean(cm, axis=0),
                    d.xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                             "moving_jaw_so101_v1")].reshape(3, 3).copy())
    if best is None:
        raise SystemExit("整条回放里都没有出现『两爪同时夹住方块』的帧")

    frame, cf, cm, R = best
    n_world = cm - cf
    gap = float(np.linalg.norm(n_world))
    n_world = n_world / np.linalg.norm(n_world)
    return R.T @ n_world, n_world, gap, frame


def build_xml(axis_local):
    src = open(ROBOT, encoding="utf-8").read()
    ax = " ".join(f"{v:.6f}" for v in axis_local)

    joint_new = (f'<joint axis="{ax}" name="gripper" type="slide" '
                 f'range="0 {SLIDE_MAX:.4f}" class="sts3215"/>')
    pat_joint = re.compile(r'<joint axis="[^"]*" name="gripper" type="hinge"[^/]*/>')
    if not pat_joint.search(src):
        raise SystemExit("没找到 gripper 的 hinge 定义，XML 结构和预期不一致")
    out = pat_joint.sub(joint_new, src, count=1)

    pat_act = re.compile(r'<position class="sts3215" name="gripper" joint="gripper"[^/]*/>')
    act_new = (f'<position class="sts3215" name="gripper" joint="gripper" '
               f'forcerange="-3.35 3.35" ctrlrange="0 {SLIDE_MAX:.4f}"/>')
    if not pat_act.search(out):
        raise SystemExit("没找到 gripper 的 actuator 定义")
    out = pat_act.sub(act_new, out, count=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    axis_local, n_world, gap, hit = closing_axis_in_jaw()
    print(f"夹持帧 {hit}（两爪同时接触、方块已离桌）: 两爪接触间距 {gap*1000:.1f} mm")
    print(f"世界平动方向 {np.round(n_world, 3)}")
    print(f"moving_jaw 局部方向 {np.round(axis_local, 4)}  (模长 {np.linalg.norm(axis_local):.4f})")
    print(f"slide 范围 0 ~ {SLIDE_MAX*1000:.0f} mm（0 = 原来的合死位置）")
    if args.dry:
        return

    xml = build_xml(axis_local)
    dst_robot = os.path.join(HERE, "so101", "so101_slide.xml")
    with open(dst_robot, "w", encoding="utf-8") as f:
        f.write(xml)
    print(f"已写 {dst_robot}")

    for src, dst in ((SCENE_TASK, "scene_task_slide.xml"), (SCENE_SORT, "scene_sort_slide.xml")):
        s = open(src, encoding="utf-8").read()
        s2 = s.replace('file="so101_new_calib.xml"', 'file="so101_slide.xml"')
        if s2 == s:
            raise SystemExit(f"{src} 里没找到 include so101_new_calib.xml")
        with open(os.path.join(HERE, "so101", dst), "w", encoding="utf-8") as f:
            f.write(s2)
        print(f"已写 so101/{dst}")

    # 编译自检
    for name in ("scene_task_slide.xml", "scene_sort_slide.xml"):
        p = os.path.join(HERE, "so101", name)
        m = mujoco.MjModel.from_xml_path(p)
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
        print(f"  {name}: 编译通过 nq={m.nq} nu={m.nu}  "
              f"gripper 关节 type={m.jnt_type[jid]}({mujoco.mjtJoint(m.jnt_type[jid]).name}) "
              f"range={np.round(m.jnt_range[jid], 4)}")


if __name__ == "__main__":
    main()
