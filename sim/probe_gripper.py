"""按 mesh 名字精确取出两个爪，量爪尖与捏合点。"""
import numpy as np
import mujoco

SCENE = "so101/scene_sort.xml"
FIXED_MESH = "wrist_roll_follower_so101_v1"
MOVING_MESH = "moving_jaw_so101_v1"


def geom_of_mesh(model, mesh_name):
    """返回使用指定 mesh 的所有 geom id。"""
    mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
    return [g for g in range(model.ngeom) if model.geom_dataid[g] == mid]


def verts(model, data, mesh_name, visual_only=False):
    vs = []
    for g in geom_of_mesh(model, mesh_name):
        mid = model.geom_dataid[g]
        adr, num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        v = model.mesh_vert[adr:adr + num].copy()
        R = data.geom_xmat[g].reshape(3, 3)
        vs.append(v @ R.T + data.geom_xpos[g])
    # 视觉/碰撞是同一份网格的两份拷贝，去重后取一份
    return vs[0] if vs else np.zeros((0, 3))


def main():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    qadr = {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in ("shoulder_pan", "shoulder_lift", "elbow_flex",
                      "wrist_flex", "wrist_roll", "gripper")}
    q = dict(shoulder_pan=0.0, shoulder_lift=-60.0, elbow_flex=60.0,
             wrist_flex=60.0, wrist_roll=0.0, gripper=60.0)
    for k, v in q.items():
        d.qpos[qadr[k]] = np.deg2rad(v)
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = m.jnt_qposadr[j]
            d.qpos[a:a + 3] = [0.30, -0.25, 0.02]
            d.qpos[a + 3:a + 7] = [1, 0, 0, 0]

    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

    print(f"{'角度':>6}  {'站点点':>28}  {'固定爪质心':>26}  {'活动爪质心':>26}  {'爪尖间距':>9}")
    for ang in (0.0, 13.0, 30.0, 60.0, 90.0, 100.0):
        d.qpos[qadr["gripper"]] = np.deg2rad(ang)
        mujoco.mj_forward(m, d)
        site = d.site_xpos[sid].copy()
        sR = d.site_xmat[sid].reshape(3, 3)
        F = verts(m, d, FIXED_MESH)
        M = verts(m, d, MOVING_MESH)

        # 工具轴：取 site 的 z 轴
        ax = sR[:, 2]
        # 爪尖 = 沿 -工具轴方向最远的点（爪是朝手腕方向长出来的？）两个方向都试
        def tip(V, sign):
            t = (V - site) @ ax * sign
            return V[np.argmax(t)]
        print(f"{ang:6.1f}  {np.round(site,3)}  {np.round(F.mean(0),3)}  "
              f"{np.round(M.mean(0),3)}  ")
        if ang in (0.0, 13.0):
            print(f"        固定爪沿+轴最远 {np.round(tip(F,1),4)}  沿-轴最远 {np.round(tip(F,-1),4)}")
            print(f"        活动爪沿+轴最远 {np.round(tip(M,1),4)}  沿-轴最远 {np.round(tip(M,-1),4)}")
            # 爪尖间距：各取"沿 -ax 最远"的点
            pf, pm = tip(F, -1), tip(M, -1)
            print(f"        两点间距 {np.linalg.norm(pf-pm)*1000:.1f}mm  中点 {np.round((pf+pm)/2,4)}")


if __name__ == "__main__":
    main()
