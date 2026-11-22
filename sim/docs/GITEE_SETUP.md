# 推到 Gitee（三步）

账号已经确认可用：`wang_sen01`，SSH 密钥已注册（`ssh -T git@gitee.com` 返回
`Hi wang_sen(@wang_sen01)!`），提交作者也已经设成你的 Gitee 身份。

## 第 1 步：在 Gitee 建一个**空**仓库

浏览器打开 <https://gitee.com/projects/new>，按下表填：

| 项 | 填什么 |
|---|---|
| 仓库名称 | `so101-mujoco-sim`（想换别的名字也行，第 2 步要对应） |
| 是否开源 | **私有**（推荐；要给别人看不方便就再改公开） |
| 初始化仓库 | **全部不要勾**（不要 README / 不要 .gitignore / 不要开源许可证） |
| 语言 / 模板 | 都不选 |

> ⚠️ 一定要建**空仓库**。如果勾了 README，远端会先有一个提交，第一次 push 会被拒绝。

## 第 2 步：推送（二选一）

**A. 双击 `push.bat`**（默认仓库名 `so101-mujoco-sim`）
**B. 或者命令行**（仓库名不同就用第二个）：

```powershell
cd C:\Users\86188\WorkBuddy\2026-11-05-15-07-48\mujoco-sim
.\push.bat
```

```powershell
.\push.bat 你起的名
```

脚本做的事：删掉旧的 origin → 加 `git@gitee.com:wang_sen01/<名字>.git` → `git push -u origin master`。

## 第 3 步：把王凯师兄拉进来

Gitee 网页里：**仓库 → 管理 → 仓库成员管理 → 添加成员**，搜索师兄的 Gitee 用户名，权限给 **开发者（Developer）** 就够（能 clone、能提 PR；要让他直接推 master 就给「管理员」）。

这一步只有你能做——我这边没有你的网页会话，也没法替他接受邀请。

---

## 仓库里现在有什么

```
so101-mujoco-sim/
├── README.md             环境说明、怎么跑、两个坑
├── build_scene.py        生成 so101/scene_task.xml
├── sim_env.py            SO101Sim 环境封装（接口对齐真机）
├── replay_demo.py        回放真机轨迹验证场景
├── sweep_grasp.py        物理标定方块位置
├── view.py               交互窗口看机器人
├── push.bat              一键推送到 Gitee
├── docs/replay_sheet.png 回放关键帧（README 配图）
└── so101/                官方 MJCF + STL 资产（约 19MB）
```

`.gitignore` 已排除：`out/`（生成的视频/图/npy）、`__pycache__`、`so101/assets/*.part`（Onshape 半成品）。

## 以后更新

```powershell
cd C:\Users\86188\WorkBuddy\2026-11-05-15-07-48\mujoco-sim
git add -A
git commit -m "加了分类搬取场景"
git push
```

## 换电脑怎么跑起来

```powershell
git clone git@gitee.com:wang_sen01/so101-mujoco-sim.git
cd so101-mujoco-sim
python -m venv D:\mujoco-env
D:\mujoco-env\Scripts\python.exe -m pip install mujoco opencv-python-headless -i https://pypi.tuna.tsinghua.edu.cn/simple
D:\mujoco-env\Scripts\python.exe view.py
```
