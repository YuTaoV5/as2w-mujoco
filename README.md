# AS2W Sim2Real 动力学对照环境

在 Python 3.12 安装 requirements.txt 后运行 python dynamics.py 可重建 flat/benchmark.xml 并检查两种增益。独立使用可从 dynamics 导入 Dynamics，初始化后设置合法的关节姿态、根位姿并执行 mj_forward，再按 50 Hz 调用 advance(target)。位置目标单位 rad，轮速度 rad/s，顺序 FL FR RL RR 各 hip thigh calf，最后四轮。

源文件 flat/official.xml 与 official_mjlab.json 来自用户提供的 AnyMotion AS2W v0.1.0 归档 24dcb052bd795ff11d1f35c790b206d9aa2b4eb7e5120d25d2e63d91c1ca8053。地图、网格来自冻结 AS2W v449 L28 D6 r1，FSM 7b3481e。保留 Y23 地图和原始机器人作为对照。独立场景仅含一个官方机器人。地形 solref 统一为 0.02 1，保留分区摩擦，平地 1，官方机器人保留自碰撞和 armature。

B 使用腿 55/2、轮 1。C 使用官方增益。二者均用 implicitfast 和每子步 PMSM 包络。XML 单独加载只含静态执行器，动态裁剪依赖 dynamics.py。独立改变步长或增益用于消融。尚未用真机同步控制和反馈辨识，仿真专用。无硬件输出。
## AnyMotion 原生 MuJoCo 验证

[独立环境和复跑说明](native/README.md) · [P3 验证结果](native/p3.csv)

新增 Q2Q_jump 的 50 Hz 闭环 ONNX 回放，支持 12 组观测与执行延迟测试。使用独立的 Python 3.12 环境安装 native/requirements.txt，运行 python native/verify.py。原有 B/C 接口与根目录依赖保持不变。
