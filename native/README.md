# AS2-W 原生 MuJoCo 验证

在独立的 Python 3.12 环境运行。以下命令从仓库根目录执行，Linux 用 source .venv-native/bin/activate，Windows PowerShell 用 .\.venv-native\Scripts\Activate.ps1 激活环境。

~~~sh
python -m venv .venv-native
# 激活后
python -m pip install -r native/requirements.txt
python native/verify.py
python native/verify.py --matrix --output trials.json
~~~

默认只跑一次标称回放，检查高度、水平参考误差、末端姿态和关节误差与 cpu_eval.json 的差值。完整模式额外检查 12 组汇总与 p3.csv 的一致性，差异将导致非零退出。输出文件必须是新文件。运行时不联网，临时目录需要约 110 MiB。P3 基线为 Linux x86_64，其他平台浮点差异可能使复现检查失败。

## 场景与控制

- 使用 AnyMotion v0.1.0 的 AS2-W 原生 MJB，MuJoCo 3.11.0，ONNX Runtime 1.23.2 CPU。加载前检查 hashes.json，解压后再检查 MJB。根目录的 B/C 对照实验使用独立的 XML 与依赖。
- 步长 5 ms，每四步执行一次策略。输入为 10×60 历史与 470 维参考。动作按 FL、FR、RL、RR 各 hip、thigh、calf、foot 排列，前三个为位置，轮为速度。每子步根据电机转速调整力矩包络。模型帧全 +1，不接 DDS。
- 使用原始 Q2Q_jump 的 130 帧参考，闭环推进 129 个控制周期。起点是约 0.3495 m 的参考蹲姿。没有加入站立接管或退出回站。无硬件输出，验证结果不授权真机部署。

## 结果如何解读

每组含一次无噪声和 12 个配对噪声种子。obs_ms 延迟关节和机体状态，参考相位保持当前时刻。cmd_ms 延迟策略动作，初始命令缓冲区用零动作填充。每个噪声试次含腿零偏和观测噪声，均匀分布半宽为腿角 0.01 rad、关节速度 0.5 rad/s、机体角速度 0.2 rad/s、重力及参考方向分量 0.05。全部为固定延迟假设。

p3.csv 中 nominal 是无噪声试次通过标记，noise_pass_12 为其余 12 次通过数，min_steps 为最短运行周期数。最后五列分别为组内最坏高度参考误差、末端水平参考误差、最大方向误差、力矩限值占用和 PMSM 包络占用。通过要求无提前终止、累计转角误差与末端姿态误差均小于 30°、最大高度误差小于 0.087375 m、末端水平误差小于 0.35 m。跟踪判据未覆盖冲击、真实时序或落地滑移验收。

## 来源

[上游 AnyMotion v0.1.0](https://github.com/fan-ziqi/anymotion/releases/tag/v0.1.0) 的 AS2-W 发布策略与参考。MJB 和参考二进制来自 P3 上相同版本的导出。策略 SHA-256 为 6dd593acf9028d9e390d266f5d801d7cc5ccddc3a5dd65d886efa930fe4390a5。policy_spec.json 和 cpu_eval.json 只保留该动作使用的字段。core.py 从项目 FSM 的 anymotion_core.py 提取回放计算部分，原文件 SHA-256 为 bfa01bacb8a0cc0c3ce026a59e0c50124121b31834603f15edf022ccf30ac3a7。上游代码许可与第三方声明见本目录 ANYMOTION-LICENSE、MIMIC-LICENSE 和 MIMIC-NOTICES.md。AS2-W 模型资产来源为 Unitree，沿用上游资产条款。

场景和策略以 4 MiB 分片存放，verify.py 自动在内存拼接并校验完整文件的 SHA-256。请保留全部 .part 文件。

逐次基线见 [p3_trials.json](p3_trials.json)。可按 obs_ms、cmd_ms 和 seed 与本地输出配对。seed 0 为无噪声回放，1 至 12 为带噪声回放。
