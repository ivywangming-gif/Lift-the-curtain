# SIM5090 V3：连续数据、M1 验证与采集接续

**后续状态：** 40/40 密度配置队列已于 2026-11-27 15:13 UTC 完成。当前最终样本、失败项、视频和预算见[40 项批次完成记录](NATURAL_DENSITY40_COMPLETION_2026-11-27_ZH.md)。下文保留 13:41 UTC 时的不可变 M1 训练与验证快照。

截至 **2026-11-27 13:41 UTC**，新密度物理批次完成 **34/40 项**，剩余 6 项仍由单 Kit 队列执行。该批已完成 **1,405,660 个主运行步 + 256,755 个左右候选验证步 = 1,662,415 个物理步**，候选验证已启动 62 次。当前正在运行帘后 8 cm 刚板、密度 1.1、seed21；这个测试配置尚未计入完成结果。

最新密度 cohort 已通过源哈希与物理门禁，包含 **21 条完整双手监督历史、13 个实际物理配置，P14/B7**。分组预先冻结，episode 数为 Train13、Validation2、Calibration4、Confirmation2；Test 尚无接纳 episode。UNKNOWN 继续排除。跨本批和先前自然动作批次累计 **27 条 / 19 个独立配置，P17/B10**；这是工程数据进度，不是 27 条新的盲测数据。

本批失败均保留并隔离，未改保护阈值或标签：一次右侧候选关节速度保护，一次基本布帘主运行左踝速度保护，6 cm 与 8 cm 隐藏墙重复的包络不确定保护各一次，2 cm 墙 seed22 左右后续动作均在同一包络保护停止。包络保护表示无法排除风险，不等于确认发生穿透，也不构成 BLOCKED 标签。其余配置继续运行。34 项已完成任务累计 8360 个资源采样，GPU 峰值 **5063 MiB**、RSS 峰值 **5599 MiB**、最低可用 RAM **30,527 MiB**，没有触发资源停止。

## Train-only M1 与结构对照

使用固定 cohort `553674f09274d520cc44301e5463c627e71f19684c8cb35ed8d84e4c8a2ec7ed` 的 **13 个 Train episode、8 个 Train 物理配置（P11/B2）**，完成共享双手及动作条件化 M1 和普通拼接 GRU 对照，各 5 个初始化、每次 80 epoch。训练只打开 Train 历史；没有载入其他 split 的 observation。CPU 单线程、峰值 RSS 约 2.1 GiB，未初始化 CUDA。20 个 checkpoint、预测与训练曲线哈希已在实时 checkpoint 中核验，模型独立重载和因果前缀一致性通过。

| 模型 | 参数量 | 五次末端 Train BCE 范围 |
|---|---:|---:|
| 共享双手、动作条件化 M1 | 38,353 | 0.000719–0.001541 |
| 普通拼接 GRU 结构对照 | 35,522 | 0.015541–0.019364 |

这只说明模型可以拟合当前训练记录；参数量不同，不能按 Train BCE 选方法，亦不等于泛化或风险校准。

## 两配置 Validation 推理

训练完成后，对当时已返回的两个预分配 Validation 配置进行一次只读 CPU 推理：左右边缘固定帘 P/P 与帘后 8 cm 刚板 B/B，共 2 条、2 个物理配置。五个 M1 初始化及五个拼接 GRU 初始化均在这两条记录上末端按**固定、未拟合的 0.5 描述参照**得到 2/2 整体标签正确。这个小样本不是性能保证，也没有拟合阈值。

关键的序贯证据相反：8 cm BLOCKED 样本在 **75% 合法历史**处，共享双手 M1 的五个通行分数为 **0.993–0.999**，拼接 GRU 为 **0.955–0.976**；到完整末端时分别变为 **0.0036–0.0081** 和 **0.035–0.061**。因此两类模型虽在完整末端区分这两个配置，却没有显示在该受阻条件下可安全提前停止。不得将其接入动作控制，也不能据此声称一个结构优于另一个。

推理完整保留四个因果前缀（25/50/75/100%）的原始 logits 和 sigmoid 分数，逐项验证 prefix-only 与完整序列对应位置输出的最大差异不超过 `1e-5`。未访问 Calibration、Test 或 Confirmation 历史，未拟合任何阈值。预测源文件： [validation_predictions.json](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/natural_learning/m1_density20_validation_v1/validation_predictions.json)，SHA256 `74e11670e42405337df6460f7f92bd6e90e448559dd5a38cbd6b68c37501f1c3`。

## 保持活动队列

40 项密度/物理变化队列仍有 6 项：8 cm 墙密度1.1的两个初始条件，以及 damping-high 两个密度下的重复。预分组中的 Test/Confirmation 保持独立；采集不会自动触发训练或阈值调优。没有根据这两个 Validation 配置更新模型、动作、标签或阈值。

[34 项实际结果、标签 cohort、训练与验证哈希快照](NATURAL_M1_VALIDATION_CONTINUATION_EVIDENCE_2026-11-27.json)、[全局 PROGRESS_CHECKPOINT](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/PROGRESS_CHECKPOINT.json)及[活动队列恢复状态](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_16_natural_density_increment/state.json)已更新。准确续跑命令仍为：

```bash
cd /home/ivy/curtein/round4070-g-5090
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/continue_sim5090_natural_density_v1.py
```

如进程仍活动，勿重复启动。M0/M2–M6、新历史消融、可靠序贯校准、左右真实不对称通行验证及导航闭环仍未完成；本次结果不选主方法或备选方法。
