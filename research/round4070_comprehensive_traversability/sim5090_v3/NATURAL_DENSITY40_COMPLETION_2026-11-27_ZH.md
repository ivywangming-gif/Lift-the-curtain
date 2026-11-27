# SIM5090 V3：自然双手密度队列完成记录

截至 **2026-11-27 15:13 UTC**，既有 `v4_16_natural_density_increment` 队列已完成 **40/40** 个主运行与所有可执行的左右候选后续审计。队列终态是 `DENSITY_INCREMENT_RETURNED_RESEARCH_NOT_COMPLETE`：本批返回不代表 V3 研究完成。

40 个主启动覆盖 **10 个既有场景 ID、20 个真实物理配置、每配置两个初始条件 seed（21/22）**。seed 仅表示初始条件差异，不宣称控制了 PhysX 内部 RNG。主运行中 37 项达到 `V4_MOTION_DIAGNOSTIC_PASS`，3 项由原有保护中止；37 项各执行左右候选后续动作，共 74 次候选启动。合计 **114/120 次预算启动**、**1,688,933 主物理步 + 324,860 候选物理步 = 2,013,793 步**，低于本增量登记的 3,808,000 步上限。原 V5/V6 账本未重置。

| 检查项 | 实际结果 |
|---|---:|
| 主运行启动 | 40 |
| 主运行诊断通过 / 保护中止 | 37 / 3 |
| 左右候选启动 | 74 |
| 本增量物理配置 / 基础场景 | 20 / 10 |
| 主运行资源遥测样本 | 8,464 |
| GPU 峰值 | 5,063 MiB |
| RSS 峰值 | 5,598.6 MiB |
| 最低可用 RAM | 30,526.7 MiB |

没有触发本增量的 GPU、RSS 或可用 RAM 全局停止条件。三个主运行保护中止分别是：`BI_B_WALL_06CM` 密度 0.9 seed22 的 `NATIVE_CLOTH_ENVELOPE_UNVERIFIED`；`BI_A01_BASIC_CLOTH` 密度 1.1 seed21 的 `JOINT_VELOCITY_LIMIT`；`BI_B_WALL_08CM` 密度 0.9 seed22 的 `NATIVE_CLOTH_ENVELOPE_UNVERIFIED`。它们保留为技术失败，不生成通行标签。候选后续另有 1 次冻结关节速度保护和 2 次包络不确定保护；阈值未放宽。

本批最后四项是高阻尼布帘：密度 0.9 和 1.1，各 seed21/22。四个主动作都完成诊断步进，但各自左右候选推进均未获认证，最终保留 `LABEL_UNKNOWN`；四条都没有进入监督数据。整个 37 行候选对中有 **12 行 UNKNOWN**；另有两个只有单侧 PASSABLE、另一侧 UNKNOWN 的不完整结果，不能作为完整双手监督。最终 cohort 的完整有效样本数仍为 **23 条、14 个物理配置，P14/B9**，划分为 Train13、Calibration4、Validation2、Confirmation2、Test2。UNKNOWN 没有被改成 BLOCKED，未打开 Test 预测或用于调阈值。

本批新进入完整 cohort 的是 `BI_B_WALL_08CM`、密度 1.1、seed21/22 两条 `BLOCKED` 结果。两条有各自独立左右候选运行及物理审计，属于同一冻结 Test 物理配置组；模型端没有读取该组预测。本批没有给 M1 增加新的有效 Validation episode。

## 视频核验

高阻尼密度 0.9 seed21 的正面、侧面和手部近景均来自该次已保存的真实物理状态回放。每个视角为 1280×720、10 fps、2442 帧，全部解码通过，黑帧为 0；视频重放不推进物理步。文件位于：

- [正面 MP4](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_D_DAMPING_HIGH_s0021_cfgc878b9e7_naturalv4_d500_h1050_e030_a120_p120_src8c392971_exec8a504782_render44b893e0/front.mp4)
- [侧面 MP4](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_D_DAMPING_HIGH_s0021_cfgc878b9e7_naturalv4_d500_h1050_e030_a120_p120_src8c392971_exec8a504782_render44b893e0/side.mp4)
- [手部近景 MP4](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_D_DAMPING_HIGH_s0021_cfgc878b9e7_naturalv4_d500_h1050_e030_a120_p120_src8c392971_exec8a504782_render44b893e0/hand_closeup.mp4)

密度 1.1 seed21 代表回放同样通过：每视角 1280×720、10 fps、2405 帧、零黑帧，见[视频目录](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_D_DAMPING_HIGH_s0021_cfg928683b6_naturalv4_d500_h1050_e030_a120_p120_src8c392971_execf8fcd1a5_render44b893e0)。

## 学习状态

既有 CPU-only Train 队列仍是 13 个 Train episode、8 个物理配置上的 M1 共享双手动作 GRU 与普通拼接 GRU 对照，各五个初始化。已有两条 Validation 记录的因果前缀推理保留在[验证报告](NATURAL_M1_VALIDATION_AND_CONTINUATION_2026-11-27_ZH.md)及其预测文件中；没有用新增 Test 数据做预测，也没有拟合校准阈值。8 cm BLOCKED Validation 样本在 75% 合法历史时五个 M1 初始化仍给出 0.993–0.999 的通行分数，完整历史才降至 0.0036–0.0081。因此该 M1 仍不接管采集控制，且不能据两条 Validation 样本选出优胜方法。

本轮没有重训，也没有完成 M0/M2–M6、公平方法比较、身体/双手/顺序消融或风险校准。当前仍无经证据支持的主候选或备选模型。续跑入口保留为：

```bash
cd /home/ivy/curtein/round4070-g-5090
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/continue_sim5090_natural_density_v1.py
```

该入口当前会识别已完成队列；不要重复启动旧 40 项队列，也不要将收尾状态宣称为研究完成。新的物理配置和预算需要使用新的追加登记。

完整可恢复状态见[队列 JSON](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_16_natural_density_increment/state.json)、[数据 cohort](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/natural_density_dataset_v1/cohorts/a73edd376cfcd907c841f79fd1a401005364b959b63843af88c5619bdaa8f305.json)与[全局进度 checkpoint](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/PROGRESS_CHECKPOINT.json)。关键 SHA256、预算及终态摘要记录在[NATURAL_DENSITY40_COMPLETION_EVIDENCE_2026-11-27.json](NATURAL_DENSITY40_COMPLETION_EVIDENCE_2026-11-27.json)。
