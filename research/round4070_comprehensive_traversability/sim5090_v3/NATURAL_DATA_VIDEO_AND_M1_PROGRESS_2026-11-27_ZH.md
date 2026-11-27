# SIM5090 V3：实际采集、视频与首批 M1 训练结果

较新的队列与独立 Validation 推理见[13:41 UTC 接续记录](NATURAL_M1_VALIDATION_AND_CONTINUATION_2026-11-27_ZH.md)。本文件保留此前 9/40 项的状态快照。

截至 2026-11-27 07:54 UTC，研究仍在执行。此处只计自然双手前伸及连续探索；旧 V2 的 400 条和旧固定站位 V3 导出均未混入。56 场景、冻结 E1、FALCON/ONNX、原始 trial 保持不变，不 push。

本批已完成 **9/40 项主运行及对应候选流程**，其中 8 项主动作诊断通过、1 项保护停止；真实完成 **415,476 个主物理步 + 56,066 个左右候选步 = 471,542 步**，对应 9 次主启动、16 次候选启动。当前正在运行 PVC 宽度变体的第二个初始条件重复，未计完成。

| 数据范围 | 完整监督候选 | 独立物理配置 | 整体 P/B | 划分状态 |
|---|---:|---:|---:|---|
| 本次新增密度配置批次 | 7 | 5 | 4/3 | Train 5、Calibration 2；物理组在执行前已分配 |
| 累计自然连续动作 | 13/2120 | 11 | 7/6 | 含此前 6 条工程候选；不可一并冒充新盲测集 |
| 本次实际训练快照 | 4 条 Train | 3 个 Train 组 | 3/1 | 固定使用较早的 5 条 cohort，其中 Calibration 未加载 |

新接纳样本来自 mesh 的两个密度组、6 cm 隐藏墙的两个密度组及 PVC 宽度变体的一个密度组。每条都要求同一合法前缀对应的实际左右后续动作、独立物理审计、源 SHA256、Native 参数回读及合法观察导出通过。重复 seed 不计为新物理配置，也不宣称控制了 PhysX 内部 RNG。UNKNOWN 未转成 BLOCKED。

最新 PVC 主运行完成 **51,209 步**；实际左右后续动作分别 **3669 / 2937 步**，得到 **P/P**，已通过严格数据接纳。当前可恢复状态及逐项源哈希见 [本次证据快照](NATURAL_DATA_VIDEO_M1_EVIDENCE_2026-11-27.json)、[实时数据 checkpoint](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/natural_density_dataset_v1/state.json)及[执行状态](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_16_natural_density_increment/state.json)。

新增物理预算仍为独立登记的最多 **120 次启动、3,808,000 步**，未重置旧账本。19 个固定执行源哈希全部相符。上述已完成运行/候选的 2370 个资源采样中，GPU 峰值 **5063 MiB**、进程 RSS 峰值 **5599 MiB**、最低可用 RAM **31,342 MiB**；未触发全局资源停止。

两个未接纳结果保留原始证据，并未阻塞其他配置：mesh 高密度组 seed22 的右侧后续动作在停稳阶段触发**左踝 roll 37.1051 rad/s > 冻结 37 rad/s 上限及 0.01 比较余量**，不是上肢 IK 速度超限；6 cm 墙低密度组 seed22 在 left_rubber_hand 触发 `OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN`，这是包络无法排除风险，不能写成已证明穿透或 BLOCKED。关节及几何保护标准未放宽。

已生成并完整解码核验[四配置真实三视角对照 MP4](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/natural_density_outcomes_video_v2/actual_density_mesh_vs_wall_1080p.mp4)：**1920×1080、205.1 秒、2051 帧、原始 10 Hz、零黑帧**。明确标出剪辑和原始物理时刻；机器人与布料来自同刻记录，不推进新物理、不插帧。P/P、B/B 来自独立后续动作，只在主运行终止后的评价画面显示；未叠加不存在的模型比较。其 SHA256 为 `33afa527825f9829fc30db0fc3cdfd69675a2352528cd6c70a8891a24cab8470`。

新 PVC 的[完整正面](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_E_PVC_WIDTH_VARIANT_s0021_cfg6c102777_naturalv4_d500_h1050_e030_a120_p120_src8c392971_exec26f0bc16_render44b893e0/front.mp4)、[完整侧面](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_E_PVC_WIDTH_VARIANT_s0021_cfg6c102777_naturalv4_d500_h1050_e030_a120_p120_src8c392971_exec26f0bc16_render44b893e0/side.mp4)、[手部近景](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_E_PVC_WIDTH_VARIANT_s0021_cfg6c102777_naturalv4_d500_h1050_e030_a120_p120_src8c392971_exec26f0bc16_render44b893e0/hand_closeup.mp4)各 **2561 帧**，全部解码通过、零黑帧。主动作仍使用统一保守探索及绕行策略，不能把绕行到达目标当成已学习到穿过障碍。

[真实合法历史曲线](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/natural_density_actual_progress_20261127/actual_legal_continuous_histories_four_groups.png)显示：两个 mesh 配置的身体前进约 456–457 mm，手部世界系总前进约 594–599 mm；墙配置分别约 257–267 mm 和 390–412 mm。总行程包含自由空间前伸及身体运动，**不是超过 100 mm 的近场探索深度**。原始训练历史保留 200 Hz 全部合法样本，图像显示抽样不修改数据。

56 场景索引仍是 56 个唯一 Scene ID，已有可靠三视角视频覆盖 **41 个场景**。三个真实材料缺失条件保持缺失；移动支撑的完整状态复原、门的自然动作集成及若干不稳定代理尚未完成。见 [VIDEO_INDEX](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/VIDEO_INDEX.md)与[本机视频 gallery](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/SCENE56_VIDEO_GALLERY.html)。有视频、主动作通过和完整监督有效是不同状态。

已真正训练现有共享双手、身体及动作历史 M1，以及普通拼接 GRU 结构对照，各 **5 个初始化 40700–40704、80 epoch**。全部使用同一冻结 Train 历史、Train-only 标准化、固定末端损失，没有加载 Validation/Calibration/Test/Confirmation 观察文件，没有调阈值。CPU 单线程训练完成，峰值 RSS **1571 MiB**，最低可用 RAM **29,657 MiB**，800 个训练资源记录均未初始化 CUDA，GPU 持续供 Isaac 使用。

| 实际拟合 | 参数量 | 5 初始化末端 Train BCE 范围 | 能支持的结论 |
|---|---:|---:|---|
| M1 共享双手及动作条件化 | 38,353 | 0.000748–0.001092 | 能拟合这 4 条 Train 记录 |
| M1 普通拼接结构对照 | 35,522 | 0.016975–0.021146 | 同输入对照已实际完成 |

以上**不是泛化结果或方法排名**，两结构参数量也不同。10 个 checkpoint 全部独立重载核验，20 个同结构初始化配对的实际浮点权重均不同；保存的预测、模型、曲线哈希全部通过。因果前缀核验的最大差异小于 `1e-5`。见[完整拟合审计](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/natural_learning/m1_train_only_density_first5_v1/completed10_actual_fit_audit_v1.json)。

已经得到一个明确限制：[五初始化真实前缀概率图](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/natural_learning/m1_train_only_density_first5_v1/actual_five_seed_train_prefix_scores.png)存在明显振荡。固定检查同一 BLOCKED Train episode 的 25%/50%/75%/100% 历史，五个 M1 在 **75% 处仍给出 0.991–0.997 的整体通行分数，末端才降至约 0.0014–0.0018**。这不是线上控制结果，而是保存 checkpoint 的真实离线输出；没有伪造未来信息或复用同一权重。末端监督拟合成功及网络因果性，均不足以证明序贯提前判断可靠。未做输入消融，不能据图断言振荡的物理因果来源。

因此这些探索性模型**不接管采集控制**。风险校准、M0 与 M2–M6 在新连续历史上的完整比较、时间及双手消融、左右选择和学习闭环导航仍未完成；当前新 cohort 的已知两侧结果均对称，也不能声称已证实双手互补价值。没有证据选择一个主方法及一个备选。旧冻结模型及旧 400 条测试集未修改，未冒充新确认数据。

代码已保存本地 scoped commit `9e64255`；本报告和最新证据另作本地记录，不 push。活动采集进程仍在运行，**不要重复启动**。进程退出后恢复原队列的命令是：

```bash
cd /home/ivy/curtein/round4070-g-5090
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/continue_sim5090_natural_density_v1.py
```

CPU 探索性训练现已完成，无需重跑；若需要核验或恢复同一快照，精确入口为：

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/train_sim5090_natural_m1_exploratory.py \
  --cohort outputs/round4070_comprehensive_traversability/sim5090_v3/natural_density_dataset_v1/cohorts/52c93aa28aa2d299d2121eca4839755104242dfb6a9c9102db04a0b470c4cdd6.json \
  --run outputs/round4070_comprehensive_traversability/sim5090_v3/natural_learning/m1_train_only_density_first5_v1
```

恢复核验已完成 artifact 后跳过；中断模型从已保存的 epoch、优化器和随机状态继续，不把未运行任务计完成。上述完成后恢复入口已经实际调用，10 个模型全部跳过，40 个结果文件的哈希和修改时间均未变化，见[恢复核验记录](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/natural_learning/m1_train_only_density_first5_v1/completed_resume_verification_v1.json)。
