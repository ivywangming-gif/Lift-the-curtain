# SIM5090 V3：连续双手实验接续实证（2026-11-27）

后续实际采集、视频及五初始化 M1 结果见[最新接续记录](NATURAL_DATA_VIDEO_AND_M1_PROGRESS_2026-11-27_ZH.md)。以下保留香港时间 13:50 的历史快照。

研究继续进行，未完成。以下为香港时间 13:50 的已完成证据和真实执行状态；未运行任务不计完成。原始 56 场景、FALCON/ONNX、冻结 E1、旧 V2/V3 数据及 V5/V6 证据不改写，不 push。

原 42 场景接续已全部返回，累计 **1,593,334 个主物理步**：33 项完成动作诊断，5 项保护停止，4 项启动技术失败；32 项三视角视频通过。动作诊断通过不等于场景可通行或正式监督有效。

| 场景家族 | 已执行主运行 | 动作诊断通过 | 保护停止 | 技术失败 | 视频通过 |
|---|---:|---:|---:|---:|---:|
| 隐藏墙/无墙 B | 3 | 2 | 1 | 0 | 3 |
| 固定拓扑 C | 11 | 8 | 3 | 0 | 11 |
| 重量/材料参数 D | 12 | 11 | 1 | 0 | 11 |
| PVC/mesh/开口代理 E | 11 | 7 | 0 | 4 | 7 |
| 移动支撑 F | 5 | 5 | 0 | 0 | 0 |

五种移动支撑的主运动已完成，但旧记录缺少动态支撑状态，因此旧视频明确失败、独立复原未执行。三个真实材料缺失条件仍缺失；四种门尚缺当前自然动作下的保护/复原集成，不能将旧 Builder 运行算作当前自然动作有效覆盖。

后续已执行 **54 次左右候选验证，274,245 个已报告受控步**。其中 52 次存在完整独立审计输入，逐项原始源 SHA256 全部相符；另两次 hem-mass 在开始受控动作前因移动支撑复原缺失失败。原审核侧标签为 P8/B2/U44；其两侧分支及额外墙证书按源 run 合并后，本批新增完整监督候选为 3 条：6 cm 墙 B/B、开放 mesh P/P、PVC 宽度变体 P/P。39 次 ADVANCE_NOT_CERTIFIED、4 次 ALIGNMENT_NOT_CERTIFIED 都不自动标成 BLOCKED。见[逐分支真实结果](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/completed42_and_supervision_20261127/actual_candidate_results.csv)。

原批次自然动作完整监督候选为 **6 条 / 6 个物理配置，P3/B3**：空场、刚板、6/8 cm 墙、开放 mesh、PVC 宽度变体。空场属于控制；旧六配置都已参与工程诊断，不能再作为新盲测确认集。左右固定的已知 P/U 及开口帘的 U/P 单列，不能把未知侧补成阻挡。正式新 M0–M6 训练仍为 0，当前不足以选择主方法和备选方法。

动态记录修复已取得实际回归：hem-mass 新运行 **45,557 步**，三个真实运动重物 actor 与机器人/布料同刻记录、严格按原 tick 回放；三视角各 **2278 帧、10 Hz**，均通过完整解码。该结果证明记录修复，不证明可通行。独立 PVC 显式零初始节点速度前为 6.4215 m/s、后为 0，位置未变，没有运行中钳制；已真实完成 **37,445 步**并有 1873 帧/视角，但最终因 **V4_WITHDRAWAL_TIMEOUT** 停止，不作为有效监督 episode。原故障与旧视频未覆盖。

- [带动态重物的实际侧面视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_D_HEM_MASS_s0002_naturalv4_d500_h1050_e030_a120_p120_src8c392971_execefe35701_render44b893e0/side.mp4)
- [真实重物/布料记录截帧](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/completed42_and_supervision_20261127/actual_hem_mass_recording_frames.jpg)
- [12 场景 1080p 三视角合集](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/natural_scene_contact_compilation_v1/actual_12scene_contact_multiview_1080p.mp4)：180 秒、1800 帧、原始 10 Hz，无插帧或虚构模型输出。

已在既有 10 个场景启动追加物理参数采集：每场景密度 0.9 / 1.1 两个配置，各两个初始条件重复（21/22），共 **20 个待验证配置、最多 40 次主运行及 80 次候选验证**。新增上限共 **120 次启动 / 3,808,000 受控步**，旧预算余额和启动记录原样保留，不静默重置。此处 20 是生成配置数，不是物理有效配置数。

只改变密度一个真实物理字段，其他材料、几何、拓扑及动作参数逐字比对不变。第一条新开放 mesh 已完成 **52,063 个主物理步**，Native USD 重开及 PhysX 密度 **112.5 kg/m³**（原值 125）回读通过。左右局部交互邻域候选 12,112 / 12,179 个时刻，最大倾角 0.0813 rad，实际回撤 139.2 / 134.8 mm；这些不是测力或通行标签。三视角各 **2604 帧**、零黑帧、完整解码通过。随后左右独立动作分别完成 **3705 / 2874 步**并通过全部原物理审计，得到 **P/P**，已接纳为新配置的 **1 条 Train episode**。因此全局完整自然动作候选增至 **7 条 / 7 个配置，P4/B3**；新批次真实已完成物理步合计 **58,642**，不含正在执行的第二个重复。新配置第二个 seed=22 已实际开始。每次健康、真实交互源后立即执行现有独立左右后续动作。失败场景保留原始证据，其他配置继续；全局资源事件停止整批。物理上限仍为原关节/负载/稳定性/5 mm 几何/布料保护，单 Kit 串行。

20 个物理组在新结果产生前预分为 Train10 / Validation3 / Calibration3 / Test2 / Confirmation2；同组重复不跨 split。测试和确认不参与阈值选择。Confirmation 包含此前未执行的新物理配置，不使用旧六配置冒充。位置估计误差扰动尚未验证，此批保持 0，不宣称已覆盖真实视觉误差或完成 Domain Randomization 范围。最终标签必须来自同一合法前缀对应的实际左右验证，不由密度、锚点名或探测深度赋值。

[首条新密度配置实际侧面视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_E_OPEN_MESH_PROXY_s0021_cfg452c958a_naturalv4_d500_h1050_e030_a120_p120_src8c392971_exec07e8d94f_render44b893e0/side.mp4)和[严格核验后的新监督数据 checkpoint](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/natural_density_dataset_v1/state.json)已保存。新数据目前仅一个正例配置，缺少训练负例和配置级独立验证支持，暂不训练或报告 M0–M6 排名。

[预算和固定源码](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_16_natural_density_increment/budget_registration_v1.json)、[实时可恢复状态](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_16_natural_density_increment/state.json)、[证据哈希](NATURAL_CONTINUATION_EVIDENCE_2026-11-27.json)、[56 场景视频 gallery](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/SCENE56_VIDEO_GALLERY.html)均已保存。满足有效样本及独立分组条件后才能报告 M0–M6 的新比较；没有训练结果或风险校准结论时不补造指标。

已有活动执行进程时不要重复启动。进程退出后的精确恢复命令为：

```bash
cd /home/ivy/curtein/round4070-g-5090
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/continue_sim5090_natural_density_v1.py
```

恢复沿用每个主队列及左右分支的完成记录，跳过完成 run，不伪造 PhysX 内部快照；初始条件重复不宣称独立的内部 RNG seed。
