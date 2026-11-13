# SIM5090 400 episode 机制审计与 56 场景视频报告

## 结论摘要

400 条真实 cohort episode 的 metadata 与 observations SHA 均校验通过；原始独立左右后续标签文件 SHA 匹配 400/400，标签重算与冻结 M0 保存决策逐项一致 1200/1200。cohort 标签为 PASSABLE=250、BLOCKED=150、UNKNOWN=0；episode ID 唯一，训练/验证/校准/测试分别 {'train': 115, 'validation': 62, 'calibration': 48, 'test': 175}，独立物理配置分别 {'train': 33, 'validation': 13, 'calibration': 10, 'test': 18}，配置交集为 0。
56 个候选场景中 18 个有有效 cohort episode，38 个没有；场景物理状态分布为 {'PHYSICS_STABLE_V1': 9, 'SINGLE_CONDITION_CHECKS_PASS': 22, 'MIXED_OR_FAILED': 22, 'NOT_RUN_OR_MISSING_REAL_MATERIAL_ASSET': 3}。这些数字不等同于 56 场景全部物理通过。当前产生 16 条有源状态快照的多视角诊断回放，三种视角和合成视频均另行解码验证。

## 1. 数据、泄漏与模型文件

训练 manifest SHA256=`a45d651236b591a9c4648dbbdd912c0a6f3315d291300a71acd9301d5fd58c53`，cohort SHA256=`3a5d0bdb1ba1e7f229966a905dae519bb05e8ddded7892169f3b1505d00a59c6`。合法特征 150 通道（body 76、left 37、right 37）；场景/标签/材料/solver/config/物理结果等禁用字段名为 `[]`。历史不超过 2 秒，STOP/retract 后观测不入模。训练配置隔离计数 `{'train': 33, 'validation': 13, 'calibration': 10, 'test': 18}`，所有 split 两两组交集为 0。
M1–M6 共 30 个模型 checkpoint，SHA 全部独立；预测文件 run ID 顺序已核对。M1/M3/M4 的 1200 个概率项全部不同，因此不是 checkpoint 或预测缓存复用；它们在 test 上阈值化后的 episode 决策恰好一致，表示本测试集的分类分区相同，不代表训练权重/概率相同。全 cohort 的离散决策仍有少量差异；详见 `MODEL_PREDICTION_DIFFERENCE_AUDIT.csv`。M4 的 pretraining cache reuse 是其方法定义内对同一 seed GRU encoder 的共享预训练，不是跨方法加载监督 checkpoint。

## 2. M0/E1 假放行根因

冻结 E1 全 cohort overall error 计数：`{'CORRECT': 250, 'FALSE_PASS': 150}`；BLOCKED 标签 150 条中原生 E1 决策为 `{'RESPONSIVE': 150}`。BLOCKED 的实际 FK 前向 progress 中位数 41.4 mm、progress ratio 中位数 0.946，远高于冻结 responsive 门限 7.68 mm / ratio 0.75，因此规则输出 RESPONSIVE；实际 test 的 E1 结果为 `{'CORRECT': 82, 'FALSE_PASS': 93}`。未改 threshold。
根因是两层叠加：冻结规则能检测 probe 手部是否响应/取得局部 FK 进展，但不能单凭局部响应证明全身后续可通行；离线工程 adapter 又把 `RESPONSIVE` 映射为 truth `PASSABLE`。双手融合是 OR（任一手 RESPONSIVE 即 overall RESPONSIVE），进一步倾向放行。当前冻结合同本来将 RESPONSIVE 定义为 CAUTIOUS_ADVANCE 动作语义，不是物理通行标签。故 false-pass=1.0 的数字真实反映该 operational mapping 的失败，不应靠阈值修改抹平，也不能误读为 E1 物理动作规则本身证明了穿透。逐条特征与 scene confusion 见 `M0_E1_ERROR_AUDIT.csv` 和 `M0_E1_CONFUSION_BY_SCENE.csv`。

## 3. 方法测试结果

测试集有 175 episode、18 个独立物理配置（82 P / 93 B）。下表先对冻结 primary view 每种方法的初始化结果取平均；它们不是新的独立 episode。

| Method | Seeds | False-pass | False-reject | Coverage | Coverage-aware BA | Mean config-bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---|
| M0 | 1 | 1.0000 | 0.0000 | 1.0000 | 0.5000 | [0.500, 0.500] |
| M1 | 5 | 0.0000 | 0.0146 | 0.9714 | 0.9622 | [0.873, 0.989] |
| M2 | 5 | 0.0000 | 0.0244 | 0.9737 | 0.9598 | [0.871, 0.987] |
| M3 | 5 | 0.0000 | 0.0146 | 0.9714 | 0.9622 | [0.873, 0.989] |
| M4 | 5 | 0.0000 | 0.0146 | 0.9714 | 0.9622 | [0.873, 0.989] |
| M5 | 5 | 0.0000 | 0.0098 | 0.9714 | 0.9646 | [0.883, 0.990] |
| M6 | 5 | 0.0000 | 0.0244 | 0.9771 | 0.9634 | [0.881, 0.989] |

测试集逐场景结果（M1–M6 为 5 初始化均值，M0 为唯一冻结规则）：

| Scene | Method | Episodes | Mean FP count | Mean FN count | Mean coverage | Seeds |
|---|---|---:|---:|---:|---:|---:|
| BI_A01_BASIC_CLOTH | M0 | 76.0 | 0.00 | 0.00 | 1.0000 | 1 |
| BI_A01_BASIC_CLOTH | M1 | 76.0 | 0.00 | 0.20 | 1.0000 | 5 |
| BI_A01_BASIC_CLOTH | M2 | 76.0 | 0.00 | 0.60 | 0.9974 | 5 |
| BI_A01_BASIC_CLOTH | M3 | 76.0 | 0.00 | 0.20 | 1.0000 | 5 |
| BI_A01_BASIC_CLOTH | M4 | 76.0 | 0.00 | 0.20 | 1.0000 | 5 |
| BI_A01_BASIC_CLOTH | M5 | 76.0 | 0.00 | 0.40 | 1.0000 | 5 |
| BI_A01_BASIC_CLOTH | M6 | 76.0 | 0.00 | 0.60 | 1.0000 | 5 |
| BI_A02_RIGID_BOARD | M0 | 6.0 | 0.00 | 0.00 | 1.0000 | 1 |
| BI_A02_RIGID_BOARD | M1 | 6.0 | 0.00 | 1.00 | 0.1667 | 5 |
| BI_A02_RIGID_BOARD | M2 | 6.0 | 0.00 | 1.40 | 0.2667 | 5 |
| BI_A02_RIGID_BOARD | M3 | 6.0 | 0.00 | 1.00 | 0.1667 | 5 |
| BI_A02_RIGID_BOARD | M4 | 6.0 | 0.00 | 1.00 | 0.1667 | 5 |
| BI_A02_RIGID_BOARD | M5 | 6.0 | 0.00 | 0.40 | 0.1667 | 5 |
| BI_A02_RIGID_BOARD | M6 | 6.0 | 0.00 | 1.40 | 0.3333 | 5 |
| BI_B_WALL_04CM | M0 | 93.0 | 93.00 | 0.00 | 1.0000 | 1 |
| BI_B_WALL_04CM | M1 | 93.0 | 0.00 | 0.00 | 1.0000 | 5 |
| BI_B_WALL_04CM | M2 | 93.0 | 0.00 | 0.00 | 1.0000 | 5 |
| BI_B_WALL_04CM | M3 | 93.0 | 0.00 | 0.00 | 1.0000 | 5 |
| BI_B_WALL_04CM | M4 | 93.0 | 0.00 | 0.00 | 1.0000 | 5 |
| BI_B_WALL_04CM | M5 | 93.0 | 0.00 | 0.00 | 1.0000 | 5 |
| BI_B_WALL_04CM | M6 | 93.0 | 0.00 | 0.00 | 1.0000 | 5 |

逐场景、逐 seed 的 FP/FN/coverage 和 error episodes 分别在 `METHOD_TEST_CONFUSION_BY_SCENE.csv` 与 `METHOD_ERROR_EPISODES.csv`；配置级 bootstrap CI 仍以完整物理配置为抽样单位，单类重抽样不作 BA。
M1/M3/M4 权重哈希独立、预测概率也不同，但 M1/M3 与 M3/M4 在 test 上分别有 0 条离散 episode 决策差异；这是相同决策分区，不是模型/缓存复用。M2 没有显示相对普通 GRU 的稳定优势；M5 在既有 test 汇总中略好，但测试已参与方法筛选，不能据此胜出。Matched SupCon 的独立收益未证实。当前只保留探索主候选 M1（最简且 validation 与 M3 并列）和备选 M3；不宣称时序/对比学习创新已成立。

## 4. GRU 输入与历史

五个初始化的 Left/Right/Left+Right/Body 视图、qdot/effort/tracking-error/hand/body 重训，以及新增的 9 通道 hand L-R FK/速度差分增广见 `FEATURE_GROUP_ABLATION.csv`。冻结 M1 对 q/q_cmd、qdot、effort、hand 和 body 的遮蔽结果见 `FEATURE_GROUP_SENSITIVITY.csv`；逐模型 test 错误见 `FEATURE_GROUP_ABLATION_ERROR_EPISODES.json`，10 个补充诊断 checkpoint 的哈希与配置见 `FEATURE_GROUP_ABLATION_ARTIFACT_AUDIT.csv`；数值、配置级区间和解释见 `GRU_FEATURE_IMPORTANCE.md`。qdot 遮蔽使用原阈值时 coverage/BA 上升，但同一条 FN 保留；这是分布外遮蔽改变 abstention 分界的敏感性，不是 qdot 的因果作用。移除 qdot 的重新训练与增加显式左右差分均未改变五种子 test 离散输出，且配置级区间重叠，因此没有显示稳定边际分类收益，也不能证明相应信息无物理作用。移除 body 未见稳定损失，hand FK/progress 遮蔽的区间与基线重叠。冻结模型没有原生 cross-hand difference channel，因此 F 组的直接冻结遮蔽不适用。

历史完整度及同步降采样以五个 M1/M2/M5 checkpoint 测试；time permutation 使用原注册结果。

| Model | Transform | Test BA | Seeds / configuration CI |
|---|---|---:|---|
| M1 | downsample_2 | 0.9622 | 5 seeds |
| M1 | downsample_4 | 0.9610 | 5 seeds |
| M1 | full | 0.9622 | 5 seeds |
| M1 | joint_time_order_permutation | 0.9659 | 5 seeds |
| M1 | last_timestep | 0.9939 | 5 seeds |
| M1 | prefix_25 | 0.5000 | 5 seeds |
| M1 | prefix_50 | 0.5000 | 5 seeds |
| M1 | prefix_75 | 0.6004 | 5 seeds |
| M2 | downsample_2 | 0.9610 | 5 seeds |
| M2 | downsample_4 | 0.9744 | 5 seeds |
| M2 | full | 0.9598 | 5 seeds |
| M2 | joint_time_order_permutation | 0.9610 | 5 seeds |
| M2 | last_timestep | 0.9829 | 5 seeds |
| M2 | prefix_25 | 0.4820 | 5 seeds |
| M2 | prefix_50 | 0.4849 | 5 seeds |
| M2 | prefix_75 | 0.4788 | 5 seeds |
| M5 | downsample_2 | 0.9646 | 5 seeds |
| M5 | downsample_4 | 0.9829 | 5 seeds |
| M5 | full | 0.9646 | 5 seeds |
| M5 | joint_time_order_permutation | 0.9634 | 5 seeds |
| M5 | last_timestep | 0.9817 | 5 seeds |
| M5 | prefix_25 | 0.4777 | 5 seeds |
| M5 | prefix_50 | 0.4884 | 5 seeds |
| M5 | prefix_75 | 0.4864 | 5 seeds |
| E1_fixed_features:LogisticRegression | calibration threshold | 0.9527 | [0.860, 0.987] |
| E1_fixed_features:GradientBoostingClassifier | calibration threshold | 0.9451 | [0.878, 0.974] |
| legal_history_mean_std_slope:LogisticRegression | calibration threshold | 0.9634 | [0.875, 0.989] |
| legal_history_mean_std_slope:GradientBoostingClassifier | calibration threshold | 0.9634 | [0.875, 0.989] |

末时刻的冻结 full-history checkpoint 在若干方法上与完整历史相当或更高；前 25%/50% 信号很弱。联合时间置乱将每个时刻的全部特征和 validity 一起置换，保留同一时刻 q/q_cmd 及左右通道配对，但破坏时间先后、采样先后对应动力学与接触持续时间。统计模型结果见 `TEMPORAL_VS_SUMMARY_FEATURE_RESULTS.csv`。因此完整有序历史带来额外预测信息的证据目前不足，时序必要性未证实。

## 5. 困难配对与双手互补

按预先固定的同 solver variant、相近 cutoff、同场景家族和 robust E1 特征距离规则得到 50 个 opposite-label pairs，其中 exact-distance=50；来源集中为 `{'BI_A02_RIGID_BOARD': 50}`。这证明低维 E1 进展/effort/stall 摘要可出现相同而后续标签相反的情况；不能说明高维时序模型一定学到可泛化机制。pair 表包含 M0-M6 决策、两侧物理 group hash 及 nuisance/geometry-material 匹配键；阶段曲线见 `MATCHED_PAIR_FIGURES/`。这些图是相对合法截止点的完整实际遥测曲线，未把特征相同误称为相同物理配置。模型和 E1 辅助摘要模型 test 结果都只作探索。
左右标签不对称共 58 条，split={'train': 11, 'validation': 21, 'test': 6, 'calibration': 20}；test 只有 6 条且 scene={'BI_A02_RIGID_BOARD': 6}。M0 registered choice: covered=6/6, correct=4; M1–M6 的 registered choice coverage 为 0。局部手部阻力/进展与全身明确后续分支标签不等价。不能从 6 条同刚板测试样本宣称双手融合有效。
逐条左右候选概率与决策见 `ASYMMETRIC_TRIAL_ANALYSIS.csv`；测试集完整错误见 `METHOD_ERROR_EPISODES.csv`。

## 6. 场景与视频边界

56 行逐场景数据、独立配置数、split 进入情况、物理状态及是否有本 cohort 视频见 `SCENE56_COVERAGE_AND_VIDEO_INDEX.csv`；MP4 查看 `VIDEO_INDEX.md` 或 `SCENE56_VIDEO_GALLERY.html`。本轮有 16 条 episode 回放，源/标注/合集与合集副本共 128 个视频文件均完成解码、帧数、黑帧和 SHA256 检查，见 `VIDEO_QA_16.csv`。视频采用已保存 G1 状态和对应 USD 场景；仅在该 episode 有布料节点快照时重放布料动态，缺失快照不重建。源 RGB 每视角 960x720、10 fps；合成 MP4 1920x1440、10 fps。没有插帧，物理步进调用为 0。标签/模型输出在 min(probe onset+5s, recorded STOP/retract) 前隐藏；cutoff 后才显示已保存分类和从左右概率计算的 argmax 选择。真实标签是事后显示。M1-M6 画面只叠加 seed 40700 的保存预测，不代表五种子集成或由这些方法分别控制出的动作。
视频只覆盖可用且有真实快照的代表 episode，不会为 triangle/four-corner、2 cm 隐藏墙或缺失真实材料资产场景合成假回放。56 场景矩阵未增删；现有 cohort 只覆盖其中 18 个。

## 7. 判断与下一步最小确认

1. E1 仍保留为唯一工程规则基线，但 RESPONSIVE 不应作 truth label。既有冻结数值结果保持原样，不能事后重映射后回称为同一结果。
2. 目前探索保留 M1 主候选、M3 备选；M2/M5/M6 不显示足够的机制优势。尚不能定论文主方法。
3. 先新增独立物理配置而不是重复当前测试：左右镜像条件要跨普通帘/隐藏墙/偏置固定三类；同一 probe feedback 相近但 followup 结果相反；2/4/6/8 cm 墙需补齐有效重复；heavy/mass 参数跨配置变化；三角/四角固定需真实构建并通过 physics gate。冻结方案后留新的配置级盲测集。
4. 当前已参与方法选择的 400 条、74 配置及 test 不作为最终确认集。三个缺少真实材料资产的场景保持未测状态；不得用代理冒充真实材料。

## 附件

`MODEL_CHECKPOINT_AUDIT.csv`、`MODEL_TRAINING_CONFIG_AUDIT.csv`、`MODEL_PREDICTION_DIFFERENCE_AUDIT.csv`、`MECHANISM_AUDIT_INPUT_INTEGRITY.json`、`MECHANISM_AUDIT_LABEL_PROVENANCE.json`、`M0_E1_RECOMPUTE_MATCH.json`、`M0_E1_CONFUSION_BY_SCENE.csv`、`METHOD_TEST_CONFUSION_BY_SCENE.csv`、`METHOD_ERROR_EPISODES.csv`、`FEATURE_GROUP_ABLATION.csv`、`FEATURE_GROUP_SENSITIVITY.csv`、`FEATURE_GROUP_ABLATION_ARTIFACT_AUDIT.csv`、`FEATURE_GROUP_ABLATION_ERROR_EPISODES.json`、`TEMPORAL_VS_SUMMARY_FEATURE_RESULTS.csv`、`MATCHED_OPPOSITE_LABEL_PAIRS.csv`、`ASYMMETRIC_TRIAL_ANALYSIS.csv`、`VIDEO_INDEX.md`、`VIDEO_QA_16.csv`、`MECHANISM_FINAL_ARTIFACT_QA.json`。
