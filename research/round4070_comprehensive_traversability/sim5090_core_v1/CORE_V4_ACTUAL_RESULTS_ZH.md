Core V4 实际结果（UTC 2026-12-03T03:47:38.769342+00:00）

本轮继承 ce41405。原56场景、旧左右标签、冻结FALCON和旧模型均保留；暂停复杂固定拓扑新增采集。此报告不把排队、生成脚本或训练拟合视为已经证明的通行能力。

已结束的真实Native调用：26；累计物理步：296809。当前Native任务：`ordinary_core_v4_draw006_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7412`，子队列状态：`RUNNING`；滚动执行阶段：`RUNNING_NEW_PHYSICAL_DRAW`。Native子队列结束不表示滚动研究或训练已经结束。

| 实际episode | 版本 | 左/右最大深度cm | 完整回位 | 新版标签 | 失败/状态 |
|---|---|---:|---|---|---|
| range_BI_B_WALL_NOWALL_d020_probe_s7364 | CORE_V4_DOCK_20 | 11.90/6.96 | True | 其他协议/待收录 | complete |
| range_BI_B_WALL_NOWALL_d040_probe_s7364 | CORE_V4_DOCK_40 | 未进入前伸/待审计 | False | 其他协议/待收录 | CORE_PRECONTACT_ALIGNMENT_TASK_TIMEOUT |
| range_q06_BI_B_WALL_NOWALL_d040_probe_s7364 | CORE_V4_DOCK_40_Q06 | 12.72/8.41 | True | 其他协议/待收录 | complete |
| matched_q06_BI_B_WALL_06CM_d040_probe_s7364 | CORE_V4_DOCK_40_Q06 | 5.89/1.93 | False | 其他协议/待收录 | OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN |
| matched_q06_BI_B_WALL_02CM_d040_probe_s7364 | CORE_V4_DOCK_40_Q06 | 1.74/-1.70 | False | 其他协议/待收录 | OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN |
| matched_q06_BI_B_WALL_04CM_d040_probe_s7364 | CORE_V4_DOCK_40_Q06 | 3.53/-0.03 | False | 其他协议/待收录 | OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN |
| heavy_q06_BI_D_DENSITY_HIGH_d040_probe_s7364 | CORE_V4_DOCK_40_Q06 | 13.49/8.81 | True | 其他协议/待收录 | complete |
| safepair_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7364 | CORE_V4_DOCK_40_Q06_HOLD80 | 16.03/11.26 | True | P | complete |
| safepair_q06_h80_BI_B_WALL_06CM_d040_probe_s7364 | CORE_V4_DOCK_40_Q06_HOLD80 | 5.42/1.96 | True | B | complete |
| ref_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7364 | CORE_V4_DOCK_40_Q06_HOLD80 | 11.85/8.00 | True | P | complete |
| ref_q06_h80_BI_D_DENSITY_HIGH_d040_reference_right_s7364 | CORE_V4_DOCK_40_Q06_HOLD80 | 13.17/9.72 | True | P | complete |
| draw001_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7402 | CORE_V4_DOCK_40_Q06_HOLD80 | 13.96/9.88 | True | P | complete |
| draw001_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7402 | CORE_V4_DOCK_40_Q06_HOLD80 | 12.88/8.60 | True | P | complete |
| draw001_q06_h80_BI_B_WALL_06CM_d040_probe_s7402 | CORE_V4_DOCK_40_Q06_HOLD80 | 5.52/2.60 | False | U | OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN |
| draw002_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7404 | CORE_V4_DOCK_40_Q06_HOLD80 | 12.53/8.19 | True | P | complete |
| draw002_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7404 | CORE_V4_DOCK_40_Q06_HOLD80 | 14.38/10.14 | True | P | complete |
| draw002_q06_h80_BI_B_WALL_06CM_d040_probe_s7404 | CORE_V4_DOCK_40_Q06_HOLD80 | 4.84/1.91 | True | B | complete |
| draw003_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7406 | CORE_V4_DOCK_40_Q06_HOLD80 | 9.05/8.22 | True | U | NO_INDEPENDENT_PASSAGE_PROOF |
| draw003_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7406 | CORE_V4_DOCK_40_Q06_HOLD80 | 12.90/9.73 | True | U | NO_INDEPENDENT_REGISTERED_CHANNEL_BLOCK_PROOF |
| draw003_q06_h80_BI_B_WALL_06CM_d040_probe_s7406 | CORE_V4_DOCK_40_Q06_HOLD80 | 5.86/1.97 | True | B | complete |
| draw004_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7408 | CORE_V4_DOCK_40_Q06_HOLD80 | 11.37/7.43 | True | P | complete |
| draw004_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7408 | CORE_V4_DOCK_40_Q06_HOLD80 | 12.74/7.86 | True | P | complete |
| draw004_q06_h80_BI_B_WALL_06CM_d040_probe_s7408 | CORE_V4_DOCK_40_Q06_HOLD80 | 4.17/1.97 | True | B | complete |
| draw005_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7410 | CORE_V4_DOCK_40_Q06_HOLD80 | 12.16/7.95 | True | P | complete |
| draw005_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7410 | CORE_V4_DOCK_40_Q06_HOLD80 | 15.24/10.96 | True | P | complete |
| draw005_q06_h80_BI_B_WALL_06CM_d040_probe_s7410 | CORE_V4_DOCK_40_Q06_HOLD80 | 5.74/1.99 | False | U | OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN |

较近停靠的Q06开发配置已取得普通帘12.72/8.41cm、350g/m²重帘13.49/8.81cm及完整回位。普通帘探测阶段的非手臂原生凸包至初始帘面最小间隙约19.41cm；这是记录状态的离线几何审核，不是部署输入，也不是连续时间碰撞证明。

Q06的6cm墙试验左手到5.89cm、原生手部凸包接近刚板；随后43.165s出现左手/布料包络未决交叠（5.011mm）。没有完成回位，仍为U，不能计入有效B。2/4cm同样保留真实失败与截断历史。原生表面复核没有排除这些检查，不能将exact标记改为真来绕过保护。

修订HOLD80：首次合法motor-HOLD后，另一手最多继续0.8s，再使用原0.4s保持及连续撤回；所有材料共享该动作预算。原关节/稳定性/碰撞保护不变，不读取墙位置，也不把motor-HOLD直接转成B。旧Q05/Q06及新HOLD80分别管理。

当前所选版本：`CORE_V4_DOCK_40_Q06_HOLD80`。实际新版数据：`{'selected_runs': 19, 'episodes_with_history': 19, 'label_counts': {'0': 4, '1': 11, '-1': 4}, 'independent_passage_runs': 6, 'exact_config_P_transfers': 5, 'formal_eligible_episodes': 0}`；有标签独立配置/物理家族：10/7。cohort收录时刻为UTC 2026-12-03T03:43:13.223918+00:00，进行中的新任务在下一真实组边界收录。

参考真值协议为CORE_V4_RGBD_DIRECT_RIGHT_V1：所有方法采用同一RGB-D确定的帘内靠右直接路径；无材料或模型决定的换侧后备。P须独立全身通过、PointGoal及脱离证据；覆盖合法通道的固定墙须有效物理交互及完整回位才提供本批B证据。失败/U不作为B。

模型已改为单一障碍级p_trav。R1、R2-M、R2-P、R2保留共享双手编码、Body-Action及简单拼接MLP；未来响应分别预测左右手和身体。R2-P/R2的分类与响应损失在同一次反传中联合优化。左右分类和四状态头已从新模型移除，旧checkpoint不修改。

真实拟合状态：{'status': 'COMPLETED_AVAILABLE_METHODS', 'evidence_scope': 'DEVELOPMENT_ONLY_NO_FORMAL_CLAIMS', 'actual_completed_fits': 55, 'group_support': {'train': {'0': {'physical_config_id': 3, 'physical_family': 3}, '1': {'physical_config_id': 4, 'physical_family': 4}}, 'validation': {'0': {'physical_config_id': 1, 'physical_family': 1}, '1': {'physical_config_id': 2, 'physical_family': 2}}}, 'skipped_methods': [{'method': 'R2_NORMAL_RESPONSE_RESIDUAL', 'status': 'NOT_TRAINED', 'reason': 'NO_EXPLICIT_TRAIN_FREE_RESPONSES'}], 'train_histories': 13, 'validation_labeled_histories': 5}。

新版HOLD80普通帘幕已取得16.03/11.26cm、完整回位、约2.9mm初始前后差；该次非手臂原生凸包至初始帘面最小间隙约14.56cm。两次相同名义停靠参数的实际初始间隙不同，名义前移4cm不能解释为精确实现4cm。与墙试验比较时保留实际初始状态、动作参考和HOLD时刻，不将差异全归因于墙。

标签验收版本CORE_V4_OBSTACLE_EVIDENCE_V2仅对固定墙探测区分手部高度质量与物理有效性：6cm试验右手高度跨度8.892cm超过旧通用质量8cm，但10348个原生保护样本全部通过、无任何错误、回位1.645/1.774cm。旧motion_quality=False原样保留；P参考、真实物理保护、原回位/身体位移条件不修改。V1收录器源码与旧cohort已归档，所有方法使用同一V2标签。

当前训练仅作为开发性拟合；最新已完成批次为13条Train历史（P7/B3/U3），Validation有标签历史5条；选择方式['VALIDATION_CLASSIFICATION_ONLY']。没有Validation时保留预设末轮，不根据训练正确率挑选模型。U不进入分类损失，仅可在真实截断前的合法Train前缀参加响应预测。归一化只用Train；Test/Calibration/Confirmation历史文件不由训练器打开。缺少明确Train自由响应时，正常响应残差消融不伪造训练结果。

尚未建立5%误放行风险保证，尚不能判断双手优于最佳单手或R2优于基线。R3在线序贯决策尚未获得足够独立校准证据，不能把离线开发概率当成已认证导航策略。

相近初始状态的HOLD80配对：普通帘通行参考的探测前缀与6cm墙初始手部间隙差7.31/5.41mm，骨盆yaw差0.149度。前伸4秒时参考进度0.607/0.622，普通帘深度8.35/6.24cm，墙条件5.38/1.76cm；左手tracking RMS为0.0328/0.0656rad。这是单配对开发机制证据，尚不是已复现的泛化分类收益。详见PAIRED_WALL6_HOLD80.png及原始窗口表。

首个6cm墙成功记录最大深度5.42/1.96cm，记录的原生手部凸包至刚板最近间隙为左4.60mm、右39.88mm；布料形变及手部邻域支持布料传递刚性约束，不能宣称双手均直接碰到刚板。新增226g/m²、1.24m宽度的draw001已完成普通帘通行与探测，但6cm墙在41.87s、撤回开始后触发交叠保护，仍为U。少量开发配置成功尚未建立跨配置可靠性。重复的同场景同错误由局部熔断隔离，其他合法场景继续。

HOLD80已结束的6cm墙任务共6次，其中无错误且完整撤回4次，其他记录保留原故障/未完成状态。这里是全部已结束任务的技术复验计数，不把它当成固定配置重复成功率或正式科学结论。

第二组独立Train配置draw002（278g/m²、1.40m宽）取得无墙真实全身通行及6cm墙完整撤回。配对的初始左右间隙差仅0.72/0.77mm，yaw差0.522度。共同前伸3秒、尚未motor-HOLD时，参考进度0.463/0.450；无墙深度5.55/4.09cm、墙条件4.52/1.91cm，tracking RMS分别0.0260/0.0369与0.0642/0.0503rad。这为6cm墙通过布料传递约束提供第二个独立开发配置证据；不同初始姿态和参考微差仍保留，不作精确因果效应或算法泛化结论。对应曲线PAIR_ordinary_core_v4_draw002_q06_h80_BI_B_WALL_06CM_d040_probe_s7404.png。

第三组342g/m²、1.36m宽的无墙参考已执行至complete，但full_body_passage_records为空：未同时满足原有全碰撞体越面、原覆盖宽度内及姿态条件持续0.5s的通行证明。因此该参考及其配对probe仍为U，不按帘幕名称或状态机完成推断P，也不将它们视为B。该组6cm墙已独立取得完整回位与有效B证据。

draw001撤回失败复算：41.860s首个撤回周期共同速度governor为0，参考未开始回退；draw002为1并正常回退。任务参考没有突跳。失败前HOLD末段已出现手部及布料动态差异，但未证明门控停滞导致41.870s交叠，也不能仅归因于材料质量。当前保留UNKNOWN和原保护，未将控制器问题宣称修复；详见CORE_V4_CONTACT_RETURN_DIAGNOSIS.md及配对曲线。

draw005的374g/m²、1.30m宽重帘已取得独立全身通行；配对探测15.24/10.96cm并完整回位。其6cm墙在41.285s前伸阶段再次触发OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN，保留U，不能由draw001的撤回门控现象解释。现有局部熔断在同场景同原因达到两次后隔离后续6cm墙任务，继续其他合法物理配置。隔离后尚不能获得完整P/B的Calibration/Test/Confirmation；这些分区的缺口不能用已有开发结果替代，也不表示正式研究完成。

原生物理任务记录的峰值：{'gpu_mib': 12522, 'rss_mib': 7931.515625}；未超过现有GPU24576MiB/RSS36864MiB保护。全部56场景的新协议状态另存SCENE56_CORE_V4_STATUS.csv，旧矩阵及历史状态表不改写。

真实拟合与预测索引：CORE_V4_METHODS_ACTUAL_STATUS.json；各批次另存CORE_V4_TRAINING_BATCH_INDEX.json。最新批次55个实际拟合均使用自身冻结cohort，后续数据不追记为旧模型训练样本。R2-P/R2每个初始化实际分类/响应/优化器更新为[(120, 156, 156)]；分类与响应在有标签历史上联合反传，无标签历史只优化响应。If–else/历史统计规则另存rules_frozen_default.json，RESPONSIVE保留CONTINUE语义。样本和独立配置仍不足，不提供正式方法排名或伪造置信区间。

单手输入消融保留共同的身体和双侧已执行/计划动作，所以它衡量冻结双手探索协议内的传感器贡献，不是独立的单手探索策略。已审计的7389854e97a1批次10条Train历史的candidate两通道均为0，无参考角色/候选侧泄漏。已存预测中的classification_supervised是任务模式字段，U行虽显示true，实际标签损失被label>=0屏蔽；该字段歧义在新索引单独注明，旧预测文件不改写。

已修复一次训练启动路径问题：监督器先在输出目录写入cohort快照，与训练器拒绝未注册非空输出目录的检查冲突。输入快照现独立保存至training_cohorts，原失败目录保留；此次修复没有重跑物理episode。

视频使用同一真实episode的机器人及布料10Hz同步原始记录；1920×1080、无补帧、无重新随机仿真。RGB-D旧帧标明采集时刻，诊断相机不作为部署传感器。

首次冻结Validation评估已实际完成：3条历史、2个物理配置、1个外层布料家族；训练manifest哈希为`8bb7c7edabe57a7ae11dd7f8e765dff7fd6419aa17b97efa88173d14596264ca`，评估cohort哈希为`da36d3ffb3de1a653610533cd9ef30267547fb9ac160c6a6b9f0e1d92c134bd7`。该结果绑定自己的冻结模型和评估快照，不随滚动数据或新训练批次改变。

所有方法末次判断均正确，包括单帧MLP和单手消融。因此当前证据不能证明完整时序、选择性记忆、响应预测或双手融合有独立收益。

评估仅使用冻结checkpoint及Train归一化做CPU推理，没有重训或调阈值，没有读取Test/Calibration/Confirmation历史。部分墙条件的早期前缀仍有p_trav>0.5；它们是同一物理历史上的多个时间点，既不能算成独立错误试验，也不能当成已认证提前放行。五初始化范围不是配置级置信区间，当前独立P/B配置不足以估计可靠CI或5%风险。

If–else和历史规则的full-budget候选判断另存，RESPONSIVE仍为CONTINUE；诊断候选混淆不是实际导航放行结果。详见[冻结Validation结果](CORE_V4_FROZEN_VALIDATION_RESULTS_ZH.md)、[逐方法表](CORE_V4_FROZEN_VALIDATION_METHODS.csv)及[合法前缀概率曲线](CORE_V4_FIGURES/VALIDATION_PREFIX_PROBABILITIES.png)。

- [ordinary_core_v4_safepair_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7364](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/videos/01_rgbd_closer_dock_full_return.mp4)：526帧，52.6s，黑帧0，完整回位=True。

- [ordinary_core_v4_ref_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7364](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/videos/02_ordinary_cloth_probe_and_registered_reference.mp4)：771帧，77.1s，黑帧0，完整回位=True。

- [ordinary_core_v4_safepair_q06_h80_BI_B_WALL_06CM_d040_probe_s7364](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/videos/03_hidden_wall6_response_hold_return.mp4)：517帧，51.7s，黑帧0，完整回位=True。

详细曲线：[CORE_V4_FIGURES](CORE_V4_FIGURES)；原始对照：[CORE_V4_MATCHED_RESPONSE_WINDOWS.json](CORE_V4_MATCHED_RESPONSE_WINDOWS.json)；碰撞根证据：[CORE_V4_DATA_COLLISION_ROOT_CERTIFICATE.json](CORE_V4_DATA_COLLISION_ROOT_CERTIFICATE.json)。

后台实际服务：
```text
sim5090-core-v4-continuous.service
MainPID=607979
ActiveState=active
SubState=running
sim5090-core-v4-matched.service
MainPID=0
ActiveState=inactive
SubState=dead
```

滚动执行checkpoint：{'utc': '2026-12-03T03:44:42.876859+00:00', 'pid': 607979, 'status': 'RUNNING_NEW_PHYSICAL_DRAW', 'research_complete': False, 'draw': 6, 'split': 'calibration', 'ids': ['ordinary_core_v4_draw006_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7412', 'ordinary_core_v4_draw006_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7412']}。8组已注册的新质量/宽度配置按家族整体分配Train/Validation/Calibration/Test/Confirmation，随后继续既有PVC、开放网格和滑轨Builder；未执行任务不计入结果。当前注册批次结束也不表示研究完成。

恢复和查看（先确认同名服务/worker未运行；同一入口会跳过已处置ID）：
```bash
cd /home/ivy/curtein/round4070-g-5090
systemctl --user status sim5090-core-v4-continuous.service
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/continue_sim5090_core_v4.py
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_core_v4.py
```

旧启动账本未重置；历史实际调用计数342，最新追加预算版本210。新物理配置按质量/宽度真实变化登记，与重复seed区分；原生单Kit锁、资源限制、超时及局部失败熔断保留。未进行PPO、旧暂停队列或Git push。
