Core V4 实际结果（UTC 2026-12-03T02:41:29.560733+00:00）

本轮继承 ce41405。原56场景、旧左右标签、冻结FALCON和旧模型均保留；暂停复杂固定拓扑新增采集。此报告不把排队、生成脚本或训练拟合视为已经证明的通行能力。

已结束的真实Native调用：14；累计物理步：155244。当前任务：`ordinary_core_v4_draw002_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7404`，状态：`RUNNING`。

| 实际episode | 版本 | 左/右最大深度cm | 完整回位 | 失败/状态 |
|---|---|---:|---|---|
| range_BI_B_WALL_NOWALL_d020_probe_s7364 | CORE_V4_DOCK_20 | 11.90/6.96 | True | complete |
| range_BI_B_WALL_NOWALL_d040_probe_s7364 | CORE_V4_DOCK_40 | 未进入前伸/待审计 | False | CORE_PRECONTACT_ALIGNMENT_TASK_TIMEOUT |
| range_q06_BI_B_WALL_NOWALL_d040_probe_s7364 | CORE_V4_DOCK_40_Q06 | 12.72/8.41 | True | complete |
| matched_q06_BI_B_WALL_06CM_d040_probe_s7364 | CORE_V4_DOCK_40_Q06 | 5.89/1.93 | False | OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN |
| matched_q06_BI_B_WALL_02CM_d040_probe_s7364 | CORE_V4_DOCK_40_Q06 | 1.74/-1.70 | False | OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN |
| matched_q06_BI_B_WALL_04CM_d040_probe_s7364 | CORE_V4_DOCK_40_Q06 | 3.53/-0.03 | False | OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN |
| heavy_q06_BI_D_DENSITY_HIGH_d040_probe_s7364 | CORE_V4_DOCK_40_Q06 | 13.49/8.81 | True | complete |
| safepair_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7364 | CORE_V4_DOCK_40_Q06_HOLD80 | 16.03/11.26 | True | complete |
| safepair_q06_h80_BI_B_WALL_06CM_d040_probe_s7364 | CORE_V4_DOCK_40_Q06_HOLD80 | 5.42/1.96 | True | complete |
| ref_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7364 | CORE_V4_DOCK_40_Q06_HOLD80 | 11.85/8.00 | True | complete |
| ref_q06_h80_BI_D_DENSITY_HIGH_d040_reference_right_s7364 | CORE_V4_DOCK_40_Q06_HOLD80 | 13.17/9.72 | True | complete |
| draw001_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7402 | CORE_V4_DOCK_40_Q06_HOLD80 | 13.96/9.88 | True | complete |
| draw001_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7402 | CORE_V4_DOCK_40_Q06_HOLD80 | 12.88/8.60 | True | complete |
| draw001_q06_h80_BI_B_WALL_06CM_d040_probe_s7402 | CORE_V4_DOCK_40_Q06_HOLD80 | 5.52/2.60 | False | OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN |

较近停靠的Q06开发配置已取得普通帘12.72/8.41cm、350g/m²重帘13.49/8.81cm及完整回位。普通帘探测阶段的非手臂原生凸包至初始帘面最小间隙约19.41cm；这是记录状态的离线几何审核，不是部署输入，也不是连续时间碰撞证明。

Q06的6cm墙试验左手到5.89cm、原生手部凸包接近刚板；随后43.165s出现左手/布料包络未决交叠（5.011mm）。没有完成回位，仍为U，不能计入有效B。2/4cm同样保留真实失败与截断历史。原生表面复核没有排除这些检查，不能将exact标记改为真来绕过保护。

修订HOLD80：首次合法motor-HOLD后，另一手最多继续0.8s，再使用原0.4s保持及连续撤回；所有材料共享该动作预算。原关节/稳定性/碰撞保护不变，不读取墙位置，也不把motor-HOLD直接转成B。旧Q05/Q06及新HOLD80分别管理。

当前所选版本：`CORE_V4_DOCK_40_Q06_HOLD80`。实际新版数据：`{'selected_runs': 10, 'episodes_with_history': 7, 'label_counts': {'0': 1, '1': 5, '-1': 1}, 'independent_passage_runs': 3, 'exact_config_P_transfers': 2, 'formal_eligible_episodes': 0}`；有标签独立配置/物理家族：4/3。

参考真值协议为CORE_V4_RGBD_DIRECT_RIGHT_V1：所有方法采用同一RGB-D确定的帘内靠右直接路径；无材料或模型决定的换侧后备。P须独立全身通过、PointGoal及脱离证据；覆盖合法通道的固定墙须有效物理交互及完整回位才提供本批B证据。失败/U不作为B。

模型已改为单一障碍级p_trav。R1、R2-M、R2-P、R2保留共享双手编码、Body-Action及简单拼接MLP；未来响应分别预测左右手和身体。R2-P/R2的分类与响应损失在同一次反传中联合优化。左右分类和四状态头已从新模型移除，旧checkpoint不修改。

真实拟合状态：{'status': 'COMPLETED_AVAILABLE_METHODS', 'evidence_scope': 'DEVELOPMENT_ONLY_NO_FORMAL_CLAIMS', 'actual_completed_fits': 55, 'group_support': {'train': {'0': {'physical_config_id': 1, 'physical_family': 1}, '1': {'physical_config_id': 2, 'physical_family': 2}}, 'validation': {'0': {'physical_config_id': 0, 'physical_family': 0}, '1': {'physical_config_id': 0, 'physical_family': 0}}}, 'skipped_methods': [{'method': 'R2_NORMAL_RESPONSE_RESIDUAL', 'status': 'NOT_TRAINED', 'reason': 'NO_EXPLICIT_TRAIN_FREE_RESPONSES'}]}。

新版HOLD80普通帘幕已取得16.03/11.26cm、完整回位、约2.9mm初始前后差；该次非手臂原生凸包至初始帘面最小间隙约14.56cm。两次相同名义停靠参数的实际初始间隙不同，名义前移4cm不能解释为精确实现4cm。与墙试验比较时保留实际初始状态、动作参考和HOLD时刻，不将差异全归因于墙。

标签验收版本CORE_V4_OBSTACLE_EVIDENCE_V2仅对固定墙探测区分手部高度质量与物理有效性：6cm试验右手高度跨度8.892cm超过旧通用质量8cm，但10348个原生保护样本全部通过、无任何错误、回位1.645/1.774cm。旧motion_quality=False原样保留；P参考、真实物理保护、原回位/身体位移条件不修改。V1收录器源码与旧cohort已归档，所有方法使用同一V2标签。

当前训练仅作为开发性拟合；第一批为4条Train历史（P3/B1），没有Validation，按预设12个epoch保留末轮，不根据训练正确率挑选模型。有Validation后才按Validation选择。归一化只用Train；Test/Calibration/Confirmation历史文件不由训练器打开。保存每个初始化的独立checkpoint、因果前缀预测和联合损失更新记录。缺少明确Train自由响应时，正常响应残差消融不伪造训练结果。

尚未建立5%误放行风险保证，尚不能判断双手优于最佳单手或R2优于基线。R3在线序贯决策尚未获得足够独立校准证据，不能把离线开发概率当成已认证导航策略。

相近初始状态的HOLD80配对：普通帘通行参考的探测前缀与6cm墙初始手部间隙差7.31/5.41mm，骨盆yaw差0.149度。前伸4秒时参考进度0.607/0.622，普通帘深度8.35/6.24cm，墙条件5.38/1.76cm；左手tracking RMS为0.0328/0.0656rad。这是单配对开发机制证据，尚不是已复现的泛化分类收益。详见PAIRED_WALL6_HOLD80.png及原始窗口表。

6cm墙的成功记录最大深度5.42/1.96cm，记录的原生手部凸包至刚板最近间隙为左4.60mm、右39.88mm；布料形变及手部邻域支持布料传递刚性约束，不能宣称双手均直接碰到刚板。新增226g/m²、1.24m宽度的draw001已完成普通帘通行与探测，但6cm墙在41.87s、撤回开始后触发交叠保护，仍为U。一个开发配置的成功尚未证明跨配置可靠性。重复的同场景同错误由局部熔断隔离，其他合法场景继续。

原生物理任务记录的峰值：{'gpu_mib': 12522, 'rss_mib': 7931.515625}；未超过现有GPU24576MiB/RSS36864MiB保护。全部56场景的新协议状态另存SCENE56_CORE_V4_STATUS.csv，旧矩阵及历史状态表不改写。

真实拟合与预测索引：CORE_V4_METHODS_ACTUAL_STATUS.json。当前训练快照只有4条，后续已采集数据不追记为该批模型的训练样本。55个独立checkpoint是11组方法/输入消融×5初始化；R2-P/R2每个拟合都有48次联合分类/响应优化。If–else/历史统计规则另存rules_frozen_default.json，RESPONSIVE保留CONTINUE语义。样本和独立配置仍不足，不提供正式方法排名或伪造置信区间。

已修复一次训练启动路径问题：监督器先在输出目录写入cohort快照，与训练器拒绝未注册非空输出目录的检查冲突。输入快照现独立保存至training_cohorts，原失败目录保留；此次修复没有重跑物理episode。

视频使用同一真实episode的机器人及布料10Hz同步原始记录；1920×1080、无补帧、无重新随机仿真。RGB-D旧帧标明采集时刻，诊断相机不作为部署传感器。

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

滚动执行checkpoint：{'utc': '2026-12-03T02:37:25.825925+00:00', 'pid': 607979, 'status': 'RUNNING_NEW_PHYSICAL_DRAW', 'research_complete': False, 'draw': 2, 'split': 'train', 'ids': ['ordinary_core_v4_draw002_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7404', 'ordinary_core_v4_draw002_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7404', 'ordinary_core_v4_draw002_q06_h80_BI_B_WALL_06CM_d040_probe_s7404']}。8组已注册的新质量/宽度配置按家族整体分配Train/Validation/Calibration/Test/Confirmation，随后继续既有PVC、开放网格和滑轨Builder；未执行任务不计入结果。当前注册批次结束也不表示研究完成。

恢复和查看（先确认同名服务/worker未运行；同一入口会跳过已处置ID）：
```bash
cd /home/ivy/curtein/round4070-g-5090
systemctl --user status sim5090-core-v4-continuous.service
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/continue_sim5090_core_v4.py
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_core_v4.py
```

旧启动账本未重置；历史实际调用计数330，最新追加预算版本206。新物理配置按质量/宽度真实变化登记，与重复seed区分；原生单Kit锁、资源限制、超时及局部失败熔断保留。未进行PPO、旧暂停队列或Git push。
