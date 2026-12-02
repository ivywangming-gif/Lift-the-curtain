# Core V1 正例恢复及门禁修订：实际结果
更新时间：2026-12-02T13:31:37.305139+00:00。研究尚未完成；此文件仅汇总已落盘证据。

1. **当前GPU任务**：恢复入口状态 `RUNNING_PHYSICS`；Native任务 `ordinary_core_recovery_v2_recovery_normal_test_001_BI_B_WALL_NOWALL_reference_right_s7364`，worker PID `4107008`。渲染和物理串行使用单Kit锁；训练开发采用CPU单线程。
2. **手速门禁来源**：世界X绝对速度0.20 m/s、碰撞表面速度模长0.50 m/s都是项目附加软件门禁，不是G1官方端点速度上限。旧Core站立分支覆盖了已有诊断策略。新协议 `CORE_EVIDENCE_GATES_V2` 只把这些量改为原始诊断，保留Native关节位置/速度/力矩、非有限状态、跌倒/姿态、碰撞穿透等停止机制。
3. **4 cm失败原因**：draw005 seed7362在32.160 s的extend阶段，右手表面速度模长0.517788 m/s超过0.50；该次左右|vx|为0.156372/0.077619 m/s，没有触发X阈值。相对冻结falcon_contract上限的最大关节速度比0.02437、施加力矩比0.27794；实际执行器缩放另存于native_motor_limit_readback.json。另一个seed7363则是右手X速度0.202618超过0.20，不能混为同一种事件。详细线/角速度分解、参考、tracking、负载和200 Hz邻近窗口见GATE_AUDIT_V2.json。
   修订后的配对4cm试验运行6877步，在34.385 s撤回阶段由保留的几何保护停止：right_rubber_hand与布料face691的保守外包络内重叠证据5.387 mm。不能排除超5mm穿透，因此保留技术无效/U；不能因旧手速不再截断就把它标B。
4. **布料保护与脱离**：旧数据存在仍近身与已远离身体两类速度触发，不能统一解释成缠绕。draw002左参考触发时other-body近邻约0.994 m、draw003右seed7363约0.501 m，且已记录全身越面；近邻距离本身不等于完成PointGoal或独立认证脱离。旧技术失败不回写为P。
5. **布料门禁修订**：新协议把单独节点速度>5 m/s改为诊断，attachment漂移>20 mm、邻边伸长比>3仍硬停止，真实布料/机器人穿透仍检查。NVIDIA deformable-surface schema的maxVelocity是可配置量（默认inf），并未把5 m/s规定为通用数值有效性界线；这不是对任意高速状态安全性的保证。
   官方来源：[PhysxDeformableSurfaceAPI](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_deformable_surface_a_p_i.html)。
   短续跑实际结果：`{'valid_for_reference_retry': True, 'actual_steps': 12341, 'physical_error': 'CORE_BOUNDED_SPEED_DIAGNOSTIC_ENDED_NOT_A_LABEL', 'peak_speed_mps': 5.236045837402344, 'last_250ms_speed_max_mps': 0.04519970715045929, 'max_stretch': 1.1123400926589966, 'max_attachment_drift_m': 0.00013190065510571003, 'no_supervised_label': True, 'source_sha256': '1aa100d6b6e5c8cf8cddd459249922d1659f9230079d1133d0e8ba00d9c81dc7'}`。诊断尾段有界2秒，不生成监督标签。
   后续完整有效P参考中，draw003右侧实际节点速度峰值7.201 m/s、最大邻边拉伸1.115、attachment漂移0.132 mm；draw002左侧峰值6.473 m/s、拉伸1.152、漂移0.121 mm。两者均完成物理有效的全身通过与脱离，旧5m/s单项终止会再次截断。该证据支持取消这一个无依据硬停止，不能推广为任意高速布料都有效。
6. **独立P恢复**：见下方实际split及新任务明细；只接受完成、全身通过、目标到达、脱离和物理有效性共同成立的参考。不把无墙探测直接标P。
   真实材料/几何对照见CORE_MATERIAL_ACTUAL_COMPARISON_V2.json：同一216.547 g/m²、1.494 m宽配置旧版被速度门禁截断，新版通过；288.879 g/m²、1.294 m宽左侧参考及350 g/m²、1.28 m宽重帘参考亦已通过。均保留约3.50 cm下摆高度、原FALCON及碰撞。原生材质density/thickness/friction/damping已回读；mass=0为自动质量模式，不把名义面积×面密度冒充已直接量测的求解器总质量。未开展重量优化。
7. **固定拓扑**：新任务复用原56场景中的左右底角、三角镜像、四角及滑轨Builder。本轮已实际落盘的合法历史数量（可以包含技术停止前的截断历史，不能据此认证场景有效）：`{'BI_C_LEFT_BOTTOM_CORNER': 0, 'BI_C_RIGHT_BOTTOM_CORNER': 0, 'BI_C_THREE_MISSING_BOTTOM_LEFT': 0, 'BI_C_THREE_MISSING_BOTTOM_RIGHT': 0, 'BI_C_FOUR_CORNERS': 0, 'BI_F_TOP_RAIL': 0}`。零表示尚无实际反馈，不能把注册任务说成已验证。原56场景保留。

8. **正式监督数据（episode口径）**：P表示至少一个已独立证实侧通行；B表示双侧均有有效阻挡证据，UNKNOWN不算B。
| Split | P | B | Episode | 物理配置 | 家族 | P家族 |
|---|---:|---:|---:|---:|---:|---:|
| train | 5 | 15 | 20 | 11 | 7 | 3 |
| validation | 2 | 13 | 15 | 9 | 8 | 2 |
| calibration | 1 | 9 | 10 | 6 | 6 | 1 |
| test | 0 | 7 | 7 | 4 | 4 | 0 |

家族不跨split移动；Confirmation不用于门禁调试或训练选择。Core Test按冻结协议留作评价，不用于门禁调试或阈值选择。当前恢复结果仍属开发研究，不宣称最终确认。

9. **E1/E2口径**：原TP4/TN7/FP10/FN0来自全部21条Train参考，包含4条混合起步pilot；正式Train仅17条（P2/B15），排除这4条pilot。两者不是同一个分母。原报告没有改阈值；现在分别输出 `train_reference_check` 和 `formal_train_reference_check` 以及实际episode ID。当前完整结果见E1_E2_EXECUTION_STATUS.json。
   旧workflow还会因docking布尔量不适用于Core正常步态接近，把干净完整参考记为TASK_INCOMPLETE。v91仅修正后续Core执行状态口径：要求真实完整回位，以及参考角色的passage；独立数据审核仍单独认证P/B/U。旧checkpoint状态不回写。
10. **真实训练**：响应预测 `SMOKE_PASSED`，33条合法Train历史、99次真实更新，loss曲线及checkpoint SHA已保存。三轮Train-only开发训练已完成 15 个结构/消融，各自独立checkpoint；含R1、R2-M、R2-P/R2结构、MLP-S/H和TCN。R2-P/R2的响应损失训练在独立响应实验中完成，不能把分类梯度检查称为完整联合训练。它们都是开发验证，不构成跨场景排名。正式五初始化状态：`COMPLETED`。R3仍需真实提前停止分支及独立校准，尚未宣称实现在线控制。

   五初始化拟合完成与独立评价完成是两回事。当前正式评价状态：`WAITING_FOR_DATA`；早期拟合冻结版本缺少Cal/Test正例时，评价器会等待，不把后来新样本静默换进旧manifest。后续完整恢复批次形成新冻结版本再拟合/评价。当前不宣布最终优胜方法。

11. **真实视频**：全部为原episode同步机器人+布料状态，1920×1080、实际10 Hz，未补帧，无停止后的虚构运动。屏幕标注NO TRAVERSABILITY MODEL / OFFLINE STATE REPLAY。
- [01_original_cloth_speed_failure.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/01_original_cloth_speed_failure.mp4)：530帧，53.0秒，解码VERIFIED、黑帧0；源 `ordinary_core_v1_core_draw003_rgbdv2_BI_B_WALL_NOWALL_reference_right_s7362`。
- [02_original_heavy350_complete_pass.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/02_original_heavy350_complete_pass.mp4)：625帧，62.5秒，解码VERIFIED、黑帧0；源 `ordinary_core_v1r4_heavy350_reference_right`。
- [03_original_wall4_hand_gate.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/03_original_wall4_hand_gate.mp4)：321帧，32.1秒，解码VERIFIED、黑帧0；源 `ordinary_core_v1_core_draw005_rgbdv2_BI_B_WALL_04CM_probe_s7362`。
- [04_repaired_wall4_probe_actual.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/04_repaired_wall4_probe_actual.mp4)：343帧，34.3秒，解码VERIFIED、黑帧0；源 `ordinary_core_recovery_v2_wall4_hand_gate_pair`。
- [05_new_independent_passage.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/05_new_independent_passage.mp4)：658帧，65.8秒，解码VERIFIED、黑帧0；源 `ordinary_core_recovery_v2_draw003_right_reference`。

12. **后台与续跑**：旧负例滚动服务暂停。恢复服务按配对诊断→独立P→匹配固定/墙条件→训练→P优先新物理家族滚动执行；相同未修复技术失败有限熔断，不退回6 cm负例无限采集。保留原预算账本并仅追加实际任务额度，原始失败不删除。

本轮新增实际结果（物理状态与独立参考标签分开）：
| Task | 场景 | Split | 角色 | 物理状态 | 参考标签 | 具体技术原因 |
|---|---|---|---|---|---|---|
| ordinary_core_recovery_v2_cloth_speed_tail2s | BI_B_WALL_NOWALL | train | diagnostic | TECHNICALLY_BLOCKED | U | CORE_BOUNDED_SPEED_DIAGNOSTIC_ENDED_NOT_A_LABEL |
| ordinary_core_recovery_v2_wall4_hand_gate_pair | BI_B_WALL_04CM | validation | probe | TECHNICALLY_BLOCKED | U | OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN |
| ordinary_core_recovery_v2_draw003_right_reference | BI_B_WALL_NOWALL | train | reference_right | PHYSICS_VALID_UNLABELLED | P | [] |
| ordinary_core_recovery_v2_draw002_left_reference | BI_B_WALL_NOWALL | train | reference_left | PHYSICS_VALID_UNLABELLED | P | [] |
| ordinary_core_recovery_v2_recovery_heavy_val_001_BI_A01_BASIC_CLOTH_reference_right_s7364 | BI_A01_BASIC_CLOTH | validation | reference_right | PHYSICS_VALID_UNLABELLED | P | [] |
| ordinary_core_recovery_v2_recovery_matched_train_001_BI_B_WALL_NOWALL_reference_right_s7364 | BI_B_WALL_NOWALL | train | reference_right | PHYSICS_VALID_UNLABELLED | P | [] |
| ordinary_core_recovery_v2_recovery_normal_val_002_BI_B_WALL_NOWALL_reference_right_s7364 | BI_B_WALL_NOWALL | validation | reference_right | PHYSICS_VALID_UNLABELLED | P | [] |
| ordinary_core_recovery_v2_recovery_normal_cal_001_BI_B_WALL_NOWALL_reference_right_s7364 | BI_B_WALL_NOWALL | calibration | reference_right | PHYSICS_VALID_UNLABELLED | P | [] |

新参考P的独立物理证据：
- `ordinary_core_recovery_v2_draw003_right_reference`：`{'valid': True, 'complete_cloth_behind_native_body_gap_m': 1.648069542589532, 'full_body_record': {'step': 12278, 'native_all_body_min_x': 2.2390273152522817, 'inside_original_width': True, 'full_body': True, 'stable_settle_s': 0.5}, 'goal_error_m': 0.030032551078733642, 'map_source': 'Actual onboard RGBD/DINO/SAM/depth + encoder FK/IMU/foot odometry; no simulator truth'}`。
- `ordinary_core_recovery_v2_draw002_left_reference`：`{'valid': True, 'complete_cloth_behind_native_body_gap_m': 1.658989988045299, 'full_body_record': {'step': 10784, 'native_all_body_min_x': 1.080460238182566, 'inside_original_width': True, 'full_body': True, 'stable_settle_s': 0.5}, 'goal_error_m': 0.04883576945012823, 'map_source': 'Actual onboard RGBD/DINO/SAM/depth + encoder FK/IMU/foot odometry; no simulator truth'}`。
- `ordinary_core_recovery_v2_recovery_heavy_val_001_BI_A01_BASIC_CLOTH_reference_right_s7364`：`{'valid': True, 'complete_cloth_behind_native_body_gap_m': 1.6925884472358046, 'full_body_record': {'step': 12087, 'native_all_body_min_x': 2.476312106986767, 'inside_original_width': True, 'full_body': True, 'stable_settle_s': 0.5}, 'goal_error_m': 0.050143345036393616, 'map_source': 'Actual onboard RGBD/DINO/SAM/depth + encoder FK/IMU/foot odometry; no simulator truth'}`。
- `ordinary_core_recovery_v2_recovery_matched_train_001_BI_B_WALL_NOWALL_reference_right_s7364`：`{'valid': True, 'complete_cloth_behind_native_body_gap_m': 1.7303193082226764, 'full_body_record': {'step': 12151, 'native_all_body_min_x': 2.3051699500687035, 'inside_original_width': True, 'full_body': True, 'stable_settle_s': 0.5}, 'goal_error_m': 0.02993968789524795, 'map_source': 'Actual onboard RGBD/DINO/SAM/depth + encoder FK/IMU/foot odometry; no simulator truth'}`。
- `ordinary_core_recovery_v2_recovery_normal_val_002_BI_B_WALL_NOWALL_reference_right_s7364`：`{'valid': True, 'complete_cloth_behind_native_body_gap_m': 1.6290939633657837, 'full_body_record': {'step': 12253, 'native_all_body_min_x': 2.337609330340457, 'inside_original_width': True, 'full_body': True, 'stable_settle_s': 0.5}, 'goal_error_m': 0.028905706465661044, 'map_source': 'Actual onboard RGBD/DINO/SAM/depth + encoder FK/IMU/foot odometry; no simulator truth'}`。
- `ordinary_core_recovery_v2_recovery_normal_cal_001_BI_B_WALL_NOWALL_reference_right_s7364`：`{'valid': True, 'complete_cloth_behind_native_body_gap_m': 1.6354728340030906, 'full_body_record': {'step': 12292, 'native_all_body_min_x': 2.3554459720158603, 'inside_original_width': True, 'full_body': True, 'stable_settle_s': 0.5}, 'goal_error_m': 0.05255352393479256, 'map_source': 'Actual onboard RGBD/DINO/SAM/depth + encoder FK/IMU/foot odometry; no simulator truth'}`。

![200Hz布料短续跑实测](BOUNDED_CLOTH_CONTINUATION_V2.png)

恢复命令（先检查服务，避免双worker）：
```bash
systemctl --user status sim5090-core-recovery.service
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_core_recovery.py --run
```
保留冻结FALCON、旧模型、全部原始trial。暂不push。
