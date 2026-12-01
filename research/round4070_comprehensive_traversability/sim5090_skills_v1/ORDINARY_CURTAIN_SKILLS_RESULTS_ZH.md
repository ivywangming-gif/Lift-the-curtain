# 普通帘幕技能实际结果（CPU只读分析）

生成HKT：2026-12-01T15:29:54.909551+08:00；UTC：2026-12-01T07:29:54.909442+00:00；队列checkpoint心跳：2026-12-01T07:29:46.332468+00:00。
当前状态：RUNNING；任务：ordinary_v26_rgbd_mirrored_lateral_s7358；待执行：['ordinary_v26_rgbd_mirrored_lateral_s7358']。这是当前队列快照，未完成阶段不外推。

Native当前登记容量50；历史初始24及条件修复额度保留，新增容量逐版本登记，不重置旧调用。执行政策=OWNER_ROLLING_20261201。历史剩余54个PPO更新不作为永久上限；保存summary的实际PPO更新总数=0。模型比较不属本阶段；不自动认证、不新增监督标签。

当前执行服务checkpoint：PID=2348146，状态=ROLLING_IMPLEMENTED_PHYSICS_QUEUE，心跳UTC=2026-12-01T07:29:45.357207+00:00；runner PID=2401636，worker PID=2401652，当前记录物理步=0。OWNER_ROLLING政策采用sim5090-ordinary-rolling.service，无固定整轮截止；历史截止HKT=2026-12-01T15:02:22.301780+08:00仅保留旧账本语义。
当前manifest V26：累计登记任务ID 68（父版本67＋本次追加1），保留所有未启动依赖跳过ID。登记当时的调用核算（历史快照，不是当前待运行数）：{'used_physics': 48, 'pending_physics': 1, 'reserved_renderer': 1, 'projected_native_calls': 50, 'disposed_task_ids': 67}；在总额度50内=True。登记数不等于调用数或完成数；当前剩余队列见上方checkpoint。
本次登记追加Native额度=1；变更范围直接读取manifest.reason：V24 right-side candidate arrival was real but no directed side command: approach/tapping already placed body within target tolerance. New mirrored left goal using identical current-visual servo requires actual lateral correction from the observed negative-Y body bias; task side is instructed, no traversability decision. Existing V25 right-side initial/mass repeats continue independently.。
已用队列物理Native调用=49；另有记录的视频Native渲染=1，其中已验证视频=1；合计调用=50。保存实际结果=47，checkpoint已处置=67，依赖跳过不算物理成功。
Video06：侧录状态=VERIFIED，MP4及源文件哈希核对=True；361帧，36.1秒，10fps，1920×1080，黑帧=0。
视频源=/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue/ordinary_v3_long_probe_s7300；真实受控部分探测＋完整回位，非导航。full_return=True，ordinary_probe=False；不重执行物理、不插值。所有者报告已查3帧，全身可见；分析器核对保存哈希，不另作视觉认证。
MP4 SHA256：`b5f70ad693fcb8c3d68b14f71e3430ce70ce782f818faf9aeeeaed02eba5dc61`。当前服务已进入物理队列的状态以checkpoint为准，未来任务不计为已完成。

|阶段|实际结果数|程序结束数|原阶段验收且完整有效数|原motion_quality真且完整有效数|依赖未通过数|记录物理步|待处置数|
|---|---:|---:|---:|---:|---:|---:|---:|
|empty_reach|6|5|5|4|0|51217|0|
|virtual_approach|5|3|0|3|0|66980|0|
|dock|9|2|0|2|5|81690|0|
|side|4|3|3|0|4|26572|1|
|pass|7|0|0|0|9|68564|0|
|ordinary_probe|10|6|5|6|0|81298|0|
|empty_protected_advance|5|0|0|0|0|49324|0|
|locomotion|1|1|0|0|0|10024|0|
|workflow|0|0|0|0|1|0|0|

|实际ID|步数|原始有效|原阶段验收/完整回位|原motion_quality|最大深度L/R(cm)|手高跨度L/R(mm)|独立3D回位L/R(mm)|回位姿态L/R(°)|physical_error|technical_error|
|---|---:|---|---|---|---|---|---|---|---|---|
|ordinary_v10_empty_bent_walk_s7340|13215|True|False/False|False|8.255130/9.500790|15.035987/22.366165|0.045717/0.061511|0.001605/0.002264|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v10_surface_probe_s7340|11200|True|True/True|True|9.888989/11.873025|31.413914/37.532688|0.104335/0.170453|0.007709/0.008866|—|—|
|ordinary_v10_surface_probe_s7341|4394|True|False/False|False|6.786615/8.455509|33.617737/40.013313|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v11_empty_walk_blend1000_s7340|13393|True|False/False|False|8.255130/9.500790|15.035987/22.366165|0.045717/0.061511|0.001605/0.002264|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v13_empty_contact_pair_s7341|11200|True|True/True|True|9.759748/10.905206|14.964581/22.350073|0.000220/0.000445|0.000052/0.000040|—|—|
|ordinary_v14_normal_gait_sequence_s7350|10024|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|—|
|ordinary_v15_instant_surface_probe_s7341|11200|True|True/True|True|9.825855/11.607027|30.786396/35.409569|0.261985/0.301212|0.007815/0.010069|—|—|
|ordinary_v15_rgbd_normal_dock_s7351|4659|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v15_short_right_normal_pass_s7352|3387|True|False/False|False|-0.325680/-1.437789|301.881378/392.839539|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v16_rgbd_retracted_dock_s7351|15812|True|False/True|True|1.143432/12.367225|14.565229/26.403666|0.004062/0.004035|0.000432/0.000522|—|—|
|ordinary_v16_short_right_direct_pass_s7352|5468|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v17_empty_nearfield_advance_s7354|5663|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v17_rgbd_visual_heading_dock_s7351|6636|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|VISUAL_HEADING_ALIGNMENT_TIME_BUDGET|
|ordinary_v18_rgbd_visual_prealign_dock_s7351|5036|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v19_rgbd_dock_retracted_elbow_s7351|5904|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|VISION_LOST_BRAKED_NO_BLIND_FORWARD|
|ordinary_v1_empty_orientation_return_s7300|1|True|False/False|未记录（旧标准）|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|'OrdinarySkills' object has no attribute 'camera_config'|
|ordinary_v20_40cm_reference_empty_advance_s7356|5431|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v21_rgbd_stop_reacquire_dock_s7351|6824|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v22_rgbd_governed_raise_dock_s7351|14543|True|False/False|False|5.464661/8.463073|27.471901/45.553444|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v23_rgbd_visible_lateral_s7355|5520|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|NO_LEGAL_OR_VISIBLE_SIDE_CANDIDATE|
|ordinary_v24_rgbd_mask_island_lateral_s7355|8092|True|True/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|—|
|ordinary_v25_rgbd_lateral_s7356_mass100|6488|True|True/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|—|
|ordinary_v25_rgbd_lateral_s7357_mass097|6472|True|True/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|—|
|ordinary_v2_empty_encoderfix_s7300|9604|True|True/True|未记录（旧标准）|8.273637/9.477711|14.674187/113.425613|0.001607/0.001243|0.000124/0.000089|—|—|
|ordinary_v3_empty_coordinated_s7300|9604|True|True/True|True|8.274376/9.477937|17.444016/21.433235|0.006377/0.005934|0.000487/0.000233|—|—|
|ordinary_v3_empty_coordinated_s7301|9604|True|True/True|True|8.248055/9.413856|17.442822/21.444439|0.071215/0.136630|0.007501/0.008095|—|—|
|ordinary_v3_long_probe_s7300|9604|True|False/True|True|8.386141/10.261118|31.799675/36.310196|0.055472/0.125389|0.009339/0.009556|—|—|
|ordinary_v4_empty_bent_s7310|11204|True|True/True|True|9.714556/10.977048|14.710784/22.865654|0.282741/0.261333|0.011711/0.014078|—|—|
|ordinary_v4_long_probe_s7310|4067|True|False/False|False|5.544782/8.164752|11.895418/33.174156|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v4_long_probe_s7311|4287|True|False/False|False|8.827442/10.307831|50.163269/59.761406|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v4_short_probe_s7310|9604|True|True/True|True|9.850454/11.275589|25.164604/24.412514|0.238905/0.210774|0.010660/0.012436|—|—|
|ordinary_v4_virtual_dock_s7310|18400|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|FINITE_TASK_TIME_BUDGET|
|ordinary_v5_T1_long_center_s7320|11623|True|False/False|False|8.445430/10.282427|32.177925/35.791039|0.248212/0.354149|0.010919/0.015381|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v5_T2_long_side_controlled_s7320|11623|True|False/False|False|8.507359/10.430056|30.741573/30.098438|0.045835/0.055176|0.008089/0.007351|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v5_T3_short_center_s7320|11622|True|False/False|False|8.456016/9.782583|24.524689/24.755119|0.113551/0.136136|0.003537/0.004948|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v5_T4_short_side_controlled_s7320|11622|True|False/False|False|8.343124/9.684885|23.845314/22.655725|0.062200/0.064195|0.007875/0.007124|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v5_long_bent_governed_s7320|11200|True|True/True|True|9.948093/11.769331|30.575871/36.086918|0.000700/0.001408|0.000152/0.000217|—|—|
|ordinary_v5_virtual_framefix_s7320|4500|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|LEGAL_ODOMETRY_CORRIDOR_OR_HEADING_ESCAPE|
|ordinary_v6_rgbd_dock_yaw30_s7330|16144|True|False/True|True|-25.378579/-5.062813|10.954976/25.630592|0.713576/0.600502|0.039775/0.038619|—|—|
|ordinary_v6_virtual_yaw20_s7330|14672|True|False/True|True|-63.085202/-40.693406|11.982560/24.188042|0.195951/0.480088|0.041239/0.058618|—|—|
|ordinary_v6_virtual_yaw30_s7330|14684|True|False/True|True|-61.091506/-46.575307|11.828065/24.441124|0.244666/0.276625|0.043131/0.044269|—|—|
|ordinary_v7_empty_advance_pair_s7320|11622|True|False/False|False|8.306539/9.465837|17.513037/21.476746|0.199016/0.292665|0.009478/0.013068|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v8_long_bent_advance_s7340|13219|True|False/False|False|8.318794/10.234749|27.933002/34.402966|0.187445/0.274310|0.008886/0.011592|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v8_long_probe_s7340|11200|True|True/True|True|9.853655/11.755717|29.540539/35.701870|0.119336/0.137108|0.003453/0.004329|—|—|
|ordinary_v8_long_probe_s7341|4542|True|False/False|False|4.323846/7.710743|12.412429/48.887489|未观察到/截断|未观察到/截断|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|—|
|ordinary_v8_rgbd_dock_s7340|6132|True|False/False|False|未观察到/截断|未观察到/截断|未观察到/截断|未观察到/截断|—|LEGAL_ODOMETRY_CORRIDOR_OR_HEADING_ESCAPE|
|ordinary_v8_virtual_footyaw_s7340|14724|True|False/True|True|-62.077952/-47.032549|11.838198/25.095224|0.641454/0.716961|0.041599/0.043388|—|—|

`ordinary_v2_empty_encoderfix_s7300`属于旧验收标准的中间结果：原reach/full_return保留，但未记录motion_quality，不能称为运动质量通过。实测手高跨度L/R=14.674187/113.425613mm；V2右手约113mm的起伏仍是已观察问题。

能力边界：原始正常残差控制的完整回位已有实际证据，普通布料episode为['ordinary_v10_surface_probe_s7340', 'ordinary_v15_instant_surface_probe_s7341', 'ordinary_v3_long_probe_s7300', 'ordinary_v4_short_probe_s7310', 'ordinary_v5_long_bent_governed_s7320', 'ordinary_v8_long_probe_s7340']；它不等于普通探测深度验收或导航成功。RGBD dock成功=0，侧身成功=3，全身穿越成功=0；排队及未测任务不计成功。
近帘保护停止实际ID：['ordinary_v10_empty_bent_walk_s7340', 'ordinary_v10_surface_probe_s7341', 'ordinary_v11_empty_walk_blend1000_s7340', 'ordinary_v15_rgbd_normal_dock_s7351', 'ordinary_v15_short_right_normal_pass_s7352', 'ordinary_v16_short_right_direct_pass_s7352', 'ordinary_v17_empty_nearfield_advance_s7354', 'ordinary_v18_rgbd_visual_prealign_dock_s7351', 'ordinary_v20_40cm_reference_empty_advance_s7356', 'ordinary_v21_rgbd_stop_reacquire_dock_s7351', 'ordinary_v22_rgbd_governed_raise_dock_s7351', 'ordinary_v4_long_probe_s7310', 'ordinary_v4_long_probe_s7311', 'ordinary_v5_T1_long_center_s7320', 'ordinary_v5_T2_long_side_controlled_s7320', 'ordinary_v5_T3_short_center_s7320', 'ordinary_v5_T4_short_side_controlled_s7320', 'ordinary_v7_empty_advance_pair_s7320', 'ordinary_v8_long_bent_advance_s7340', 'ordinary_v8_long_probe_s7341']。V4 .405站位两次右手表面速度保护均在extend阶段触发，未完整回位；未降低保护阈值。停止前达到的深度不作为成功，未记录final_settle不补造回位误差。
最新登记V26的验证状态：ASSESS_PER_COMPONENT_AND_ACTUAL_ID; no blanket fixed claim。组件按全部已登记及实际ID、协议schema和字段分别选择；V5证据保留，后续heading任务不归为坐标修正。受控T1–T4全部版本的依赖见下，实际失败和未测任务均保留：

V5坐标修正实际状态：[{"id": "ordinary_v5_virtual_framefix_s7320", "status": "TASK_INCOMPLETE", "saved_result": true, "heading_rate_cap_rad_s": null, "motion_governor_scale_min": null, "physical_error": null, "technical_error": "LEGAL_ODOMETRY_CORRIDOR_OR_HEADING_ESCAPE", "requires_acceptance": [{"id": "ordinary_v4_empty_bent_s7310", "field": "reach"}], "matched_cloth_job_ids": null}]。参考速度调节探测实际状态：[{"id": "ordinary_v5_long_bent_governed_s7320", "status": "COMPLETED", "saved_result": true, "heading_rate_cap_rad_s": null, "motion_governor_scale_min": 1.0, "physical_error": null, "technical_error": null, "requires_acceptance": [{"id": "ordinary_v4_empty_bent_s7310", "field": "reach"}], "matched_cloth_job_ids": null}, {"id": "ordinary_v8_long_probe_s7340", "status": "COMPLETED", "saved_result": true, "heading_rate_cap_rad_s": null, "motion_governor_scale_min": 1.0, "physical_error": null, "technical_error": null, "requires_acceptance": [], "matched_cloth_job_ids": null}, {"id": "ordinary_v8_long_probe_s7341", "status": "PHYSICAL_PROTECTION_STOP", "saved_result": true, "heading_rate_cap_rad_s": null, "motion_governor_scale_min": 0.480383393566167, "physical_error": "HAND_SURFACE_NEARFIELD_SPEED_LIMIT", "technical_error": null, "requires_acceptance": [], "matched_cloth_job_ids": null}, {"id": "ordinary_v10_surface_probe_s7340", "status": "COMPLETED", "saved_result": true, "heading_rate_cap_rad_s": null, "motion_governor_scale_min": 1.0, "physical_error": null, "technical_error": null, "requires_acceptance": [], "matched_cloth_job_ids": null}, {"id": "ordinary_v10_surface_probe_s7341", "status": "PHYSICAL_PROTECTION_STOP", "saved_result": true, "heading_rate_cap_rad_s": null, "motion_governor_scale_min": 0.7293606668679322, "physical_error": "HAND_SURFACE_NEARFIELD_SPEED_LIMIT", "technical_error": null, "requires_acceptance": [], "matched_cloth_job_ids": null}, {"id": "ordinary_v15_instant_surface_probe_s7341", "status": "COMPLETED", "saved_result": true, "heading_rate_cap_rad_s": null, "motion_governor_scale_min": 1.0, "physical_error": null, "technical_error": null, "requires_acceptance": [], "matched_cloth_job_ids": null}]。

V6 heading单独测试：[{"id": "ordinary_v6_virtual_yaw20_s7330", "status": "TASK_INCOMPLETE", "saved_result": true, "heading_rate_cap_rad_s": 0.2, "motion_governor_scale_min": 1.0, "physical_error": null, "technical_error": null, "requires_acceptance": [], "matched_cloth_job_ids": null}, {"id": "ordinary_v6_virtual_yaw30_s7330", "status": "TASK_INCOMPLETE", "saved_result": true, "heading_rate_cap_rad_s": 0.3, "motion_governor_scale_min": 1.0, "physical_error": null, "technical_error": null, "requires_acceptance": [], "matched_cloth_job_ids": null}, {"id": "ordinary_v8_virtual_footyaw_s7340", "status": "TASK_INCOMPLETE", "saved_result": true, "heading_rate_cap_rad_s": 0.2, "motion_governor_scale_min": 1.0, "physical_error": null, "technical_error": null, "requires_acceptance": [], "matched_cloth_job_ids": null}]。依赖heading接近停止的dock任务：[{"id": "ordinary_v6_rgbd_dock_yaw30_s7330", "status": "TASK_INCOMPLETE", "saved_result": true, "heading_rate_cap_rad_s": 0.3, "motion_governor_scale_min": 1.0, "physical_error": null, "technical_error": null, "requires_acceptance": [{"id": "ordinary_v6_virtual_yaw30_s7330", "field": "approach_stop"}], "matched_cloth_job_ids": null}, {"id": "ordinary_v8_rgbd_dock_s7340", "status": "TASK_INCOMPLETE", "saved_result": true, "heading_rate_cap_rad_s": 0.2, "motion_governor_scale_min": null, "physical_error": null, "technical_error": "LEGAL_ODOMETRY_CORRIDOR_OR_HEADING_ESCAPE", "requires_acceptance": [{"id": "ordinary_v8_virtual_footyaw_s7340", "field": "approach_stop"}, {"id": "ordinary_v8_long_probe_s7340", "field": "ordinary_probe"}], "matched_cloth_job_ids": null}]。
V6的0.2/0.3rad/s上限位于所有者确认的原训练yaw范围[-1,1]内；本报告只读取协议及实际结果，不测试或修改控制器。尚未执行或仍在执行的heading/dock任务不计成功。

空场景protected-advance对照：[{"id": "ordinary_v7_empty_advance_pair_s7320", "status": "PHYSICAL_PROTECTION_STOP", "saved_result": true, "heading_rate_cap_rad_s": null, "motion_governor_scale_min": 1.0, "physical_error": "HAND_SURFACE_NEARFIELD_SPEED_LIMIT", "technical_error": null, "requires_acceptance": [{"id": "ordinary_v3_empty_coordinated_s7300", "field": "full_return"}], "matched_cloth_job_ids": ["ordinary_v5_T1_long_center_s7320", "ordinary_v5_T3_short_center_s7320"]}]。协议parent SHA及seed定位T1机器人初态、seed7320、参考程序及虚拟保护平面；实际执行源版本以attempt manifest为准。V9执行已包含航向里程计修复，因此不能作为与旧V5仅改变布料的严格配对因果实验。独立列为empty_protected_advance，不计为帘幕pass成功。未测结果不外推。

`ordinary_v10_surface_probe_s7340`：实际11200步，深度L/R=9.888989/11.873025cm，完整回位；手高跨度L/R=31.413914/37.532688mm，root XYZ跨度=[28.990209102630615, 8.455222472548485, 6.7909955978393555]mm。运动段governor最小/最大scale=1.0/1.0，小于1的记录数=0。

`ordinary_v15_instant_surface_probe_s7341`：实际11200步，深度L/R=9.825855/11.607027cm，完整回位；手高跨度L/R=30.786396/35.409569mm，root XYZ跨度=[26.628822088241577, 7.92619027197361, 6.802022457122803]mm。运动段governor最小/最大scale=1.0/1.0，小于1的记录数=0。

`ordinary_v4_short_probe_s7310`：实际9604步，深度L/R=9.850454/11.275589cm，完整回位；手高跨度L/R=25.164604/24.412514mm，root XYZ跨度=[18.568843603134155, 6.579998880624771, 5.021393299102783]mm。运动段governor最小/最大scale=1.0/1.0，小于1的记录数=0。

`ordinary_v5_long_bent_governed_s7320`：实际11200步，深度L/R=9.948093/11.769331cm，完整回位；手高跨度L/R=30.575871/36.086918mm，root XYZ跨度=[26.867061853408813, 7.843704894185066, 6.741583347320557]mm。运动段governor最小/最大scale=1.0/1.0，小于1的记录数=0。

本次结果支持弯臂参考工作空间与姿态协调；调节器未激活，不能归功于admittance或参考速度调节收益。单次完成不证明其他场景成功。

`ordinary_v5_virtual_framefix_s7320`：4500步，走廊/航向保护停止后中止；停止命令时odom航向=0.450739rad，approach命令最小/最大=[0.0020000000949949026, -0.012195865623652935, -0.10000000149011612]/[0.11999999731779099, 0.01889636553823948, 0.04343383014202118]。制动期间最大绝对命令=[0.11800000071525574, 0.0029877342749387026, 0.09800000488758087]，最终命令=[0.0, 0.0, 0.0]；末尾0.5秒root最大线速度=0.02186689476304155m/s，最大yaw rate=0.010438351891934872rad/s。有停止/制动记录，接近未成功；virtual任务不计RGBD结果。

`ordinary_v8_long_probe_s7340`：实际11200步，深度L/R=9.853655/11.755717cm，完整回位；手高跨度L/R=29.540539/35.701870mm，root XYZ跨度=[26.358038187026978, 8.151935413479805, 6.837248802185059]mm。运动段governor最小/最大scale=1.0/1.0，小于1的记录数=0。

- `ordinary_v4_T1_long_center_s7310` → `[{"id": "ordinary_v4_long_probe_s7310", "field": "full_return"}]`；实际保存结果=False。
- `ordinary_v4_T2_long_side_controlled_s7310` → `[{"id": "ordinary_v4_long_probe_s7310", "field": "full_return"}]`；实际保存结果=False。
- `ordinary_v4_T3_short_center_s7310` → `[{"id": "ordinary_v4_long_probe_s7310", "field": "full_return"}]`；实际保存结果=False。
- `ordinary_v4_T4_short_side_controlled_s7310` → `[{"id": "ordinary_v4_long_probe_s7310", "field": "full_return"}]`；实际保存结果=False。
- `ordinary_v4_T4_short_side_repeat_s7311` → `[{"id": "ordinary_v4_T4_short_side_controlled_s7310", "field": "passage"}]`；实际保存结果=False。
- `ordinary_v5_T1_long_center_s7320` → `[{"id": "ordinary_v3_long_probe_s7300", "field": "full_return"}]`；实际保存结果=True。
- `ordinary_v5_T2_long_side_controlled_s7320` → `[{"id": "ordinary_v3_long_probe_s7300", "field": "full_return"}]`；实际保存结果=True。
- `ordinary_v5_T3_short_center_s7320` → `[{"id": "ordinary_v3_long_probe_s7300", "field": "full_return"}]`；实际保存结果=True。
- `ordinary_v5_T4_short_side_controlled_s7320` → `[{"id": "ordinary_v3_long_probe_s7300", "field": "full_return"}]`；实际保存结果=True。
- `ordinary_v8_long_bent_advance_s7340` → `[{"id": "ordinary_v8_long_probe_s7340", "field": "ordinary_probe"}]`；实际保存结果=True。
- `ordinary_v10_long_bent_walk_s7340` → `[{"id": "ordinary_v10_empty_bent_walk_s7340", "field": "full_return"}, {"id": "ordinary_v10_surface_probe_s7340", "field": "ordinary_probe"}]`；实际保存结果=False。
- `ordinary_v11_long_walk_blend1000_s7340` → `[{"id": "ordinary_v11_empty_walk_blend1000_s7340", "field": "full_return"}, {"id": "ordinary_v10_surface_probe_s7340", "field": "ordinary_probe"}]`；实际保存结果=False。
- `ordinary_v15_short_right_normal_pass_s7352` → `[]`；实际保存结果=True。
- `ordinary_v16_short_right_direct_pass_s7352` → `[]`；实际保存结果=True。
- `ordinary_v17_short_nearfield_pass_s7354` → `[{"id": "ordinary_v17_empty_nearfield_advance_s7354", "field": "safe_advance"}]`；实际保存结果=False。
- `ordinary_v20_40cm_reference_short_pass_s7356` → `[{"id": "ordinary_v20_40cm_reference_empty_advance_s7356", "field": "safe_advance"}]`；实际保存结果=False。

原始证据有效不代表动作被验收。最大深度用实际手端X最大值相对记录初始帘平面独立计算（空场景为虚拟平面），不是形变后表面的穿透深度。物理错误与技术错误分别保留；首个1步失败的技术原因来自checkpoint，原始result空值另存JSON。
原始index逐块校验SHA256、样本数、step与200Hz时间连续性，并核对trace。1步技术失败保留为截断结果，其dt无相邻区间可检验，不补造前伸或回位。无summary时资源和训练更新证据缺失，不能解释为完整运行。
回位采用前伸前1秒基线与final_settle最后100个实际200Hz样本，位置以float64独立重算；手部索引由native_contract的body_names查找，姿态比较世界系和躯干系四元数平均姿态的测地角。毫米是保存仿真状态的计算单位，微小数值回位不代表硬件精度。
布料以14秒之前最近真实帧为基线，与extend/hold同时间戳的真实手端及原生手部凸包顶点比较。输出节点形变和离散最近距离；重力下垂、接触与身体运动不能只凭形变或距离区分。该距离不是连续表面间隙或接触认证。具体值、原生summary资源见JSON。
V67比较精确来源：standing_v67_nowall_bounded，实际queue_sources_v68 / protocol V11；与V2、V3是独立episode。RIGHT_HEIGHT_V67_V2_V3.png以真实t=14s对齐；PROBE_RETRACT_CURVES.png显示实际X/Z运动，截断处不填充未来。

持久审计：[V67审计](ORDINARY_SIM5090_V67_AUDIT.md)、[实际指标](ORDINARY_SIM5090_V67_METRICS.json)、[控制律验证](ORDINARY_SIM5090_V67_LAW_CHECK.json)。配置备份：[ordinary_skills_configs_v1](ordinary_skills_configs_v1)，含协议、T1–T4及短帘几何/质量配置；文件哈希清单见JSON。

![右手高度](ORDINARY_SKILL_FIGURES/RIGHT_HEIGHT_V67_V2_V3.png)
![探测撤回](ORDINARY_SKILL_FIGURES/PROBE_RETRACT_CURVES.png)

保留服务checkpoint状态；以下仅记录显式恢复命令，本分析器没有执行：

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python /home/ivy/curtein/round4070-g-5090/scripts/round4070_g/run_sim5090_ordinary_skills_queue.py --manifest /home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skill_queue_v26.json --recover
```

输入字段：ordinary_skill_result.json、summary.json、run_config.json、native_contract.json；proprio_200hz/index.json和其chunk的step/time/root/q/q_cmd/upper_ref/action；standing_trace的phase/tip/body_pos/body_quat；cloth_states的time/positions；ordinary_commands.json的rows/governor_scale/body_command/odometry及events。原始结果、旧报告及场景资产不改写。
