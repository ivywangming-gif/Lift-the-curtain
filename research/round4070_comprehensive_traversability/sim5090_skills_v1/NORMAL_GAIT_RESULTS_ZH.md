# 专项步态真实结果

后台状态：PILOT_AND_EVALUATIONS_ENDED_REVIEW_ACTUAL_CAPABILITY；当前任务：None。
训练reward/checkpoint不等于能力。原FALCON仍为首选，微调方案只作独立评价。

|实际任务|状态|更新|transitions|物理步|保护次数|空场能力筛查|
|---|---|---:|---:|---:|---:|---|
|gait_v1_original_baseline_s7360|TECHNICAL_STOP|0|1130|4522|1|False|
|gait_v1_original_pilot8|COMPLETED|8|16384|8192|0|False|
|gait_v1_pilot8_evaluation_s7360|TECHNICAL_STOP|0|1107|4431|1|False|
|gait_v1_pilot8_mass097_s7362|TECHNICAL_STOP|0|1106|4428|1|False|
|gait_v2_original_mass097_s7362|TECHNICAL_STOP|0|1112|4452|1|False|
|gait_v2_continue32|INTERRUPTED_SAFETY_REPAIR|20|40960|20480|0|False|
|gait_v3_guarded32_s7364|COMPLETED|32|8192|32758|7|False|
|gait_v3_guarded40_nominal_s7360|TECHNICAL_STOP|0|1135|4543|1|False|
|gait_v3_guarded40_mass097_s7362|TECHNICAL_STOP|0|1115|4462|1|False|

空场筛查不能认证帘幕通行。不同质量/惯量初值为独立物理评价；未运行不补造。详细位移、停止及原始结果SHA见JSON。
V1短训练及V2中断续训没有启用附加虚拟近场手部表面门禁；电机/碰撞/稳定保护仍在。V3已将同一门禁纳入训练，旧数据保留且不作能力通过证据。
暂未证明微调全面优于原FALCON，不恢复正式通行性监督采集。
