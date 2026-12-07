截至 2026-12-07 10:49:54 HKT，R5仍在真实执行，尚未完成最终选型。此文件为当前只读快照，不改写原始trial或冻结模型。

已处置141项，1,649,517原生物理步；状态{'COMPLETED': 116, 'TASK_INCOMPLETE': 17, 'PHYSICAL_PROTECTION_STOP': 8}。独立参考71条：36P/18B/17U。有效参考54个物理配置、43个外层统计家族。

长预算训练已完成两模型各5初始化，共3780次optimizer更新；冻结拟合数据为40条Train/Validation监督历史，不是40条独立测试。

当前已完成在线TCN 36次、R2-M 34次；共同已完成配对34个配置，其中Validation 9个。Test与Confirmation尚未打开，没有最终胜者。Train/Validation/Calibration在线结果不得合并解释为独立泛化性能。

TCN真实B中出现1次PASSABLE并触发ACTUAL_PENETRATION；另1次接触前对齐超时无决定。R2-M当前未见误放行或误拒绝；其有效B数量与TCN不同，不能比较不匹配总体率选胜者，也不能据此认证误放行率低于5%。正确分类还不等于完整撤回/通行成功。

局部技术阻塞：S4/S5受控模式外包络未决、RGB-D模式完整回位不达标，均已达到本地重复故障熔断；S7受控视觉平面失败、RGB-D路段超时已熔断。S3受控回位及S8受控对齐也有本地熔断。其他合法任务继续。最终九类共同评价需要修复这些分支，服务不会自行修复控制和视觉源码。尚未启动S7模型在线运行，S5 R2-M亦未执行。

实际后台：coordinator 538797，worker 1216341，expa_r5_calibration_S9_Causal_TCN_14e2dbb61648806db70d，最新物理步8600；检查期间从5600增至7000，非只读服务空转。无GPU/RAM/磁盘全局停止。

当前视频索引：[VIDEO_INDEX.md](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/VIDEO_INDEX.md)。该索引主要仍为独立参考回放；尚不能称已交付完整两模型并排对照。
