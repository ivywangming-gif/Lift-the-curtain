# 共同真实历史前缀结果

当前独立物理配置 P=4、B=1。使用冻结 checkpoint、原 Train 归一化和严格截断前缀；没有重新训练或打开 Test/Confirmation/Calibration。

CSV 的 checkpoint evaluations 包含五个模型初始化，不能视为独立物理试验。0.5 阈值仅用于离线分类诊断，不是提前放行策略。各时间点均提供实际可评价 episode 和配置数，不补造截断后的历史。

包含的在线B历史仅限独立参考标签已建立、实际回位通过的记录。其长度由当时R2早停产生，明确标为model_conditioned_history_length；所有冻结模型共享同一截断前缀，不补造最大预算数据，不进入新训练cohort。

当前支持不足以比较正式误放行风险、双手增益、记忆增益或预测辅助损失增益，也不足以筛选正式胜者。真实在线停止、撤回与通过结果应读取 ONLINE_TRIALS.csv。
