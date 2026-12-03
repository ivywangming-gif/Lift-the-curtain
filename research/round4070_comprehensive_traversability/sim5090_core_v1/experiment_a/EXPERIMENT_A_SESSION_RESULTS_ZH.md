# Experiment A 本轮实际结果与接续状态

生成时间：2026-12-03T12:11:57.124960+00:00。本报告为真实开发阶段结果，完整Experiment A仍在执行。

本协议已实际启动26条Native任务；九个家族均已发生真实物理步进。独立参考为P=4配置（普通帘、重帘、网状代理、惯性滑轨代理），B=2配置（4/6cm匹配墙距，共用同一外层家族）。裸墙、2cm墙、PVC参考仍为U。

|条件|R2终局决定|探测后决定时间|实际执行|
|---|---|---:|---|
|S6 / B|BLOCKED|1.600s|DECISION_COMPLETE_AND_RETRACTED|
|S1 / P|PASSABLE|5.555s|DIRECT_PASSAGE_COMPLETE|
|S2 / P|PASSABLE|5.495s|DIRECT_PASSAGE_COMPLETE|
|S3 / U|BLOCKED|1.250s|DECISION_COMPLETE_AND_RETRACTED|
|S4 / U|BLOCKED|1.050s|DECISION_COMPLETE_AND_RETRACTED|
|S5 / B|BLOCKED|1.300s|INCOMPLETE_OR_TECHNICAL_STOP|
|S9 / P|PASSABLE|5.775s|DIRECT_PASSAGE_COMPLETE|
|S7 / U|无决定|—|CORE_PRECONTACT_ALIGNMENT_TASK_TIMEOUT|
|S8 / P|PASSABLE|5.975s|DIRECT_PASSAGE_COMPLETE|

4cm墙独立参考有效，不代表其R2撤回有效：R2提前拒绝后仍发生几何保护，属于分类正确、执行失败。6cm墙R2在1.600s提前拒绝并完整撤回；普通帘、重帘、网状及滑轨R2均在全预算末端放行并实际完成直接通行。这些不是A2提前放行结果。

墙体B标签由独立墙体覆盖、安静基线、实际布料形变、同一步三角面近手代理及有效回位组成。它不表示直接手墙接触，不能单独证明6cm墙的刚性约束何时可观察。保留旧节点近邻版U审计及所有全预算失败。

PVC的新RGB-D平面提取已经实际生效。参考运行完成探测后真实穿过条片，随后35s路段预算耗尽，尚未到达目标，因此U保留；一次R2运行则接触前对齐超时。正在执行的新参考只把通行路段上界改为50s，其他任务保留35s默认。对齐失败不会因为延长通行时限而被当成已修复。

冻结55个checkpoint已经做真实共同历史前缀诊断：当前4个P历史与1个B历史不足以确认结构优势。单帧MLP及最佳单手模型在该B前缀也全部判对；短历史MLP5个初始化误放行，TCN1个初始化误放行。详见INTERIM_METHOD_SCREENING_ZH.md和真实错误CSV；这些离线输出不冒充在线已执行动作。

尚未完成：完整共同方法在线面板、新协议独立Train/Validation双类训练、A2双向校准停止、R3价值学习、正式共同Test/Confirmation、可靠Pareto方法选择和多家族机制确认。现阶段不宣布最佳模型，不宣称误放行风险保证。

后台当前实际状态：
```json
{
  "utc": "2026-12-03T12:11:57.115339+00:00",
  "services": {
    "sim5090-experiment-a-rolling-v2.service": "MainPID=1171703\nActiveState=active\nSubState=running",
    "sim5090-experiment-a-continuous-v3.service": "MainPID=1173979\nActiveState=active\nSubState=running"
  },
  "actual_worker": {
    "status": "RUNNING",
    "current_job": "ordinary_core_v4_expa1r5_S7_rgbd_consensus_v1_route50s_v1_q06_h80_BI_E_PVC_INDEPENDENT_PROXY_d040__c5380789dce7d0c1",
    "worker_pid": 1171928,
    "runner_pid": 1171823,
    "native_physics_steps": 5800,
    "native_invocations_used": 395
  },
  "current_native_worker_kept_running": true,
  "next_executor_waits_for_completed_worker_and_coordinator_lock": true,
  "waiting_executor_does_not_launch_second_Kit": true,
  "source_commit": "1e6145ab2ded1ddb41f17ea43f7201590c347fed",
  "research_complete": false
}
```

接续执行器等待当前实际worker自然结束；它取得相同coordinator锁后再启动后续任务。保留单Kit锁、物理保护、资源上限、任务超时和有限同故障熔断。当前新增任务名长度修复发生在启动前，未把登记错误算成物理实验。

视频：[在线P/B合集及独立参考索引](VIDEO_INDEX.md)；均已验证1920×1080、完整解码、零黑帧、原始10Hz、无补帧。第一条90.3s合集包含普通帘/重帘算法放行及6cm算法拒绝；第二条38.2s为无模型的独立通行参考。原U注释视频仍保留，新版只更新事后独立参考卡，不改变动作或概率。

数据：[全部真实在线记录](ONLINE_TRIALS.csv)、[九家族覆盖](SCENE_COVERAGE.csv)、[方法指标](METHOD_METRICS.csv)、[原56场景状态](SCENE56_EXPERIMENT_A_STATUS.csv)、[实际因果判断截止曲线](FIGURES/ONLINE_COMMITTED_DECISIONS_AND_FAILURES.png)、[原始反馈图](FIGURES/)。

所有原始trial、失败记录、冻结FALCON和旧模型保留；新增原始数据及MP4不提交Git。本地scoped commit，不push。
