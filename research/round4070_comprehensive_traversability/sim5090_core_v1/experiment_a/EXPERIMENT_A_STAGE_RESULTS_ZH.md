# Experiment A 实际阶段报告

快照时间：2026-12-03T12:11:07.550981+00:00。协议：`CORE_V4_DOCK_40_Q06_HOLD80_EXPA1R5`。这是开发阶段状态，Experiment A 尚未完成。

当前新版已启动 26 条 Native 物理任务，其中 25 条已结束；有物理步记录 26 条。旧版初始化/视觉/程序故障另行保留，未合并为新版成功。
独立有效参考：P=4 个物理配置，B=2 个物理配置。不同方法、不同初始化及匹配墙距不冒充独立外层家族。

|场景|方法|独立标签|实际决定|探测起算决定时间(s)|执行状态|
|---|---|---|---|---:|---|
|S6|R2|B|BLOCKED|1.600|DECISION_COMPLETE_AND_RETRACTED|
|S1|R2|P|PASSABLE|5.555|DIRECT_PASSAGE_COMPLETE|
|S2|R2|P|PASSABLE|5.495|DIRECT_PASSAGE_COMPLETE|
|S3|R2|U|BLOCKED|1.250|DECISION_COMPLETE_AND_RETRACTED|
|S4|R2|U|BLOCKED|1.050|DECISION_COMPLETE_AND_RETRACTED|
|S5|R2|B|BLOCKED|1.300|INCOMPLETE_OR_TECHNICAL_STOP|
|S9|R2|P|PASSABLE|5.775|DIRECT_PASSAGE_COMPLETE|
|S7|R2|U|无终局决定||INCOMPLETE_OR_TECHNICAL_STOP|
|S8|R2|P|PASSABLE|5.975|DIRECT_PASSAGE_COMPLETE|

普通帘及重帘的 P 参考要求：原帘宽内全身通过、实际脱离布料、目标到达；在线 P 的动作由算法输出驱动。B 参考要求独立通道覆盖、有效物理交互、无技术/保护失败及有效回位；不能从模型 BLOCKED 输出反推 B。

初始裸墙参考的实际回位误差约 7.5/4.7cm，身体 XY 范围约 12.3/17.6cm，未通过原验收。初始 2/4/6cm 全预算参考触发 OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN，原记录保留 U，没有删除保护或用模型输出替代真值。后续独立参考如成立，只绑定相同物理配置，不改写原始失败状态。

PVC 和网状初始参考已实际启动，但近场 RGB-D 平面拟合失败。缺少平面属于该场景的前置条件失败，尚未启动的相同依赖任务保留 ID 并记为 CANCELLED_BEFORE_NATIVE；不计为 Native 实验，不再阻止其他材料。零物理步、导入和资源故障仍保留全局熔断。

针对负例参考，追加统一模型无关的 1s 前伸上界接触验证，保留原 HOLD、完整撤回和所有物理保护；同时包含无墙对照和裸墙/2/4/6cm。短参考历史不混入共同全预算训练队列，正式在线方法仍克隆原完整预算。是否获得 B 由独立几何、真实交互和有效回位审核决定，不由任务名称或已训练模型决定。

独立参考审计新增 EXPA_CLOTH_FACE_PROXIMITY_V1：原粗网格节点近手判据会漏掉三角面内的近邻点。新版使用同一物理步的真实三角面可行点到原生手部局部 AABB 的欧氏距离，仍为原 5mm 上限；安静基线、至少1cm形变、原始回位和通道覆盖检查全部保留。4/6cm 的有界独立参考通过；原节点版 U 证据已经归档。它是保守手部包络的布料交互代理，不能宣称原生接触回调或直接手墙接触，也不能单独证明6cm墙约束已可观测。两个墙距仍属于同一个外层物理家族。

PVC/网状背景与地面混入掩码的问题采用独立版本的机载深度共识拟合修正，只使用 RGB-D 和合法 FK；六个保存帧的原拟合0/6、新拟合6/6只是离线先验检查。新 Native 任务以 rgbd_consensus_v1 单独登记，是否有效以原始物理结果为准。S9 原生 USD 有动态0.2kg滑块、Y轴±0.3m行程及真实布料连接，但未显式设置非零摩擦或驱动阻尼；目前只覆盖惯性滑轨代理，尚不能代表经阻力标定的真实滑轨。

新网状独立参考已实际完成全身通过、脱离及目标到达，建立 P。PVC 独立参考已越过条片并向目标前进，但35s通行路段预算耗尽时合法里程计距目标仍约0.49m，因此保持U。另一次PVC在线运行在接触前对齐超时，没有终局判断。两种失败分开保存，不将参考动作完成或局部通过冒充完整P。仅针对前者登记一个新ID，将通行路段上界由35s改为50s；原任务默认35s、探测预算、速度和全部保护保持不变。它不修复对齐超时，也不会重复该失败在线任务。

初始化共同问题已通过新受控起点、真实局部 RGB-D 平面及合法里程计对齐修复。旧缺失宽度的视频格式错误已修复；失败渲染和首个编码片段保留。控制器、FALCON 和运动保护上限没有为获得成功而放宽。

共同历史已实际读取冻结模型逐前缀评价；使用原 Train 归一化。可加入独立B标签成立且完整撤回的在线历史，但明确标注其长度由当时R2停止策略决定：所有模型共享同一真实截断前缀，不补造全预算历史，不进入新训练cohort。模型跨协议迁移结果只作开发诊断。若 P/B、独立 Train/Validation 家族不足，不启动该协议的正式排名；没有以新训练次数代替机制证据。R2-P/R2 原保存训练有联合分类与动作响应损失，当前没有把离线前缀评价说成重新训练。

滚动依赖：完成九家族初始面板；独立有界参考验证；精确匹配配置上的完整方法面板；Train 无接触响应对照及独立外层物理家族。有 P 参考时先比较错误拒绝及实际 P 执行，B 缺失不阻止这一独立任务；只有独立 Train/Validation 双类支持满足条件才启动五初始化探索性联合训练。Calibration、双向早停、R3 价值训练及共同独立 Test/Confirmation 尚未完成，不宣称风险保证或最佳方法。

视频（真实同一步机器人及布料状态重渲染，无新物理、无补帧，保存的在线因果预测；事后标签仅在结果卡显示）：
- [01_online_actual_P_and_B_development_r2_audited_controlled_reference_v1.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/videos/01_online_actual_P_and_B_development_r2_audited_controlled_reference_v1.mp4)；SHA256 `128e59acb8c3f3e5706d6b19bf334f5d3f06bee4fdf215a4baaf6dc89f836d7c`。
- [02_independent_cloth_direct3m_reference.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/videos/02_independent_cloth_direct3m_reference.mp4)；SHA256 `a244d92490f8932a7a7e3944ac6765c82ebf7418365fbdd0939ba3601130893f`。

视频索引：[VIDEO_INDEX.md](VIDEO_INDEX.md)。真实逐任务表：[ONLINE_TRIALS.csv](ONLINE_TRIALS.csv)。九场景：[SCENE_COVERAGE.csv](SCENE_COVERAGE.csv)。原56场景状态：[SCENE56_EXPERIMENT_A_STATUS.csv](SCENE56_EXPERIMENT_A_STATUS.csv)。曲线：[FIGURES/](FIGURES/)。

当前实际服务 `sim5090-experiment-a-rolling-v2.service`：
```text
MainPID=1171703
ActiveState=active
SubState=running
```
当前 worker 任务：`ordinary_core_v4_expa1r5_S7_rgbd_consensus_v1_route50s_v1_q06_h80_BI_E_PVC_INDEPENDENT_PROXY_d040__c5380789dce7d0c1`；已记录物理步：4000。

查询与续跑（仍在运行时不重复启动）：
```bash
systemctl --user status sim5090-experiment-a-rolling-v2.service
journalctl --user -u sim5090-experiment-a-rolling-v2.service -n 60 --no-pager
# 服务已结束且共同技术故障已处置时，以下入口跳过所有已处置任务；不重写旧试验
cd /home/ivy/curtein/round4070-g-5090
systemd-run --user --collect --unit=sim5090-experiment-a-next --property=WorkingDirectory=/home/ivy/curtein/round4070-g-5090 /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/supervise_sim5090_experiment_a.py
```

本次快照源哈希与资源证据：[快照](snapshots/stage_2026-12-03T121107.550981_0000.json)。原始 trial、模型、暂停证据及账本保留。本地 scoped commit，不 push。
