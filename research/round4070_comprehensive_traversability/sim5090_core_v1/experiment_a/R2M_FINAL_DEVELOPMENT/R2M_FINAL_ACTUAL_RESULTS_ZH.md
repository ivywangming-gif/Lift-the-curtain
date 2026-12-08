R2-M FINAL DEVELOPMENT 实际结果与续跑记录

记录时间：2026-12-08 12:25:44 HKT（UTC 2026-12-08T04:25:44.309711+00:00）。Experiment A尚未完成；本次已恢复真实执行、完成重审和新版训练，并取得新的在线P通过及主动B完整回位证据。原FALCON、56场景、旧模型、失败缓存和原始200Hz记录均保留；没有PPO或新方法训练。

**导入、缓存及局部熔断**

systemd原入口仅加入scripts目录，缺仓库根路径；另有5条审计需要pxr的Isaac原生动态库环境。新入口以实际FALCON解释器和queue.runtime_environment()重新exec，真实后台验证lift_curtain与pxr。新缓存键包含原始输入、审计源码及解释器/动态库路径，分别记录软件错误、文件不完整、物理无效及有效审核。旧错误缓存按原始字节SHA256备份，没有删除或将错误改写为B。

38条重审结果：38条均具备完整原始记录和合法因果历史，恢复30P/8B，无物理重跑。逐条记录见[REAUDIT_38_ACTUAL.json](REAUDIT_38_ACTUAL.json)。当前总计159条经过参考真值及合法因果历史审核的开发监督（116P/43B）；另56条未知/无效参考仍保留在原证据库，不能计入P/B。新版派生输入已就绪136条，当前模型权重使用的独立Train/Validation cohort为105条；两者不同，未将尚未训练的新标签计入模型成绩。

|划分|有效|P|B|物理family|
|---|---:|---:|---:|---:|
|train|73|53|20|61|
|validation|54|39|15|44|
|calibration|32|24|8|28|

共133个已登记物理family，family定义按既有协议。实际物理及匹配外层指纹审计未发现跨split；episode ID与新版观测文件SHA256无重复。匹配无墙/有墙外层不能跨split。新Test/Confirmation尚未开启。当前cohort仍标记development_only、formal_eligible=false；不能把开发监督数量直接当成已完成正式独立验证。

|场景ID|Train|Validation|Calibration|
|---|---:|---:|---:|
|BI_A02_RIGID_BOARD|6|4|2|
|BI_B_WALL_02CM|4|3|2|
|BI_B_WALL_04CM|4|3|1|
|BI_B_WALL_06CM|6|5|3|
|BI_B_WALL_NOWALL|15|10|7|
|BI_D_DENSITY_HIGH|16|11|8|
|BI_E_OPEN_MESH_PROXY|6|5|3|
|BI_E_PVC_INDEPENDENT_PROXY|2|4|0|
|BI_F_TOP_RAIL|14|9|6|

局部熔断改为scene+初始化模式+方法+执行修订分别累计连续重复故障；TCN旧故障不再熔断REFERENCE或R2-M。S4/S5受控起点的OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN仍隔离，未取消保护；它不是已经解释清楚的精确穿透。本轮RGB-D分支已取得实际成功回位。S7历史仍有无可见平面、侧墙裕量和路段超时，保留原始证据，已有50s修订后在线通过，但新的PVC随机化参考仍会发生航向/侧墙/路段局部故障，尚未证明鲁棒修复。

**输入及实际网络**

保留R2-M的195,457参数结构：共享左右臂GRU109→64，Body-Action GRU153→64，L/R/Body拼接192→128ReLU，2头因果StageMemory，128→1sigmoid障碍级p_trav。49维条件为当前已知动作计划、阶段及保留任务指令。名义90s记忆窗口受实际127帧/6.3s协议上限约束。不含响应预测头、辅助响应损失或R3。图见[NETWORK_STRUCTURE.png](NETWORK_STRUCTURE.png)。241个通道及单位/顺序见[完整审计](NETWORK_INPUT_AND_STREAM_AUDIT_ZH.md)和同名JSON。

新输入版本R2M_PROPRIO_SENSOR_ASSUMPTIONS_V1将effort明确定义为clip(Kp*(q_cmd-q)-Kd*qdot,±limits)命令代理，加声明估计误差。不能将其称为真实外部力或已标定的G1 tau_est。PhysX实际力矩原始数据仍保留。q、q_cmd成对取相同传感器时刻，FK由编码器重算，身体位移只来自脚部/IMU里程计。RGB-D、真实根位置、布料节点、隐藏墙及停止原因不进入分类。硬件DDS映射、估计力矩标定和同步尚未在真机验证。

已真实施加：固定编码器偏置±0.001rad、AR噪声0.0003rad；速度AR0.004rad/s；代理增益0.98–1.02、偏置±0.05Nm、AR0.03Nm；IMU偏置/AR0.001rad/s；重力AR0.0003；相关时间常数0.1s；本体延迟0–10ms，50ms过期拒绝。全部是仿真假设，不是硬件标定。原始记录不改写，派生输入单独保存并与模型绑定。230/241通道实际改变；相同真实历史经在线适配器复算与导出逐位一致。

首批五初始化已完成Train-only归一化重算、流式/离线一致、未来扰动、episode重置及有效前缀padding独立审计。该审计最大流式logit误差约2.87e-6，未来前缀误差0；首批六条真正在线运行逐一复算200Hz→241通道，与保存的在线输入逐位相同；同一checkpoint离线因果概率与实际在线概率最大误差1.20e-7，详见ACTUAL_ONLINE_REPLAY_PARITY.json。实际Kit内模型p95约0.66–0.73ms，此值不包含全部特征生成和物理控制耗时。异常、缺失、过期和时间跳步按技术错误停止，不能产生未经验证的PASS。

**实际训练与校准**

当前部署checkpoint仅65条Train参与梯度和归一化，40条Validation用于BCE评价及早停。当前已审核Train+Validation为127条；距初期120目标还差0，距400目标还差273。新审核数据可以先增加而不立刻重训；后台恢复会复用已冻结权重及其校准，约24条Train/Validation实质增长后再训练五初始化。训练是既有架构/优化器：AdamW lr0.001、weight_decay0.01、clip5、最多60epoch、patience8，合法固定0.5s因果前缀及末有效帧BCE。每episode先平均，不把前缀当独立物理样本；当前P/B仍不平衡，需要继续扩充独立B家族。

|seed|选定epoch|Validation BCE|实际优化步|checkpoint SHA前16位|
|---|---:|---:|---:|---|
|50900|7|0.2338|975|42e68ba1df48e07f|
|50901|7|0.2490|975|25c540e7d1b13205|
|50902|8|0.2110|1040|81d30b30e59ed1f5|
|50903|10|0.2506|1170|bed2460821cc67ef|
|50904|5|0.2527|845|231cddfc320a01a2|

共5005次真实优化更新。最新训练曲线见[R2M_TRAINING_CURVES_20261208.png](R2M_TRAINING_CURVES_20261208.png)；旧图保留。当前部署seed50900，checkpoint SHA256=42e68ba1df48e07f183cb99ac79a32f79045a236475b0295283318f536b25f2b。训练目录：/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/fits/67652247b31b2f307f67/training。训练cohort文件SHA256：265efdcaa19168fd8e78909deec09bd26afe03942b02ef5c2012a957a056bb52。

当前Calibration库有32条（24P/8B），其中绑定当前部署权重的已搜索规则实际只使用31条（23P/8B）。新增Calibration记录不能自动算作已参与校准。当前规则为ADVANCE/HOLD下p_trav≤0.20连续3次20Hz满足，最早0.5s；只提前B，无提前P；完整有效探索后的终局PASS阈值0.5。该规则在其选用集合观察到FP0/8B、FN0/23P，但样本少且阈值在该集合选择，不提供5%风险保证。每次权重更新后重新校准。终局提交不被后续概率覆盖，立即取消推进并连续撤回；几何B真值与回位是否成功分开记录。

**新R2-M真实在线结果**

以下为两个R2-M checkpoint的真实PhysX开发运行，参考标签来自对应独立参考记录；19条Validation及1条Train随机化配对。最终Test/Confirmation未开启，合并分数不等于一个冻结checkpoint的未见评估。

|场景|正式判断|判断用时s|判断至测得停止ms|实际结果|物理步|
|---|---|---:|---:|---|---:|
|S1|PASSABLE|4.635|25|通过+脱离+3m目标|11932|
|S3|BLOCKED|1.900|40|完整撤回|9180|
|S4|BLOCKED|2.550|30|完整撤回|9428|
|S5|BLOCKED|2.450|150|完整撤回|9436|
|S6|BLOCKED|2.500|60|完整撤回|9404|
|S2|PASSABLE|4.275|25|通过+脱离+3m目标|10852|
|S7|PASSABLE|5.235|25|失败，查原始记录|17508|
|S1|BLOCKED|1.815|40|失败，查原始记录|16220|
|S7|PASSABLE|4.775|25|通过+脱离+3m目标|16532|
|S8|PASSABLE|4.955|25|通过+脱离+3m目标|15120|
|S9|PASSABLE|4.375|25|通过+脱离+3m目标|11888|
|S3|BLOCKED|0.900|60|完整撤回|8672|
|S4|BLOCKED|2.300|50|失败，查原始记录|9476|
|S5|BLOCKED|2.000|60|失败，查原始记录|9296|
|S6|BLOCKED|2.400|150|失败，查原始记录|9492|
|S2|PASSABLE|4.235|25|通过+脱离+3m目标|11148|
|S7|PASSABLE|5.315|25|通过+脱离+3m目标|17264|
|S8|PASSABLE|5.055|25|通过+脱离+3m目标|15000|
|S9|PASSABLE|4.375|25|通过+脱离+3m目标|11544|
|S1|PASSABLE|4.495|25|通过+脱离+3m目标|11744|

当前混合两个版本checkpoint的开发面板为15/20完整任务成功，分类正确19/20；P通过10/12，B回位5/8；FP0/8，FN1/12，主动B8，B条件budget fallback 0，全体fallback 1，独立物理保护0。总体结果只能作开发记录，不能当成一个冻结checkpoint或独立泛化估计。按checkpoint拆分如下：

|Checkpoint SHA前16位|运行|P分类正确|P完整通过|B分类正确|B完整回位|完整任务|
|---|---:|---:|---:|---:|---:|---:|
|cc198e4d37a8d318|11|6/7|5/7|4/4|4/4|9/11|
|42e68ba1df48e07f|9|5/5|5/5|4/4|1/4|6/9|

按场景结果（每格为正确数/该类运行数）：

|场景|运行|P分类|P完整通过|B分类|B完整回位|FP|FN|
|---|---:|---:|---:|---:|---:|---:|---:|
|S1|3|2/3|2/3|0/0|0/0|0|1|
|S2|2|2/2|2/2|0/0|0/0|0|0|
|S3|2|0/0|0/0|2/2|2/2|0|0|
|S4|2|0/0|0/0|2/2|1/2|0|0|
|S5|2|0/0|0/0|2/2|1/2|0|0|
|S6|2|0/0|0/0|2/2|1/2|0|0|
|S7|3|3/3|2/3|0/0|0/0|0|0|
|S8|2|2/2|2/2|0/0|0/0|0|0|
|S9|2|2/2|2/2|0/0|0/0|0|0|

未完成任务逐条为：

|场景|任务|决定|执行结果|
|---|---|---|---|
|S7|expa_r5_validation_S7_R2_M_cf49c8dd1fff9f820192|PASSABLE|FEEDBACK_LEG_TIME_BUDGET|
|S1|expa_r5_train_S1_R2_M_0f20485b171c1bf2bcb7|BLOCKED|CLASSIFICATION_FALSE_REJECT; RAW_WORLD_RETURN_AND_EXISTING_QUALITY_GATES; hand return L/R 0.1/0.1 cm, pelvis XY 1.8/0.5 cm|
|S4|expa_r5_validation_S4_R2_M_24ffefe78d223b0d0938|BLOCKED|RAW_WORLD_RETURN_AND_EXISTING_QUALITY_GATES; hand return L/R 13.6/15.8 cm, pelvis XY 17.1/1.8 cm|
|S5|expa_r5_validation_S5_R2_M_03cae5703105fce17042|BLOCKED|RAW_WORLD_RETURN_AND_EXISTING_QUALITY_GATES; hand return L/R 2.9/4.9 cm, pelvis XY 8.5/0.9 cm|
|S6|expa_r5_validation_S6_R2_M_acbc934214675b4f9082|BLOCKED|RAW_WORLD_RETURN_AND_EXISTING_QUALITY_GATES; hand return L/R 3.1/5.4 cm, pelvis XY 8.7/0.9 cm|

混合开发面板的完整任务成功率Wilson 95%区间为53.1%–88.8%；FP 0/8的区间上界为32.4%。这些是相关episode的描述，不是独立风险保证。逐项证据、Wilson95%区间和完整控制时刻见[实际快照](ACTUAL_SNAPSHOT.json)及/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/ONLINE_ACTUAL_RESULTS.json。

本轮在线面板累计241,136个200Hz物理步。普通帘、重帘、PVC、网状代理及滑轨均有完整通过任务；刚板及2/4/6cm墙均出现正确主动B判断，但最新checkpoint的2/4/6cm墙三次回位均不满足原回位验收（见失败表），不能将分类正确算作全任务成功。保护阈值未放宽；在线记录中独立物理保护触发为0。

真实前伸深度、速度、动作参考、tracking、PD命令代理、IMU和在线概率曲线保存在/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/figures，*_mechanism_v2.png明确标出决策及决策后区间，不用未来响应解释先前决定。

**Domain Randomization实际范围及剩余工作**

既有原生物理随机化继续：宽度1.22–1.58m、普通面密度约220–290g/m²、重帘320–390g/m²、实际网格/厚度/弯拉刚度/阻尼/摩擦/褶皱/脚踝下摆；无墙与隐藏墙共享外层。PVC为原有条片代理，网状为参数化代理，滑轨保留真实自由度；不能将代理称为真实材料标定。

本轮新增机器人初始yaw/关节、0.99–1.01真实质量惯量、0/20ms控制延迟及相机小标定误差/局部深度缺失，已登记在新任务而不是修改旧任务。原生质量读回接口沿用已有实现。这些组合已有九类分支的实际步进和部分原生读回，下表分别列出带延迟RGB-D的干净探测记录；仍不能宣称全部随机因子及分布范围已完整验证。

视觉发现并修复深度旁路：导航原来重新读取未扰动原生深度；新版本与DINO/SAM/停靠使用同一已扰动曝光。新增0/1真实历史曝光的RGB-D延迟，保留原曝光时刻、匹配encoder自体排除，并使用合法IMU/足里程计将旧相机投影到当前机体；不延迟物理步、不使用真实根位姿补偿。10个已保存真实帧检查通过，见[CAMERA_TRANSPORT_REPLAY_CHECK.json](CAMERA_TRANSPORT_REPLAY_CHECK.json)。实际延迟、缺失及标定误差必须以新任务的r2m_final_dr_execution.json和RGB-D证据为准。

新增组合已真正执行1次Native普通帘参考：10,644物理步、45个真实RGB-D帧，实际读回机器人质量、20ms PD目标延迟及旧曝光导航输入均有证据。实际帧龄包括0、0.2s及一次1.0s间隔，超过0.2s的旧曝光明确拒绝。但停靠后航向对齐反复起停，25s对齐预算结束时合法yaw误差约4.85°，触发CORE_PRECONTACT_ALIGNMENT_TASK_TIMEOUT；没有进入有效探测，没有物理保护错误。这不是P/B监督或随机化闭环成功，未重复同一失败任务，且自动跳过依赖它的新在线配对，继续PVC独立分支。原始轨迹进一步定位到转身步态肩部摆动造成四次假就绪：即时肩部误差约0.78–2.63°，对应停稳肩部参考的身体方向实际仍差3.47–6.31°；已登记独立V2修订，转身使用最近停稳的肩部偏角、停稳后检查实际方向，并停止等待期积分累积，未放宽验收或运动上限。修订已通过下述V2真实参考复验。见ALIGNMENT_FAILURE_MECHANISM.json。详见[DR_NATIVE_ACTUAL.json](DR_NATIVE_ACTUAL.json)。该首轮故障已进入修复复验，不计入成功分母。

后续V2真实复验已完成：17,292物理步、154个机载RGB-D帧，航向对齐成功，停稳实际合法yaw误差约3.18°，沿用既有就绪容差而未放宽；完整探测、收手、全身通过、脱离和帘后3m目标均通过，且无物理/技术错误。独立审核新增1条P参考，原失败仍保留。原生质量读回、控制延迟、曝光帧龄及保护状态见[DR_NATIVE_REPAIRED_ACTUAL.json](DR_NATIVE_REPAIRED_ACTUAL.json)。单配置通过仍不足以宣称九场景鲁棒DR完成。

较早checkpoint的随机化普通帘运行完成16,220物理步并出现误拒：合法有界探索结束1.815s时p_trav=0.2956，按冻结终局0.5阈值提交BUDGET_FALLBACK_BLOCKED，并在40ms后测得停止、完整撤回；无物理或技术保护错误。该次初始指端仍在名义布面前21.6/22.2cm，探索结束时仍在前14.2/17.2cm；独立参考相应为17.3/17.7cm及11.5/13.8cm。两次都被已有motor-response HOLD有限结束，未证明获得充分近场接触信息。因此，这是系统误拒与有效探测覆盖不足的开发失败，不能仅归因于网络。该参考后来进入R2-M Train cohort，故此误拒只作为训练前的开发诊断，不作为当前checkpoint未见评估。参考的后续完整通行只证明P真值，不证明探测阶段已有可区分信息。

不能把安全回位算作正确分类或P任务成功，也不能用独立参考的通过视频替代本次失败。该条在线失败使用旧checkpoint；参考episode后来已进入最新Train cohort，因此不能作为当前checkpoint未见评估。保留该开发错误，不针对单条改阈值。参考与在线受Native非确定性影响，实际初态及探测历史不逐位相同；报告已保存两次实际状态，不能把它们当成完全相同物理轨迹。详见[DR_ONLINE_FALSE_REJECT_ACTUAL.json](DR_ONLINE_FALSE_REJECT_ACTUAL.json)。

九个场景分支的Domain Randomization记录和带延迟RGB-D的干净探测次数如下。计数只表示至少完成一次该组合下的物理探测，不代表每种随机因子、每个场景家族或视觉外观组合均已验证：

|场景|有实际步进的DR任务|完整干净探测且使用同一延迟/扰动深度|
|---|---:|---:|
|S1|16|8|
|S2|12|6|
|S3|5|1|
|S4|12|6|
|S5|12|3|
|S6|12|5|
|S7|11|1|
|S8|5|2|
|S9|10|4|

因此，九场景已各有至少一次实际DR/延迟RGB-D探测，但完整视觉外观、全部随机化因子及独立分布范围仍未覆盖；PVC条片属性和全原生读回也未完成。S8/S9已有在线P运行，仍须拓展其独立物理配置；不能把每类一条开发记录当作九类稳健性确认。

PVC首次新增在线运行17,508步时，分类为P但默认35s路段超时，合法里程计目标误差约11.47cm（前向7.01cm、横向9.07cm），无物理保护错误。修正既有50s路段预算传递后，第二条PVC开发运行完成16,532步，分类正确并通过路段、脱离和3m目标；第三条完整通过为17,264步。旧失败完整保留。网状代理和滑轨各有两条完整在线P通过。它们都是开发配置结果，不是独立confirmation。

**视频**

以下六段1920×1080、多视角视频均来自较早checkpoint cc198e4d37a8d318的真实在线运行；回放当时保存的机器人和动态布料，并读取当时保存概率；10Hz源采样保持真实速度、不补帧。RGB-D小窗显示其实际曝光时间，近场/受控场景可能只有较早的最后有效帧。旧视频及旧字幕版本保留。字幕校准状态以绑定协议和真实POLICY为准，原runtime的旧UN-CALIBRATED字面状态已版本化修正，不改原始trace。

- [S1 新R2-M实际闭环](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/videos/S1_R2M_actual_ef4b3401ab789e1118d1_captions3.mp4)：59.6s，596帧，SHA256 452aab47880f7838d4cafb3a6752d540b8320a140cdb4f7a0707ebd0081e0904。
- [S2 新R2-M实际闭环](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/videos/S2_R2M_actual_c486946eb66ee3af18c7_captions3.mp4)：54.2s，542帧，SHA256 9a4edb0ac1968bd64cbf2b2b36b7a3d721cf7e1515ecf86088ac4cb986346700。
- [S3 新R2-M实际闭环](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/videos/S3_R2M_actual_c851b334fdd3f493e78b_captions3.mp4)：45.9s，459帧，SHA256 c4bf5a8726fc1a4a7370fd72725783e619b0a2e90489e3c87378e73f0d8ba8ba。
- [S4 新R2-M实际闭环](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/videos/S4_R2M_actual_68c0b0647fa97a0366c3_captions3.mp4)：47.1s，471帧，SHA256 a6d7a6ee62726f802a8eae9b9e0d8b1d07dfa3a6c7733ae909b94e46d8e70016。
- [S5 新R2-M实际闭环](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/videos/S5_R2M_actual_78571d66d131b82b159d_captions3.mp4)：47.1s，471帧，SHA256 7702bb81ab4ed8fd8f0c42f584ec0b4d6d92ee599857bc698ca7af6c59d6abe3。
- [S6 新R2-M实际闭环](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/videos/S6_R2M_actual_5a58944095804ee57821_captions3.mp4)：47.0s，470帧，SHA256 50b93d349e534ceb5734e941cefb0a2fec798cf6c5e626b44f3c9118d7c4b80d。

**后台、下一步与完成条件**

```
MainPID=1935620
ActiveState=active
SubState=running
```

当前进程：["1935620    3533 /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u /home/ivy/curtein/round4070-g-5090/scripts/round4070_g/run_sim5090_expa_r5_selected.py --selection /home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/ENGINEERING_PRIMARY_SELECTION.json --dr-check-first"]。真实物理worker=2549345，task=expa_r5_calibration_S2_REFERENCE_7d4640da17a52dc4de3e，队列状态=RUNNING。如后台处于渲染，不能把renderer计为物理worker；Heartbeat路径为/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/HEARTBEAT.json。完整任务状态及余队列位于/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/CHECKPOINT.json、/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/QUEUE_STATE.json和版本化round注册文件。快照时间之后的运行以实时文件为准。

已实现后续队列按九场景Train/Validation/Calibration滚动扩充，每累计约24条新增Train/Validation再训练R2-M五初始化并重校准，不逐episode训练、不设固定32次调用限制。保留单Kit、资源/超时保护和按分支有限熔断。当前Train+Validation为127，当前权重用其中105条，距120尚差0，距400尚差273。下一次五初始化训练条件为Train+Validation达到129条，还差2条；当前Calibration批次执行不增加这个计数，不能声称它已触发新训练。未知/失败不填充计数。Test/Confirmation保持关闭，尚无最终模型冻结或Experiment B启动。

不可变注册批次001、002各有63个配置，跨Train、Validation、Calibration且覆盖九场景；注册不等同物理运行。当前批次002仍在执行，当前任务及物理步心跳见[ACTUAL_SNAPSHOT.json](ACTUAL_SNAPSHOT.json)。其中包含受控和RGB-D初始化，匹配外层不代表机器人初态逐位相同，需分层统计；最终独立运行统一要求RGB-D接近。

A导入审核、缓存修订及真实队列已恢复；B九场景都有开发在线记录，但独立家族和回位可靠性仍不足；C已完成两批五初始化R2-M训练，当前监督159条、最新训练cohort105条，规模化目标未达；D九场景各有延迟RGB-D DR探测记录，完整视觉/物理随机化矩阵未完成；E当前Calibration库有32条，但部署规则实际使用31条，风险未认证；F已有真实P、早期B、误拒和执行回位失败证据；G未见Test/Confirmation未开展；H结构、输入、历史及停止接口已审计；I已有6段真实R2-M在线视频和机制曲线（视频绑定旧checkpoint，不冒充最新权重）。Experiment A不宣称RESEARCH_COMPLETE。当前不需要人工签名或JSON审批，剩余为真实数据、物理覆盖、执行可靠性及独立测试工作。

续跑命令（自动避免重复协调器，保留原账本）：

```bash
cd /home/ivy/curtein/round4070-g-5090
bash scripts/round4070_g/resume_sim5090_r2m_final.sh
systemctl --user status sim5090-r2m-final.service --no-pager
journalctl --user -u sim5090-r2m-final.service -n 30 --no-pager
```

仅保存本地scoped commit，不push。原始大文件留在outputs，不纳入Git。
