# Core V1 身体朝向与双手初始对称性：实际审计与修复结果

记录时间：2026-12-02T17:01:45.503484+00:00（UTC；香港时间+8小时）。这是探测协议修复报告，研究与后台采集仍在继续。全部实验为Isaac虚拟G1；未训练PPO，未更换FALCON、核心网络或56场景矩阵。

**主要结果：旧版约11cm右手提前是系统性初始几何偏差；新版9个物理诊断条件的起始前后差降至1.76–5.74mm。真实RGB-D无接触对照完整执行双手参考且无假受阻。新版Train开发队列已经实际启动。2cm碰撞保护和4cm回位失败仍隔离。**

## 1. 全量审计范围与旧数据影响

审计快照时间为2026-12-02T17:01:09.382283+00:00，共213个登记源任务，状态为`{"AUDITED": 172, "NO_ADVANCE": 7, "NOT_RUN": 9, "CANCELLED_OR_SUPERSEDED_BEFORE_NATIVE": 24, "RUNNING_EXCLUDED_UNTIL_BOUNDARY": 1}`；读取并逐块核验了1,560,875条原始200Hz样本。AUDITED表示测量可审计，不表示试验已通过物理或标签验收。NO_ADVANCE的失败也保留错误和实际步数；取消任务不伪造轨迹。新增恢复任务由独立动态checkpoint记录，快照之后的未执行任务不计入完成数。

- [全量审计CSV](BIMANUAL_ALIGNMENT_FULL_AUDIT.csv)、[审计JSON](ALIGNMENT_AUDIT_V1.json)：身体/躯干/肩线方向、固定物理前端点、间隙/高度/间距、合法自由空间速度、参考镜像误差、保护/验收状态、原始索引与配置SHA。
- 旧`MATCHED_ALL_RGBD_V2`：**136/136**源历史右手提前超过2cm；中位左减右深度**−11.641cm**，身体绝对yaw中位**11.590°**。相同统计不自动外推到更早V2的400条或全部研究历史。
- 旧协议P源10条、中位-11.623cm；B源54条、中位-11.522cm；U/无标签源72条、中位-11.681cm。两侧候选、各场景和所有划分均受影响，不能将其视为只出现在B类的差异。[按标签/候选侧/场景/划分表](ALIGNMENT_LEGACY_SOURCE_ASSOCIATION_V3.json)。源历史数不等于独立监督episode数。
- 当前旧Core cohort保留**61条完整episode、7条partial、39物理组**；57条标记formal_eligible；完整episode为P12/B49，Train/Val/Cal/Test=28/15/10/8。**59/61**完整episode至少一个源带右手提前偏差。[逐episode影响表](LEGACY_COHORT_ALIGNMENT_IMPACT_V3.json)。独立通行标签不因此被直接改写，但旧模型性能只能解释为旧协议条件下结果。
- Test/Confirmation只用于离线质量审计；控制修正全部使用Train/development配置。新旧历史分开，未混入冻结训练manifest。

## 2. 11cm来自哪里

用户指定wall6在首次ADVANCE（28.225s）时：骨盆yaw **10.622721°**；局部FK左减右X为**-41.780mm**；实际根姿态旋转增加**-69.002mm**；合成世界X差**-110.782mm**。这是精确几何分解，第二项不是隔离出的纯yaw因果效应。

Core复制了V37的、依赖旧校准身体姿态及逐臂偏差补偿的路径。迁入RGB-D接近后，停靠只闭合位置，停稳未重新闭合相对可见平面的肩部航向，也未重新验证实时双手FK。早期V64受控空场约1.095mm对齐只在其校准姿态下成立，没有自动迁移到Core新停靠姿态。

左右镜像轴符号为`[1,-1,-1,1,-1,1,-1]`，不能要求关节值全部相同。原生手部变换与编码器固定物理前端点残差最大约0.67微米，未发现左右身份互换；两侧物理顶点并非完美镜像，但只解释毫米级残余，不能解释11cm。旧自由空间平均速度约4.82/5.02cm/s，速度差不是主要起因。[根因源码/URDF/实测证据](ALIGNMENT_REFERENCE_ROOT_CAUSE_V3.md)。

## 3. 实际修复范围

新协议`RGBD_MIRROR_ALIGNMENT_V3R6`：保留原FALCON、0.77m高度命令、约40cm初始间距、弯肘路径、名义约0.05m/s及全部原物理保护。

1. 将201个路径点和初始/行走/终点参考统一为物理镜像，保留真实左右手物理前端点。
2. 使用已有机载RGB-D平面法向、足部/IMU里程计和完整编码器腰部/肩部FK，闭合航向，制动后再次停稳检查；必要时闭合位置，有限次数失败即保留诊断停止。
3. 用空场合法里程计实测的转向响应修正原有有界航向反馈：gain0.878079、bias0.162633rad/s，yaw命令仍限制±0.30rad/s且平滑变化。没有提高电机、手速或布料保护阈值。
4. 接触前仅4次小幅编码器FK参考初始化，随后真实静置检查；总关节偏移有界±0.12rad，本次实际偏移远小于该界。偏移在交互/撤回期间冻结，**不根据接触后的左右误差继续补偿**。
5. 双手由同一个时钟与共同进度启动；首个有记录参考进度均为0.00326858，此前内部初始化均为0。全部9条在首个motor-hold前左右参考进度差为0。接触后原有单侧有界冻结/保持/撤回继续独立工作，不能让受阻侧追赶自由侧。

部署控制只读RGB-D及本体；原生根位姿、真实布料/碰撞几何仅用于离线审计和独立物理保护。2°/1–2cm是质量目标，未加成新的硬物理门禁。[实际协议](ALIGNED_PROBE_V3R6_PROTOCOL.json)。

旧版本局部失败及修复尝试均留在原始目录，没有复用已失败任务ID。还修正了队列在最后任务边界丢失SIGTERM状态的问题，避免错误进入旧模型训练。

## 4. 九个真实物理诊断条件

合计**94,833个Native物理步**。表中深度为相对原始名义平面的ADVANCE阶段最大固定前端深度，不是局部布面穿透量，也不是通行标签。速度差来自共同保守自由窗口（最多2s，在最早几何近邻/越面代理处截断），不是整段接触后速度约束。

|条件|起始L−R(mm)|起始骨盆yaw(°)|早期自由速度差|ADVANCE最大深度L/R(cm)|执行结果|
|---|---:|---:|---:|---:|---|
|普通帘/无墙|5.74|-1.43|5.93%|10.72/5.75|完整回位|
|6cm隐藏墙|4.72|-0.91|5.60%|3.67/1.82|完整回位|
|仅左下角固定（非悬挂）|1.76|-1.39|7.04%|10.88/6.30|完整回位|
|2cm隐藏墙|4.02|-1.03|0.37%|1.90/-1.72|碰撞保护停止/U|
|4cm隐藏墙|4.16|-0.70|5.41%|2.29/-0.11|未完整回位/U|
|仅右下角固定（非悬挂）|2.53|-1.63|6.88%|11.05/6.49|完整回位|
|三角固定/缺左下|3.11|-0.87|5.74%|10.57/8.30|完整回位|
|四角固定|4.20|-1.80|6.57%|10.96/5.42|完整回位|
|三角固定/缺右下|2.33|-0.88|6.19%|9.42/5.64|完整回位|

9条初始高度差绝对值约2.42–3.72mm；早期自由速度差0.37–7.04%。起始肩线相对帘面yaw绝对值1.49–2.71°，部分条件略高于约2°质量目标；停稳后最后2s骨盆yaw漂移约0.004–0.012°。约38cm的实际间距保留弯肘余量。接触后实际两手无需对称。

**2cm墙：**`OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN`触发真实保护，停止前历史保留，不能作为B标签；不在未修复情况下重复。**4cm墙：**没有硬保护但未完整回位，最终两手回位误差约7.30/13.20cm，执行不完整，仍为U。其他7条完整回位；其中仅左右下角各一个锚点的两个原矩阵场景并非顶部悬挂帘，不能冒充本轮非对称悬挂代表。真正悬挂证据采用两个顶部+一个底部固定的三角及其镜像，以及四角固定。

普通帘/6cm墙两手均取得几何近邻、布料动态及关节响应记录；无精确cloth-contact callback，不报告伪造的“真实首次接触时刻”。CSV中actual_first_contact字段保持空，平面越过和node/AABB≤5mm单列为代理证据。

**6cm墙的明确限制：**记录中两手原生凸碰撞体距离刚板前表面的最小间隙仍为2.23/4.01cm（10Hz采样）。因此可报告布料传递的受约束响应，**不能声称双手直接碰到了6cm墙**。No-wall与wall6可比较动作增量前缀约2.675s，在此窗口未达到预先声明的“1cm进展差持续100ms”描述性标准；后续动作会因合法governor响应而不同。当前尚未证明6cm墙在相同动作前缀内可稳定辨别。

## 5. 真正无接触对照和剩余运动偏差

保留受控空场虚拟平面对照：沿指定初始机身方向投影的初始差约2.13mm，自由速度差约2.27%，完整回位。它不是world-X对齐试验。

新增真实RGB-D远帘无接触对照：**10,596步**，双手峰值参考进度1.0/1.0、0次motor-hold、完整回位、无保护。布料节点/AABB最近距离仍为18.24/21.54cm，整个工作空间未触帘；可见远帘提供真实视觉法向，没有删除布料冒充测试。

该对照初始差0.767mm、骨盆yaw-1.110°，前2s平均速度5.385/5.038cm/s。**完整6.375s自由ADVANCE**实际前进24.20/20.82cm，阶段平均速度3.796/3.265cm/s，相差15.03%；末端L−R增长到3.46cm、骨盆yaw-3.52°。所以初始11cm严重偏差已修复，但**整个动作仍存在动态左右偏差**，不能把接触后所有差异归因于材料或固定拓扑。此约15%的剩余差异如实保留为质量限制，未再做不必要的控制训练。[完整实测](ALIGNMENT_RGBD_NO_CONTACT_CONTROL_V3.json)。

三角及镜像当前均偏向左手取得更大深度，不能仅由“镜像场景”名称宣称已获得相反的物理响应或全身通行标签。需新增匹配物理配置检验可重复性。

## 6. 曲线、视频及时间真实性

- [修复前后wall6曲线](ALIGNMENT_FIGURES_V1/rgbd_r6_BEFORE_AFTER_WALL6.png)
- [无墙/2/4/6cm墙真实响应](ALIGNMENT_FIGURES_V1/rgbd_r6_MATCHED_WALL_RESPONSES.png)
- [悬挂三角/镜像/四角真实响应](ALIGNMENT_FIGURES_V1/rgbd_r6_HANGING_TOPOLOGY_RESPONSES.png)
- 每条代表记录的参考/实际深度、实际速度、PD tracking error、effort及身体方向曲线均在[图目录](ALIGNMENT_FIGURES_V1/)。
- [逐条件实际表](ALIGNMENT_PAIRED_ACTUAL_V3.csv)、[匹配窗口与原始数据SHA](ALIGNMENT_PAIRED_ACTUAL_V3.json)。描述性阈值固定后执行，未用测试集挑选有利窗口或将单seed差异冒充统计结论。

[视频完整索引](ALIGNMENT_V3_VIDEO_INDEX.md)：

|视频|场景|时长/帧数|
|---|---|---|
|[09 普通帘幕](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/09_aligned_ordinary_cloth_actual.mp4)|RGB-D接近、对齐、连续前伸及回位|55.1s / 551|
|[10 6cm隐藏墙](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/10_aligned_wall6_actual.mp4)|实际受约束响应、保持、回位|49.9s / 499|
|[11 悬挂三角固定](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/11_aligned_asymmetric_actual.mp4)|接触前对齐与接触后响应分化|55.1s / 551|
|[07 修复前wall6](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/07_repaired_wall6_probe_actual.mp4)|同物理配置的旧协议对照|41.1s / 411|

全部1920×1080、真实记录10Hz，无补帧；暂停状态同步重放**同一episode真实机器人及布料节点**，没有新随机物理冒充旧episode。主画面全身侧面，辅助俯视双手/肩线及手部近景。深度、速度/yaw/阶段叠加与200Hz原始数据精确对齐至同一Native帧时间；机载RGB-D不足全程时显示最近真实帧及HELD时间戳。无通行模型，明确标NO TRAVERSABILITY MODEL。诊断相机不进入控制。

四条视频独立重解码共2012帧，全部通过尺寸/帧数/源文件SHA检查，黑帧0。[完整性证据](ALIGNMENT_VIDEO_INTEGRITY_V3.json)。原始第一版镜头/overlay质量问题和仅底角诊断视频均归档保留，不用它们替代新悬挂代表。

## 7. R2-P/R2到底训练了什么

核查结果是：**正式保存的R2-P/R2确实联合优化分类和动作条件响应预测**，不是拿响应smoke或分类梯度检查冒充联合训练。单次loss为分类+lambda×masked Huber后同一次backward/step。

旧已完成cohort95个fit/75个Validation选择，R2-P、R2各15个（五初始化×三lambda），95份checkpoint均与各自登记SHA256一致，且95份张量内容互不相同；Train-only normalizer和39份输入对应911个原始块通过检查。代表前缀未来后缀变更误差0，streaming偏差≤1.2e−6，属代表性检查而非全部样本形式证明。该cohort Cal/Test没有P样本，不能据此宣称正式泛化优胜。

较新cohort完成48/95个fit（R2-P15、R2 8），因本次审计主动停止，未完成最终选择；旧status的RUNNING不代表进程仍在运行。四次响应预训练smoke/开发训练与联合训练分开记录。所有旧checkpoint保留，此轮未追加训练。[完整联合训练审计](JOINT_TRAINING_AUDIT_ALIGNMENT_V3.md)。

## 8. 已经恢复的实际任务、资源及续跑

新队列单元：`sim5090-core-aligned-research-v3.service`。快照时：

```text
Result=success
ActiveState=active
SubState=running
current_job=ordinary_core_aligned_v3_aligned_train_ordinary252_BI_B_WALL_NOWALL_reference_right_s7365
native_progress={"physics_steps": 6800, "time_s": 34.0, "phase": "core_alignment_settle", "alpha": 0.0, "wall_time_s": 1796230903.5038702, "no_traversability_model": true}
```

当前登记8个Train/development任务：普通252g/m²左右独立通行参考；重帘320g/m²新探测及左右参考；6cm墙新seed探测；两个悬挂三角镜像新seed探测。旧版不对称队列仍held，未重新启动。重帘参考依赖本组探测完整回位，单条件技术失败不阻塞其他独立项。

恢复快照已完成源运行1，独立通行证据通过标签1，待办7；这些是记录时的完成值，未执行任务不计完成。首条普通帘左侧参考的初始L−R差−0.775mm、骨盆yaw−0.492°、自由速度差6.02%，实际完成15,816步，原帘宽内全身通过、稳定退出，最终PointGoal误差5.42cm，独立P证据已保存；这仅是新协议首条P，不代表已经具备正式比较样本量。[新协议首批原始来源及证明](ALIGNMENT_NEW_PROTOCOL_INITIAL_RESULTS_V3.json)。新probe-only仍为U，P必须通过既有独立完整全身通行、PointGoal及完全脱离证据，技术停止不转B。[快照](ALIGNMENT_RESEARCH_RESUME_SNAPSHOT_V3.json)。

本次9条物理诊断中GPU采样峰值最高12406MiB，worker RSS最高7829.5MiB。保留单Kit、GPU24576MiB/RSS36864MiB/可用RAM4096MiB/磁盘80GiB、每任务超时、重复worker锁及有限故障熔断；systemd服务MemoryMax16G。这里是采样峰值，不是连续绝对峰值。

预算保留历史事件1–174（Native预算上限514），本轮按任务/渲染事件追加至550；新增分配36次Native额度，其中7次真实Kit渲染处理调用，物理执行/原始失败另计于原checkpoint；**新增PPO更新0**。额度不是已完成次数，不重置旧账本。最新恢复manifest v106冻结59个实际执行依赖；对照/验证对应v102–105。完整SHA、事件和源快照见[执行证据](ALIGNMENT_EXECUTION_EVIDENCE_V3.json)。

历史v102/v103部分job继承了`controlled_initialization=true`元数据，但实际trial、RGB-D帧/命令/里程计证明探测由RGB-D接近停靠初始化。未改写原manifest，另存[来源字段更正旁注](ALIGNMENT_INITIALIZATION_PROVENANCE_CORRECTION_V3.json)；新job标注已修正。路径执行重建必须包含每次冻结FK偏移；旧path_timing_contract指初始静态路径的时序测算，不代表偏移后精确世界系速度。

精确续跑命令（先查单元；若active则继续现有进程，不再启动另一worker）：

```bash
cd /home/ivy/curtein/round4070-g-5090
systemctl --user status sim5090-core-aligned-research-v3.service
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g \
  /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u \
  scripts/round4070_g/resume_sim5090_core_aligned_research.py
```

长期状态：`/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/ALIGNED_RESEARCH_CHECKPOINT_V3.json`；新历史/独立标签：`aligned_research_cohort_v3.json`；原始200Hz/Native USD/节点：原`ordinary_skills_queue/<新任务ID>/`。入口复用锁、旧账本、completed ID集合和有限资源保护，断点续跑不重复已处置任务。后台只读监督服务保留，不能将其状态视为采集执行。

后续仍沿用If–else、MLP、TCN、R1–R3；当前没有新版正式排名。新版有足够独立标签后建立按物理配置分组的同版本Train/Validation/Calibration/Test/Confirmation冻结manifest再公平比较。旧冻结Test/Confirmation已被质量审计，不重新包装成全新盲测。当前主要未解决项是2cm碰撞、4cm回位和全动作残余左右偏差/更深墙的可辨识性，不需要新增行政签名或重训基础控制器才能继续其他合格条件。

原ONNX SHA256：`8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0`；56场景矩阵SHA256：`b8a0f63460f97190923b75a4f4a3600f617f1f827fb657609102664b82d5edd6`。两者保持原字节。保留全部历史、冻结模型、失败证据和其他本地修改，未push。
