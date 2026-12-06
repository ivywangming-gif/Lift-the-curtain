**Experiment A R5 执行结果与两候选实现审计**

本报告为本轮实际进展，最终选型尚未完成。主表证据时间：2026-12-06T14:25:20.408386+00:00。旧 R4 队列在实际任务边界暂停，已完成的最后一项旧 TCN 任务保留；旧模型、原始数据、56 场景和原 FALCON 均保留。本轮只新增 TCN/R2-M 拟合及独立物理参考，未训练其他网络或 PPO，未 push。

**实际物理结果**

截至此快照新增 9 次已处置且有物理步的运行，共 87,583 步；4 条独立 P，1 条独立 B，另 4 条 U。后续任务及渲染单独记录，未加进已完成数。P 来自完整身体在原覆盖通道内通过、真实脱离布料及帘后 3m 目标证据。B 来自原生固定墙体覆盖通道、有效初始化间隙、实际手部表面接近及关节响应；不由控制失败赋值。

| 场景及初始化 | 原生物理步 | 独立真值 | 左/右最大深度 cm | 原始撤回审核 |
| --- | ---: | --- | ---: | --- |
| S1 / controlled | 12116 | P | 16.48/13.07 | 通过 |
| S2 / controlled | 11780 | P | 15.73/12.63 | 通过 |
| S1 / rgbd | 15056 | P | 10.87/7.37 | 通过 |
| S3 / controlled | 6200 | B | 0.00/0.40 | 未通过/技术截断 |
| S4 / controlled | 4996 | U | -1.19/2.22 | 未通过/技术截断 |
| S5 / controlled | 5171 | U | 0.31/4.11 | 未通过/技术截断 |
| S6 / controlled | 5096 | U | 5.58/2.63 | 未通过/技术截断 |
| S7 / controlled | 14692 | U | 16.85/13.13 | 探测收手完成；通行35s路段超时 |
| S8 / controlled | 12476 | P | 16.93/13.22 | 通过，完整身体/脱离/3m成功 |

S3 虽有独立 B，**执行仍失败**：实际世界系回位误差 15.30/16.22cm，身体横向/前后范围 13.82/16.15cm；原 6cm 手部、8cm 身体门槛均未放宽。因此只提供 B 参考证据，不能计为正确判断并完整停止撤回的任务成功。原生手表面接近墙的最小有符号间隙约 −0.0114mm，tracking RMSE 增量约 0.104rad；这不是精确 cooked-hull 接触力认证。原始保护审计无 violations，原始失败完整保留。

首条受控普通帘的独立通行证据：目标误差 2.15cm，身体与最后布料间隔 2.825m。其合法导出历史 102×241，20Hz 采样跨度 5.05s；原始 200Hz 探测段约 5.095s，差异来自降采样末点。实际左右峰值约16.48/13.07cm。统一最大 ADVANCE 5.5s、HOLD 0.3s，实际完整路径或有界受阻可更早结束；不强迫 B 顶墙补齐历史。

**真实 RGB-D 与随机化**

普通帘已实际执行一次从约1m站距开始的正常步态 RGB-D 接近；没有冒充从5m接近。使用机载 DINO/SAM、深度与合法 FK/IMU/足部里程计；记录明确 world_truth_in_controls=false。已完成停靠、探测、收手与完整通行，15,056步，独立 P。初始两手距布面约8.92/9.39cm，最大探测10.87/7.37cm。右手未达到10–12cm目标，原 ordinary_probe 验收为false，不能宣称双侧覆盖全部达标。

本次148帧原生 RGB-D中38帧有效，剩余主要为近场边缘裁剪/遮挡。总处理延迟中位数308ms、P95约411ms；不是此前61ms轻量方案的已验证性能。实际停靠使用了先前合法视觉平面与里程计，但单次成功不证明随机化视觉鲁棒性，尚无九类场景共同视觉成功率。

已实际原生写入/读回颜色、粗糙度、灯光亮度/色温；新版 RGB-D episode 实际使用条纹贴图、UV、墙/地面材质。曝光、RGB噪声、1mm深度噪声、0.2%缺失与±0.2%焦距扰动在真实相机数据处理路径生效，均标记为仿真假设，不是G1标定参数。初始已运行匹配家族保留颜色版V1；后续index>0显式使用纹理/环境版V2，同一无墙/2/4/6cm外层家族共享配置。

物理队列真实改变宽度、下摆、厚度/密度联动、刚度、阻尼、摩擦与褶皱。PVC按真实六片总跨度缩放条片宽度/位置；PVC与网状代理加入源参数附近密度变化，网状改变受支持的孔洞周期；滑轨保留2m门柱修复，明确1N阻力上限、阻尼及行程。代理不声称真实材料标定。S7已运行但通行超时、S8已完成独立P；S9仍待真实运行，配置存在不等于物理验证完成。

尚未实现或验证全部视觉背景/装饰、观测延迟、外参扰动、硬件依据的编码器/IMU偏置与执行器动态随机化。不能将当前部分DR称为完整部署鲁棒性验证。每次任务资源峰值、原生材质读回和实际视觉帧分别保存在原始目录；已完成帘幕运行GPU峰值约12,490MiB，低于现有24,576MiB上限。

**两个实际网络**

| 项目 | Causal-TCN R5 | R2-M |
| --- | --- | --- |
| 输入 | 相同241合法通道 | 相同241合法通道 |
| 编码 | 241→128的1×1卷积；6层128→128卷积 | 左右共享GRU(109,64)；Body-Action GRU(153,64) |
| 时序结构 | kernel3，dilation1/2/4/8/16/32，左padding2d，逐层残差后ReLU | 左/右/身体192→128 ReLU；选择性记忆 |
| 历史 | 127帧，20Hz端点跨度6.30s | GRU保留整个episode；本轮同样最多127输入帧 |
| 分类 | Linear128→1，sigmoid p_trav，p_block=1−p_trav | Linear128→1，sigmoid |
| 参数 | 326,785 | 195,457 |
| 在线 | 127帧环形窗口完整因果卷积，无卷积状态缓存 | 每20Hz更新共享手臂/身体隐藏态，写入历史h/e |
| 损失 | 固定合法前缀的BCE | 同一BCE；无响应预测辅助损失、无价值函数 |

旧TCN仅31帧、跨度1.50s，不覆盖完整预算。本轮保留宽度、kernel、残差及输出头，仅增加必要的两个dilation级以覆盖完整历史；旧源码模型及checkpoint未覆盖。TCN参数约为R2-M的1.67倍，不能称精确等容量；两者均128维融合、同样五初始化、优化器、60epoch上限、8epoch验证早停，没有借Test选规模或epoch。

R2-M记忆Q/K为[128维融合状态+49维当前阶段/当前已知动作计划]→128；V为128→128，2个64维head，按sqrt(64)缩放。mask仅允许当前/过去且valid的key。底层窗口90s/1800帧，本轮episode上限127帧，所以没有比TCN额外的可见过去。每个有效20Hz时刻写入h和e；每个新worker实例清空GRU和记忆。选择性来自学习到的注意权重，并不是按未来接触事件挑选存储，也不等同已证明因果记忆收益。

```mermaid
flowchart LR
    X[相同241通道·当前与过去] --> T[1×1投影+6层因果残差TCN]
    T --> TH[128→1 sigmoid]
    X --> LR[共享双手GRU·每手64]
    X --> BA[身体动作GRU·64]
    LR --> F[拼接192→128]
    BA --> F
    F --> MEM[阶段/已知动作条件QK·因果记忆]
    MEM --> RH[128→1 sigmoid]
    TH --> STOP[同一单向提前BLOCKED规则]
    RH --> STOP
```

完整241通道名称及单位见 EXPA_R5_INPUT_CHANNELS.csv：每手45通道，身体90，动作61。包括29关节q/qdot/q_cmd/tracking_error/effort、合法手部FK与运动估计、IMU角速度/重力投影、合法里程计、动作参考及当前已知短时计划。effort为仿真电机关节负载代理，不能解释成精确末端接触力。已知计划是当前规则生成的名义计划，不是未来实际反馈或未来修正。RGB/Depth、场景ID、墙距、布料属性、solver状态、最终标签及未来终止原因均不进入分类器。

**实际训练与在线路径验收**

已对当前短协议全部合法Train/Validation重新拟合两个候选各5初始化：Train8P/7B，Validation6P/5B，共26监督；8U未作B。TCN实际840次optimizer更新，R2-M1110次更新，总1950次。对应checkpoint、最佳验证epoch、完整训练曲线和真实预测均保存于final_r5/bootstrap_training。未读取Calibration/Test/Confirmation。

这是**短历史实现验证**，没有把这些checkpoint部署成可靠长历史模型。新R5完整预算数据单独采集；待新Train/Validation均有足够独立P/B家族后才实训长历史，并在开启Calibration前冻结两个候选。同样固定seed50900用于实际配对在线，其余初始化用于训练不确定性；没有用测试挑seed。

已实际逐条重放首条真实200Hz记录生成模型输入，与导出训练历史102×241逐bit一致；所有10个checkpoint另做127帧流式/批量一致性检查。未来帧扰动不改变此前输出，误差量级小于1e−6。实际提交代码经HOLD阶段三次20Hz持续B证据测试可锁存BLOCKED，高P不会提前提交。这些是实现检查，不算真实在线提前B数量。

在线规则：ADVANCE/HOLD达到预登记低p_trav阈值、最少0.5s并连续3次后锁存B；下一控制周期停止增加参考并撤回，取消剩余推进/保持。PASS只可在共同合法预算末端提交；低置信拒绝明确为BUDGET_FALLBACK_BLOCKED，不计主动早识别。阈值仅由新Calibration选择，未满足经验误放行目标则不开放Test；小样本不认证风险≤5%。

**已完成的低成本机制诊断（仅旧短历史 Validation）**

同一11条Validation、每模型5初始化：末端分类TCN为53/55（96.36%），R2-M为55/55（100%）。只保留后半段并重置编码器后，两者末端正确数完全相同；0.5s正确率分别54.55%/47.27%，1.0s均47.27%。这与“早期物理证据不足、末段信息占主导”一致，尚未证明完整历史的必要性。55是11个episode×5模型，不是55独立物理家族，不能据此宣布R2-M胜出。

R2-M在冻结权重下暂时旁路记忆后，有17/55个末端判断改变，说明实际记忆模块会影响输出；旁路会改变训练表示分布，该结果不证明注意记忆带来真实泛化收益或物理因果性。另已成功通过真实checkpoint哈希绑定实例化两种在线入口，在首条真实200Hz记录上分别得到102次因果更新；该shadow未控制物理动作，且短权重用于长历史未验证，只作为接口审计，不算两模型闭环次数。10个checkpoint、10份真实预测均具有不同哈希，全部与manifest一致。

**正式比较的当前状态**

当前新R5长预算在线TCN=0，R2-M=0，主动提前B=0。两方法P/B任务成功率、误放行、误拒绝、B判断时间及独立家族CI尚不可报告。不能拿旧短协议末端准确率替代本轮正式胜者。

九类场景保留S1–S9。初始不可变设计为20配置行/类：Train5、Validation2、Calibration3、Test5、Confirmation5，共180独立参考任务行与360算法格；这是计划，不是已执行数。同一外层无墙与隐藏墙合并作统计家族。新Validation不足5个有效配置/类或配对CI仍不确定时，自动登记新的独立物理家族；不把重复seed/初始化当新家族。缺有效参考的格子、未执行、无决定及失败分别保留。

候选选择只用新Validation的实际任务结果：P必须正确决定并实际全身通过/脱离/3m到达；B必须正确决定并完整停止撤回。有效参考但无决定/执行失败不删分母；共同面板尚未运行时表中0只表示pending分母占位，不能当成模型实测0%性能。家族配对bootstrap优先比较P/B平衡任务成功，之后比较全部B分母的主动正确率和deadline曲线；Test/Confirmation留给冻结候选确认。选型后只保留一个模型，但目前**没有最终推荐胜者**。

**当前故障与持续执行**

S3新增参考已证明独立刚性B，但回位仍不合格；不能说已解决。S4/S5/S6本轮已真实复验，三者仍触发OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN，分别在原始目录保留保护前200Hz历史及几何窗口。即使将首响应信息收束设为0.2s，也未解决接触/释放问题；没有删除保护或改标B。后续相同模式的重复故障达到两次即熔断，不能跨命名无限重复。单类重复故障两次局部熔断，其余独立场景继续；无固定Native调用总数或32次上限，历史账本不重置。

后台入口为run_sim5090_expa_r5.py和sim5090-expa-r5.service。它按真实缺口滚动生成参考、批量训练两个候选、冻结/校准、共同在线面板、新Validation补充及独立确认，并按批次保存原始数据、checkpoint、CSV与代表视频。单Kit锁、资源保护、超时、不可变输入和重复任务检查保留。若没有源码已实现的合法后续任务，写明TECHNICALLY_BLOCKED；不能声称服务会自行修复控制故障。最终选型后的单模型规模化训练入口已实现：仅确认胜者的五初始化监督训练，使用新独立Train/Validation/Calibration/Test/Confirmation家族重新校准/确认；旧Test/Confirmation不入Train。该条件入口尚未触发，不能算已执行规模化训练。

实时状态见final_r5/HEARTBEAT.json、CHECKPOINT.json及主队列ORDINARY_SKILLS_CHECKPOINT.json；本报告快照冻结后继续变化。当前任务及PID见配套快照，不能用服务active替代物理步进。

恢复命令（幂等，服务active时不重复启动）：

```bash
cd /home/ivy/curtein/round4070-g-5090
bash scripts/round4070_g/resume_sim5090_expa_r5.sh
journalctl --user -u sim5090-expa-r5.service -n 40 --no-pager
```

**可直接打开的真实视频与证据**

- [普通帘完整预算前伸、收手与实际通行](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/videos/01_R5_full_budget_cloth_reference_recorded.mp4)：1920×1080，60.5s，605帧，完整解码且各视角零黑帧。
- [重帘完整预算与实际通行](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/videos/S2_REFERENCE_c963b74f394e45f11e5e.mp4)：同样为已验证1080p真实状态回放，帧数/时长见同名JSON。
- [持续更新视频索引](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/VIDEO_INDEX.md)。只读原episode已保存机器人/布料状态，10Hz原始采样，无插帧，无新随机物理；RGB-D子窗显示实际采集时刻，POST-RUN是事后评价。
- [真实200Hz响应曲线](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/EXPA_R5_FIRST_REAL_RESPONSE_CURVES.png)：左右深度、tracking、effort与身体运动，图中不补造模型概率。
- [360格共同结果矩阵](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/EXPA_R5_FULL_PAIRED_RESULT_MATRIX.csv)；[当前按场景/分区汇总](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/EXPA_R5_ACTUAL_COMPARISON.json)。
- [原始冻结快照](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/EXPA_R5_EXECUTION_SNAPSHOT_2026-12-06.json)、EXPA_R5_FIRST_NATIVE_RGBD_ACTUAL.json及EXPA_R5_FIRST_REAL_PHYSICS.json。

本轮已有可复核物理、实际两候选拟合及视频交付；九类场景共同闭环对比、完整DR、独立确认和最终选型尚未完成。


**最新运行快照：** 2026-12-06T14:11:33.058275+00:00；coordinator 515460，worker 524157，任务 `expa_r5_train_S7_REFERENCE_03c0d428f0735ddcdb0a`，物理步 2400。该实时值在报告保存后会继续变化。

[新增真实RGB-D接近、停靠及完整通行视频](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/videos/S1_REFERENCE_25becfc3259861ee3b79.mp4)：75.2s、752帧、1920×1080、10Hz，完整解码/各视角零黑帧。该条不是通行性模型控制，也不是从5m开始。


九类场景本轮覆盖快照（不混入旧R4成绩）：

| 场景 | 已处置真实运行 | 有效独立参考 | 完整执行结果 |
| --- | ---: | --- | --- |
| S1 普通轻帘 | 2 | 2P | 受控与随机化RGB-D均完成真实通过 |
| S2 重帘 | 1 | 1P | 完整探测、收手与通过 |
| S3 裸墙 | 1 | 1B | 撤回未达标，不算任务成功 |
| S4 2cm墙 | 1 | U | 保守外包络重叠未决停止 |
| S5 4cm墙 | 1 | U | 同上 |
| S6 6cm墙 | 1 | U | 同上 |
| S7 PVC代理 | 1 | U | 35s路段超时；已登记复用50s路段的单次修复 |
| S8 网状代理 | 1 | 1P | 探测、收手及完整通行成功 |
| S9 滑轨帘 | 0 | 尚无新增 | 已实现入口，尚未运行 |

180份参考的实际配置/协议/初始化文件已预生成并保存SHA256，物理fingerprint分区检查通过：180个不同物理条件、120个外层家族，无跨split共享；这仍是预注册设计，不能称180个已验证场景。对应360个算法格完整保留NOT_RUN，真实运行后自动更新，不删困难配对。


**共同故障复核与后续入口补全**

S4/S5/S6均在撤回开始后0.240/0.755/0.020s触发手部保守外包络未决。逐手检查实际参考进度证实已冻结侧没有继续累积不可实现参考；这不能排除真实接触/释放动力学及cooked hull证据不足。S4/S5为right_rubber_hand第734面，包络内深度5.141/5.115mm；S6为left_rubber_hand第748面，5.810mm。这是保守包络数值，不是已确认的原生真实穿透深度。未放宽5mm保护、未改标B、未宣称修复。

[相同外层家族200Hz实测曲线](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/EXPA_R5_MATCHED_PHYSICAL_RESPONSES.png)及[原始回撤诊断](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/EXPA_R5_HIDDEN_RETURN_DIAGNOSIS.json)覆盖普通帘、重帘及2/4/6cm墙；绿色虚线为开始撤回、红色点线为实际停止，终止后不补造数据。

PVC初次通行在35s路段预算结束时合法里程计仍距3m目标约1m；已经查明R5复用遗漏原有50s路段接口。只登记一个同配置、同探测参考的新修订复验，不重复旧ID、不覆盖U，也不算新独立物理配置。修复版与原版在完整矩阵保留不同execution_revision，当前为362个计划算法格，尚非362次运行。

单模型续训入口sim5090_expa_r5_scaling.py只在九类场景完成选型及独立确认后触发；本轮没有胜者，没有执行该阶段。当前代码检查仅证明门控/入口存在，不证明选型、确认或技能成功。新冻结的训练manifest同时记录训练器自身SHA256。


**加载修复后的实时执行状态：** 2026-12-06T14:27:05.185673+00:00，coordinator 538797，worker 539770，任务 `expa_r5_train_S7_REFERENCE_96283c4b7d0d46cf7d27`，已观测原生物理步2200。这是PVC 50s路段复验的实际worker，不是只读监督进程。后续自动继续S9及其余未处置配置。网状帘初次独立P已完成，12,476步；本轮已处置总数9、87,583步、4P/1B/4U。

已完成的两候选训练仍为旧短历史各5初始化，新长预算正式训练及实际TCN/R2-M闭环仍未开始；不能因此宣称当前已经选出主方法。


[裸墙实际失败视频（独立B但回位未达标）](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/videos/S3_REFERENCE_f86b5752d776dd500db8.mp4)：31.0s、310帧、1920×1080、10Hz，完整解码、各视角零黑帧。不隐藏失败，不称完整B任务成功。至此有4段经验证真实状态视频，均为独立参考，不是TCN/R2-M在线控制。
