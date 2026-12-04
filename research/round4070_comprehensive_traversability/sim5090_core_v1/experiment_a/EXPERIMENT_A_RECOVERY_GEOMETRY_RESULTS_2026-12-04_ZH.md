Experiment A 恢复执行与隐藏墙几何审计实际报告

统计时刻：2026-12-04T12:48:28.112572+08:00。这是可恢复的进行中结果，研究未完成；没有 push。

**实际结论。** 配置登记冲突已修复，并已取得两条真实无接触 Train 历史、实际拟合正常响应回归模型，恢复了独立物理家族采集。困难负例的附加 E2、MLP-S 实际运行仍触发几何保护，未把失败计作正确判断。PVC 曾在平面提取失败；补回既有碎片 mask 共识适配后已完成对齐及探测，但随后因50秒路由缺少版本标志触发校验，未完成通行。已改用现有route50注册接口，并将同一执行期校验移到Native启动前。最近修订的PVC任务状态为 RUNNING，实际物理步 12800，停止原因为 尚无。 当前不能确定最佳方法，也不能宣称误放行风险低于5%。

**本轮新数据。** 新采集的完整、干净独立参考：Train P 2 条/1 个物理配置，B 0 条/0 个物理配置；Validation P 0 条/0 个物理配置，B 0 条/0 个物理配置。重复初值不是独立物理配置；保护前派生前缀及1秒标签检查不计入这些干净完整参考数量。

**完成量与后台。** Experiment A 各版本至少有一步实际物理步进的任务 89 项；当前修订实际启动 79 项，其中已结束 78 项、已结束任务累计 805976 步。当前 worker PID 2007316，任务 `ordinary_core_v4_expa1r5_S7_registryv2_rgbd_consensus_v1_stationaryv2_route50s_v1_q06_h80_BI_E_PVC_04478a153a8954fa`，已记录 12800 步。完整原始任务及取消原因见 RECOVERY_ACTUAL_TASKS.csv；零步取消未计作 Native 实验。

|新增/恢复场景|方法|实际状态|物理步|停止原因|
|---|---|---|---:|---|
|S0_FAR_CONTROL|NO_MODEL_CONTROL|TASK_INCOMPLETE|7808|CORE_PRECONTACT_ALIGNMENT_TASK_TIMEOUT|
|S0_FAR_CONTROL|NO_MODEL_CONTROL|COMPLETED|7816|—|
|S0_FAR_CONTROL|NO_MODEL_CONTROL|COMPLETED|7808|—|
|S7|REFERENCE|CANCELLED_BEFORE_NATIVE|—|SCENE_LOCAL_VISIBLE_PLANE_PREREQUISITE_FAILED_NO_IDENTICAL_RETRY|
|S6|E2|PHYSICAL_PROTECTION_STOP|5095|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|
|S6|MLP-S|PHYSICAL_PROTECTION_STOP|5675|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|
|S7|REFERENCE|TASK_INCOMPLETE|2804|CORE_ALIGNMENT_NO_VISIBLE_PLANE|
|S1|REFERENCE|COMPLETED|12360|—|
|S7|REFERENCE|TECHNICAL_FAILURE|7880|UNREGISTERED_FEEDBACK_ROUTE_TIME_BUDGET|
|S1|REFERENCE|COMPLETED|12396|—|
|S7|REFERENCE|RUNNING|12800|—|

**登记及启动修复。** 先修改物理属性再计算摘要；物理配置、完整文件和匹配外层家族分开登记；不可变检查及旧字节保留。另修复 worker 将远帘位置强行写回0.72m的问题，新对照保留机器人世界初态并把布料真正移远。初始航向已在现有约3.44度容差内时，采用静止复核而不启动不必要的转向步态。首次远帘对照7808步后对齐超时，证据保留；修复后两个对照7816/7808步完成，无保护中断。报告进程的 pxr 导入问题通过统一 USD 运行环境处理，未伪装成物理崩溃。独立协调器在任务边界加载修订，未中断正在步进的 worker。

**无接触及正常响应。** 已核验 2 条 Train 历史，手—布最小近邻间隙分别约43.2/48.2cm及58.2/63.1cm。Ridge 正常响应模型已在第一条真实历史上拟合、保存哈希；第二条为未参与该次拟合的独立运行，但不是独立外层家族。100/250ms预测的原尺度混合通道RMSE约0.1431/0.1246，差于零变化对照0.0342/0.0909；500ms约0.1203，低于零变化0.1556。因此模型已真实训练，但鲁棒性和分类残差收益尚未证实。原尺度混合通道误差没有单一物理单位，不能解释为手部厘米误差。

**九类场景。** 下表是实际启动及独立参考状态；方法列表表示已尝试，不等于均成功。旧标签、保护失败、当前运行及待审计配置分开保留。不同算法重复不计为独立数据。原56场景未删改。

|场景|实际任务|实际配置|P配置|B配置|U/待审计配置|已尝试在线方法|
|---|---:|---:|---:|---:|---:|---|
|S1|15|2|2|0|0|Causal-TCN;E1;E2;MLP-H;MLP-S;R1;R1_FIXED;R2;R2-M;R2-P;R2_FIXED|
|S2|12|1|1|0|0|Causal-TCN;E1;E2;MLP-H;MLP-S;R1;R1_FIXED;R2;R2-M;R2-P;R2_FIXED|
|S3|3|1|0|0|1|R2|
|S4|3|1|0|0|1|R2|
|S5|3|1|0|1|0|R2|
|S6|6|1|0|1|0|E1;E2;MLP-S;R2|
|S7|9|1|1|0|0|E1;E2;R2|
|S8|13|1|1|0|0|Causal-TCN;E1;E2;MLP-H;MLP-S;R1;R1_FIXED;R2;R2-M;R2-P;R2_FIXED|
|S9|12|1|1|0|0|Causal-TCN;E1;E2;MLP-H;MLP-S;R1;R1_FIXED;R2;R2-M;R2-P;R2_FIXED|

原始7个有效配置×11方法的77组合中，恢复前已尝试50、缺27，其中共同B缺19、PVC缺8。新 E2/MLP-S 运行保留 No-decision/保护状态；相同配置连续保护失败后局部熔断，其他独立参考继续。新旧初始化分别记录，不能将其混合成统一正式排行榜。共同P面板原为S1/S2/S8/S9，尚无完整成功共同B面板。

**真实墙面与布料。** 已读取 54 份实际运行的 Native USD/模拟节点和200Hz机器人记录，输出 300 个时刻，审计异常 0。包含旧协议的诊断记录仅用于分层物理复核，没有混入新训练。名义平面X=0.720m、法向+X；实际碰撞前表面X约0.740/0.760/0.780m，实际间隙2.000/4.000/6.000cm。墙厚4cm、无旋转、metersPerUnit=1，碰撞与渲染使用同一Cube，已保存完整父级及世界矩阵。定义使用前表面，不是墙中心。

6cm R2 episode在探测开始23.505s、决策25.105s（1.600s）时，固定前端深度为2.914/2.283cm；提取的原生顶点最前端距墙3.086/3.635cm。右侧固定点与实际顶点支持的差约0.8mm，不能解释数厘米的剩余墙距。决策后最大固定点深度约2.961/2.310cm，停止命令后最大额外前进2.70mm。

最后一个不晚于决策的真实布料快照为25.100s，落后5ms；相对初始平面X分布 min/q05/median/q95/max约−2.640/−0.917/0.608/3.356/4.979cm，全局最小墙距约1.021cm。分区局部间隙、初始化原生网格、重力静置、探测前、决定、HOLD及撤回分别列在CSV。该历史配置初始褶皱幅度为0，未用rest mesh冒充后续模拟网格，也没有为了本次测量重新拉平布料。

**1.600s之前是否有信息。** 真实无墙/6cm匹配曲线在决策前已出现跟踪误差分化。左侧差值持续100ms超过0.005/0.010/0.020rad的起点约1.36/1.40/1.48s；右侧持续超过0.005rad约1.46s。两条件前0.5s关节位置最大差约0.00023rad，至1.6s上肢参考最大差约0.00178rad。R2当次概率0.001139，提交BLOCKED，停止命令25.120s，实测停止25.165s，撤回完成31.505s。这证明保存的合法本体历史里存在早于决定的差异，尚不能单凭这一对样本证明差异由墙体约束造成或可跨家族复现。

墙体 contact/rest offset 实际保存为5mm/0；布料材料厚度2mm。手及柔性体未显式保存 contact/rest offset，安装版本schema的默认是负无穷哨兵，由仿真按形状等因素选择，而不是零。旧运行未记录自动计算后的求解器数值，不能事后补成确定值。故1cm布料几何间隙既不是直接接触证书，也不足以排除求解器提前生成约束。5mm近邻和保守手包络始终未作为原生接触力证书。官方[107.3可变形体schema](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/physx_deformable_schema.html)及[接触报告限制](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/current_limitations.html)为接口边界说明；本机实际保存值及安装schema哈希见CONTACT_OFFSET_READBACK.json。

**新协议训练及公平比较。** 旧批2150dccb7996的55个checkpoint和源码全部通过SHA256复核。Experiment A自身的五初始化分类/联合训练尚未启动：当前不能拿计划中的65个拟合当结果。恢复队列已实现MLP-S/H、TCN、R1/R2-M/R2-P/R2、左右/双手/身体、正常响应残差及无动作消融；动作消融同时去除显式命令、可由q加tracking error重建的命令及reference progress，实际输入遮蔽验证已通过。获得Train及Validation各至少两个独立P/B家族后触发真实训练；统计量、阈值和单手选择不使用Test。尚无足够数据公平确定时序、双手、记忆或预测损失的独立收益。

**实际后续执行。** 沿用原14外层家族安排，先执行7个Train/Validation外层家族×4条件×2seed共56条完整有界独立参考，再执行已有裸墙/PVC/mesh/rail代理的参数化参考。1秒短参考只用于独立标签验收，不冒充完整预算历史。完整任务若因保守包络不确定性中断，只可使用首次保护前至少200ms、已有独立同配置真值绑定的真实前缀及mask；原失败仍为失败，不从保护直接生成B。新裸墙规则独立记录Native覆盖几何和干净回位，不要求危险撞墙；旧U记录不改写。S9新增2N·s/m、5N上限的参数化粘滞阻力，保存动态滑块位置；其实际可移动性仍待相应Native运行验收，未宣称已标定材料。

当前服务：`{'sim5090-expa-recovery-v4b': 'MainPID=0\nActiveState=inactive', 'sim5090-expa-recovery-v5': 'MainPID=2003760\nActiveState=active'}`。单Kit锁、资源保护、任务超时及配置局部熔断保留；账本累计保留，已用Native 448、本队列分配 449，没有重置旧438/439账目。每个新任务执行前追加登记。独立服务无需Codex会话持续等待；结束已实现的开发队列也不等于研究完成。Calibration、A2双向早停、R3和Test/Confirmation仍待前置真实结果，不存在已完成声明。

[几何视频](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/GEOMETRY_AUDIT_V2/HIDDEN_WALL6_ACTUAL_GEOMETRY_1080p.mp4) · [匹配曲线](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/GEOMETRY_AUDIT_V2/MATCHED_REAL_RESPONSE_CURVES.png) · [完整原始指标表](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/GEOMETRY_AUDIT_V2/ACTUAL_GEOMETRY_LANDMARKS.csv) · [响应分化时刻](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/GEOMETRY_AUDIT_V2/DESCRIPTIVE_PREDECISION_ONSET.csv) · [方法缺失矩阵](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/MISSING_METHOD_CONFIG_MATRIX_V2.csv)

视频为1920×1080、10fps、90帧、9秒，完成全文件解码及SHA256核验。展示同一真实episode的侧面/俯视几何、实际布料节点、手部顶点、墙前表面、保存概率、决定及停止时刻；是离线真实状态几何诊断，不是新物理运行或新增观测。旧全身机器人视频保留在原VIDEO_INDEX.md。PVC修复后的新完整通过视频目前没有可验收来源，不伪造。

恢复命令（先检查当前服务，勿重复启动）：

```bash
systemctl --user status sim5090-expa-recovery-v5.service --no-pager
journalctl --user -u sim5090-expa-recovery-v5.service -n 30 --no-pager
```

若服务已停止且没有活跃worker，在仓库根目录使用同一Python并以`queue.runtime_environment()`启动`scripts/round4070_g/recover_sim5090_experiment_a_v2.py`。任务ID、完整冻结输入及单Kit锁负责去重。精确可复制命令见RECOVERY_RESUME.sh；当前状态见outputs下RECOVERY_V2_CHECKPOINT.json及ORDINARY_SKILLS_CHECKPOINT.json。
