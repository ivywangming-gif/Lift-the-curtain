# 站立式双手探测：启动、对齐、接触撤回与RGB-D实际修复结果

快照：2026-11-30T10:22:02.598684+00:00；承接e1b5367。原始FALCON，Isaac5.1/Lab0.48不变；新增PPO更新0，正式监督episode0。
本轮实际完成21次有物理步运行，134,798个200Hz步；零物理步启动故障0次。12次无保护且程序结束。程序结束不能证明实际撤回成功，当前仍不认证Stage1。

## 已修复和已证实

- 旧32次中的18次零步失败按原failure.json逐项归类：15次字符串None被当作checkpoint路径，3次空场错误访问asset。保留全部证据；CLI现拒绝非法checkpoint，空场独立初始化，Native启动前核验参数、导入、源状态哈希和原生初始化间隙。独立服务增加零物理步熔断，不自动反复重试相同错误。
- 两个空场真实校准完成7600/9200步。把根yaw、waist及实际跟踪偏差纳入上肢参考求解，固定真实凸包顶点，避免可变AABB/平均点冒充前端。V64初始左右X差约1.1mm（旧约58mm），固定点距实际凸包前沿约0–1.8mm。没有旋转或抬高根节点冒充控制。
- V65取V64的13.5s真实q/qdot/q_cmd/upper/root状态作为来源；仍保留标准reset微扰和重复首帧历史限制。初始化高度命令统一0.77m。实际骨盆仍约0.744–0.748m，不声称精确实现0.77m。
- 新受控布面站位0.420m，刚板0.440m，均按真实原生包络及板前表面0.700m留下约25.25/25.92mm初始手部间隙；非手部更靠后。旧刚板4.4mm重叠保留为无效初始化。

## 接触停止和撤回：程序状态与真实运动分开

V65刚板走完程序但手一直贴在x=0.700m，最终tracking约0.24/0.27rad。它不是撤回成功。2/4/6/8cm墙都进入探测并在STOP后的撤回阶段触发表面速度保护；不再是旧2cm墙15ms初始化失败。参考冻结后Actor残差仍可重新装载PD弹性误差；旧关节插值返回也不能保证末端向后。
本轮先限制受阻侧实际PD目标并卸载，继而增加编码器FK的有界笛卡尔撤回。V68刚板虽脱离，但取消静止PD跟踪偏置使双臂明显下垂，不能接受。V70保留13–14s实际静止支撑偏置仍不足：每步把PD参考重置到encoder附近形成弱弹簧。V71改为有界积分笛卡尔PD参考，保持0.15rad/s目标slew及相对当前关节的0.12rad抗积分饱和范围，并在停止卸载时保留静止支撑偏置；实际结果仍按表格独立判定。未放宽0.20m/s世界X、0.50m/s合速度、关节/力矩或5mm保护。
独立实测撤回检查：standing_v63_E1_aligned_empty, standing_v64_E1_native_tip_empty, standing_v65_empty_pair, standing_v65_right_fixed
检查要求双手世界系后退至少20mm、撤回阶段手部高度损失不超过100mm、全过程相对安静姿态手高偏移不超过150mm、tracking不超过安静基线+0.05rad且全程无保护；这只是动作诊断，不是全身通行标签。V71空场无硬保护，但右手高度偏移约20.8cm，已隔离其控制分支；尚未启动的standing_v71_rigid_servo明确标记DEFERRED_ACTUAL_CONTROLLER_QUALITY，不计真实运行。

|真实任务|物理步|终止(s)|程序结束|实际撤回检查|保护原因|
|---|---:|---:|---|---|---|
|standing_v63_E1_aligned_empty|7600|38.000|True|True|无|
|standing_v64_E1_native_tip_empty|9200|46.000|True|True|无|
|standing_v65_empty_pair|8604|43.020|True|True|无|
|standing_v65_left_fixed|8248|41.240|True|False|无|
|standing_v65_nowall|4976|24.880|False|None|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v65_right_fixed|8604|43.020|True|True|无|
|standing_v65_rigid|6536|32.680|True|False|无|
|standing_v65_wall02|3330|16.650|False|False|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v65_wall04|3605|18.025|False|False|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v65_wall06|3874|19.370|False|False|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v65_wall08|4126|20.630|False|False|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v66_rgbd_brake_probe|3867|19.335|False|None|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v67_empty_bounded|8248|41.240|True|False|无|
|standing_v67_nowall_bounded|6728|33.640|False|False|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v68_rigid_encoder_retreat|6536|32.680|True|False|无|
|standing_v68_wall02_encoder_retreat|3431|17.155|False|False|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v69_rgbd_brake_margin|10788|53.940|True|False|无|
|standing_v70_empty_bias|8248|41.240|True|False|无|
|standing_v70_rigid_bias|6536|32.680|True|False|无|
|standing_v70_wall02_bias|3465|17.325|False|False|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v71_empty_servo|8248|41.240|True|False|无|

## 隐藏墙匹配机制

无墙与2/4/6/8cm保持外层几何、材料、拓扑、同一来源状态、seed7210与参考一致。V65探测前q逐字节相同；实际PD目标在响应后会分化，表格记录首次分化，不能把后续差异全部归为开放环物理因果。分析仅使用共同的保护前时间窗，不补齐未来数据。
预先固定差异标准：手部X差5mm、tracking差0.03rad、effort差0.10上限比例，持续100ms。V65右手5mm差异首次在探测后约1.705/3.025/4.040/5.020s出现（2/4/6/8cm），体现墙距相关响应；这是单配置探索证据，不是最终标签或方法比较。
真实USD墙前表面分别为0.740/0.760/0.780/0.800m，板contact/rest offset为5/0mm。布料/手部未显式写入offset，不能把缺省值视为零。局部节点和手部之间存在约2cm有效接触间隔；2cm墙可在手端仍位于初始布面前时就受约束。原生运行时有效接触壳厚尚未完全读回，不能将名义墙距直接等同手指接触深度。
[匹配曲线](HIDDEN_WALL_MATCHED_V65.png)；[匹配数值](HIDDEN_WALL_MATCHED_REPAIR.csv)；[原始保护及哈希](STANDING_REPAIR_ACTUAL_RESULTS.json)。

## RGB-D真实复验

V66保留时间补偿修复、目标ROI和FK自体排除，原策略请求0.12m/s接近（不是旧0.025m/s连续爬行）。233帧后在19.335s、APPROACH自由空间触发右手表面X速度0.2738m/s，未进入制动。最后视觉间隙15.26cm、预测停止阈值11.89cm，说明近场保护先于下个视觉/控制决策发生。
V69据此使用20cm提前制动边界；完全停稳后仅手臂补足，停止阶段不恢复极低速下肢探测。实际制动、视觉延迟、间隙及是否最终完成见下表；未达到轻触则明确保留缺口。

- standing_v66_rgbd_brake_probe：帧233；处理延迟中位/P95=0.06936772633343935/0.10668325212318448s；墙钟FPS=4.2660278619532175；轻触或双侧30mm以内=False。
- standing_v69_rgbd_brake_margin：帧668；处理延迟中位/P95=0.11099678231403232/0.27530582719482477s；墙钟FPS=2.4869348075633515；轻触或双侧30mm以内=False。
  - STOP 14.180s，停稳15.960s，身体制动X位移0.0134m，停稳双手间隙[0.7759156823158264, 0.7956044673919678]m。
  - STOP 21.840s，停稳23.900s，身体制动X位移0.0324m，停稳双手间隙[0.18133103847503662, 0.17642462253570557]m。

## 视频、资源与续跑

[本轮1080p多视角视频索引](STANDING_REPAIR_VIDEO_INDEX.md)。59.2秒，592帧逐帧解码通过，黑帧0，代表视频05/最多8；实际10Hz同一步机器人+布料记录，不插帧、不重新随机仿真、不伪造端到端动作或模型预测。每段明确标注独立episode、实际完成或保护原因。
实际物理运行采样GPU峰值最大12372MiB，RSS最大7868.3MiB；24576MiB GPU、36864MiB RSS、可用RAM>=4096MiB、磁盘>=80GiB限制不变。
账本旧163保留。本轮按实际故障版本最多登记22条物理任务及1次渲染，累计上限186；当前已登记上限186。表内仅计真实执行；未启动/隔离不计运行。原PPO1418/1472不变。所有增量与未启动修订见恢复checkpoint，不重置历史。
当前服务状态FINITE_QUEUE_ENDED_TECHNICAL_LIMITATIONS_RETAINED，当前None，剩余[]。有限队列结束与研究完成严格区分。
正常中断后的精确续跑命令：`systemctl --user start sim5090-falcon-skills.service`。它只调度未处置ID；队列结束后该命令不增加试验，也不重跑失败。查看：`systemctl --user status sim5090-falcon-skills.service --no-pager`。原始状态为outputs/round4070_comprehensive_traversability/sim5090_skills_v1/PROGRESS_CHECKPOINT.json。
56个预先dirty场景文件与本轮前哈希全部相同；冻结ONNX哈希8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0不变。原始trial/失败/旧报告未改写，R1–R3、M0–M6及正式采集仍保留暂停，未push。

尚不能据此恢复大规模监督采集或开帘训练。具体技术缺口：隐藏墙接触后的安全撤回仍失败；新笛卡尔撤回的持臂高度不合格；视觉提前制动虽完成但停稳后约18cm、前伸后仍约6cm间隙，未达到轻触；原生有效接触壳厚尚未完整读回。原FALCON不是已被证明必须重训，当前不增加PPO。实验控制分支保持隔离，所有失败不转为BLOCKED。
