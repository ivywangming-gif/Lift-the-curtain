# 站立式双手探测最终修订：真实执行结果

数据快照：2026-11-30T09:06:44.663482+00:00。基于原本地提交 ebdbe79；原 FALCON、0.77 m绝对高度命令；新增PPO更新0。

**Stage 1尚未通过，研究未完成。** 本轮有14次真实步进运行、41,431个200Hz物理步；另有18次零物理步启动故障。3次完成动作程序（两个空场和一个普通无墙帘幕），不等于3项完整能力认证。自主停靠、刚板安全停止撤回、左右不对称重复稳定性仍未闭合。

## 真实工作空间与站位

|匹配空场|左/右固定前端实际行程|骨盆X变化|骨盆Z变化|
|---|---|---|---|
|旧初姿|9.96/10.70 cm|-2.13 cm|+2.45 mm|
|增加弯肘余量|10.81/11.93 cm|-1.97 cm|+2.59 mm|

新初姿通过合法FK把参考掌心设置为约[0.34,±0.20,0.34]m，初始肘角约0.683rad，保持原最终参考。实测增益仅0.85/1.23cm；**没有证明双侧12–15cm工作空间**。两次空场探测期间实际骨盆均值约0.750m，命令为0.77m；小幅后移和抬高可接受，没有为精确0.77m训练。

受控帘幕站位从新空场13.5s真实记录提取，保存q/qdot/q_cmd、根姿态和速度的来源哈希。运行仍保留原reset的±0.002rad关节扰动，不能说运行状态与来源逐字节相同。初始化历史采用首帧重复5次，不是完整恢复原控制历史。来源当时高度命令0.77m，新程序又从0.75m开始并在6s后缓升，这仍是待修正的初始化命令不一致，不能排除其对早期瞬态的影响。

新站位相对初始布面左/右固定前端间隙约1.55/7.39cm。记录根朝向及实际手部几何造成两侧世界X间隙不等；左腕是限制非手部包络，而不是膝盖。普通无墙前伸期间，膝盖距初始平面最小约24.2cm，非手部约1.89cm；右手领先非手部包络最小仅约4mm（10Hz审计）。因此不能宣称双侧都有充足碰撞裕量。

普通无墙帘幕完整试验：固定前端实际前进11.27/12.62cm，最大初始平面后深度10.01/5.26cm，骨盆后移1.02cm、抬高2.63mm。右侧仍未覆盖8–10cm深度。撤回后手部间距约39.8cm，末3s骨盆漂移不足1mm。布料节点相对探测前最大运动约12.25cm，原生布料保护检查7004次无失败；有真实形变及同步机器人响应，但粗网格最近节点距离不是精确接触证明，也没有全身通行标签。

[工作空间实测曲线](STANDING_WORKSPACE_REVISION_V62.png)。空场虚拟平面不代表障碍接触，受控站位全部标记CONTROLLED_INITIAL_STANCE，未冒充RGB-D自主停靠。

## RGB-D：源级修复有效，停靠仍未通过

已删除额外speed×墙钟image_age：当前间隙只经编码器/IMU里程计传播一次；停止阈值由未来制动、未来控制延迟、不确定性及目标间隙组成。同步暂停推理不虚构物理位移。旧保存帧的反事实复算保留显式速度假设，不能当作新制动成功。真实STOP—停稳配对没有新增成功区间，不能用期望步速代替实际制动位移。

实际机载采集180帧：DINO/SAM定位1次、局部深度跟踪179次，当前正面有效179/180。暖态处理延迟中位60.7ms，P95 96.3ms；实际墙钟更新4.39Hz；物理采样间隔中位0.040s。独立深度平面误差中位1.29mm仅是本机理想仿真评价，不代表真实视觉精度。

但该次在17.305s接近阶段触发表面速度保护，尚未进入BRAKE。左/右表面世界X绝对速度峰0.317/0.248m/s，左手合速度0.353m/s；原X上限0.20未变。最后决策当前间隙15.412cm，停止阈值15.102cm，下一步已被保护截断；0.22m/s普通行走指令和手部旋转/步态速度在15cm近场区的兼容性尚未解决。不能把它报告为停靠距离已解决，也没有本次真实制动距离或停稳后剩余行程。

实际V62前的跟踪器只用平面残差，尚未限制在目标区域。队列结束后已补目标3D可见区域约束，保留自体像素排除、退化重定位及0.30s有效期；在原180张真实帧上，初始化后179/179张可离线跟踪。此V63修改**没有新Native动作复验**。帧龄元数据也已区分采集间隔与物理帧龄；旧记录不改写。本次在线删除自体像素数为0，不能据此证明严重遮挡时过滤有效。

[延迟复算](RGBD_DELAY_RECOMPUTE_V60.json)、[真实保存帧ROI复验](RGBD_ROI_REPLAY_V63.json)、[未执行源修订状态](STANDING_POSTRUN_FIX_STATUS_V63.json)。Fabric相机XForm读回存在旧值，编码器躯干FK误差约10⁻⁸m级；不把旧XForm误差当成外参已经失败或已通过硬件认证。

## 刚板与不对称条件：失败位置和具体问题

旧四个失败窗口已核对原始SHA256，并按实际关节名称对齐。旧v44左固定/刚板发生在extend，v53刚板和v54左固定发生在retract。0.5s窗口中，旧刚板左臂tracking峰约0.232rad、旧撤回约0.209rad；撤回时参考步变已经很小，但Actor/PD及手部旋转仍可产生瞬态。旧记录没有触发后样本和完整原生表面速度，有限差分未复现每个保护峰，不能伪称已确定唯一因果或认定求解器错误。此前派生绘图的关节排列方向有误，本轮按名称修正分析；原控制映射和原始证据均不改。

本轮实际控制修订：上肢PD目标slew从1.0降到0.25rad/s；已有手部参考0.15rad/s保持不变；受阻侧冻结自己的参考，另一侧可继续；双侧受阻才整体保持0.20s并连续撤回。关节、力矩、0.20m/s世界X、0.50m/s合速度及5mm检查均不放宽。

|新试验|实际终止时刻/阶段|结果|
|---|---|---|
|standing_v61_E4_rigid|5.61s / settle|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v61_E4_left_fixed|19.650000000000002s / extend|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v61_E4_right_fixed|0.67s / settle|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|

刚板的实际USD前表面是0.70m，初始化却按0.72m布面检查。来源几何加0.46m站位使左手初始超出板面约4.4mm；这次刚板结果是初始化无效，不是可靠受阻撤回试验。队列结束后的V63源码已加入实际障碍前表面间隙检查（要求有原生包络来源且至少10mm），会拒绝这次错误初始化；0.49m站位的计算间隙约25.6mm只是离线候选，未开展Native复验。不能把布面合同当刚板合同。左右固定帘幕的自重下垂及接触动力学也明显不同；本轮左固定仍在extend触发X速度0.2046m/s，右固定在0.67s初始化稳定阶段触发左手表面X速度0.2338m/s，尚未进入正式探测。

原生v+ω×r分解确认表面速度并非掌心或link速度的同义词：右固定失败左link X约−0.0900m/s，加旋转贡献−0.1438后为−0.2338；2cm墙失败约−0.0785加−0.1248为−0.2032。4cm墙前伸失败约+0.1369加+0.0679为+0.2048。0.20上限继续有效，没有用较低的中心速度抹去越界。

因此：普通帘幕及空场程序通过，刚板/两种不对称条件的安全停止撤回仍未证明；3N/0.5N镜像及重复验证本轮未完成。没有据此要求追加PPO，也没有使用checkpoint192。

[旧失败窗口曲线](STANDING_FAILURE_WINDOWS_V60.png)、[窗口原始数值及限制](STANDING_FAILURE_WINDOWS_V60.json)、[真实USD复核](STANDING_SAVED_USD_AUDIT_V62.json)。

## 隐藏墙：首次匹配物理证据

外层布料、拓扑、初始状态来源、参考、seed7130及主求解器配置匹配。4/6/8cm和无墙在探测开始时q、q_cmd及根状态实际相同，探测前也没有观测到差异；墙距未作为动作输入。2cm条件自初始化即分化并提前失败，不纳入有效机制比较。

|条件|实际步数|保护终止|左/右已观察最大前端深度|左手位移相对无墙首次持续分化|
|---|---:|---|---|---|
|nowall_control|7004|完整前伸/撤回，无保护错误|10.01/5.26 cm|—|
|wall02|3|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|未进入探测|—|
|wall04|3215|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|0.94/-2.05 cm|1.440s|
|wall06|3538|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|6.00/2.00 cm|2.165s|
|wall08|3820|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|8.00/3.42 cm|2.925s|

上表分化是事后描述：固定5mm位移差持续0.10s，不是训练分类器或预注册检验。4/6/8cm左tracking差异约1.525/2.205/2.925s开始；单组数据已显示墙对合法本体反馈有影响，**不等于可重复可泛化的通行判别结果**。8cm并非完全无影响：左手已到8.00cm并出现误差；右手只到3.42cm，不能声称右侧直接探测到8cm墙。

2cm在0.015s速度保护停止，尚无布料10Hz记录。6/8cm在17.690/19.100s由OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN停止，内包络证据约5.006/5.187mm。这是未能排除超容差穿透的保守几何结果，不是已证明深穿透，也不能删去保护继续或改成BLOCKED。6cm发生在hold，8cm已开始retract，安全卸载仍需修复。所有墙条件均有删失，没有补齐失败后的曲线，也没有生成监督标签。

4cm位移分化时effort还未达到本轮描述阈值，不能说仅靠effort即可判断。身体零运动指令去除了主动步态，但接触导致骨盆前移约1.76/3.91/3.12cm；没有站立—行走的匹配频谱实验，尚不能定量声称周期干扰已减少。

[无墙与4/6/8cm真实响应曲线](HIDDEN_WALL_RESPONSE_REVISION_V62.png)。当前只支持继续有限机制验证，尚不足以冻结R1–R3的数据执行器。

## 逐运行与资源、证据

|真实步进运行|步数|状态|
|---|---:|---|
|standing_v58_E3_rgbd_tracked_dock|3461|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v58_E4_left_fixed|1|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|
|standing_v58_E4_normal_curtain|1|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|
|standing_v58_E4_rigid_board|2|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v60_E1_baseline_empty|7600|MOTION_PROGRAM_COMPLETE_NOT_STAGE_CERTIFICATION|
|standing_v60_E1_flexed_empty|7600|MOTION_PROGRAM_COMPLETE_NOT_STAGE_CERTIFICATION|
|standing_v61_E4_left_fixed|3930|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v61_E4_right_fixed|134|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v61_E4_rigid|1122|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v61_E5_nowall_control|7004|MOTION_PROGRAM_COMPLETE_NOT_STAGE_CERTIFICATION|
|standing_v61_E5_wall02|3|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v61_E5_wall04|3215|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v61_E5_wall06|3538|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|
|standing_v61_E5_wall08|3820|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|

32次新增计费尝试中，V57错误地把checkpoint=None序列化为字符串，造成15次零步故障；修复后V58空场初始化访问缺失asset又造成3次零步故障。均为本次实现失误，全部日志和账目保留，不能算真实物理实验。其余14次共41,431步，含3次仅1/1/2步的初始化物理失败。它们也不能算有效技能试验。

32次额度已全部使用：累计163/163（原131保留），PPO仍1418/1472，剩54未使用。登记工具曾先自动生成161上限事件，后追加155纠正事件；这个非单调登记错误原样保留并单独对账，不静默改历史、不重新给失败调用发额度。**没有超过负责人24+8的本轮上限，也没有自动扩预算。**

真实物理运行GPU峰约12370MiB、RSS峰7780MiB；最低可用RAM约25939MiB、磁盘约875.1GiB。单Kit、GPU24GiB/RSS36GiB及其他原资源保护未放宽。新失败均按分支隔离；本轮没有再次SIGSEGV，不代表历史崩溃根因已解决。

14次原始200Hz记录分块SHA256全部匹配，来源快照V60–V62全部匹配，原56个dirty场景文件SHA全部保持，冻结ONNX仍为8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0。旧trial/模型和已有未提交改动均未纳入本次提交。原预算之外没有正式数据采集或学习算法训练。早期runner仍更新过全局派生LIVE_STATUS_ZH.md和BASELINE_VS_ADAPTATION.csv，之后已改为带版本的路径；没有介入前快照，不能声称这两个既有未跟踪派生文件的原字节保持。这些文件现状保留、未纳入提交，也不作为冻结证据。

[完整实际结果与原始路径/哈希](STANDING_FINAL_REVISION_RESULTS_V62.json)、[预算对账](STANDING_BUDGET_RECONCILIATION_V62.json)。只读USD重开使用本机USD库，不启动Kit或PhysX；远程装饰地面及已有相机/IMU视觉引用的组合警告另存，不能当成所有资产完整离线可重开的证明。

## 当前队列与准确恢复

服务已正常结束，状态`FINITE_QUEUE_ENDED_SKILLS_NOT_AUTOMATICALLY_CERTIFIED`；最后心跳2026-11-30T08:46:00.427743+00:00。活动PID无，checkpoint中保留的历史PID不是活进程；remaining_jobs=[]；research_complete=false。

当前不存在可直接续跑的新物理任务：所有已登记ID已处置、额度耗尽。重新启动原服务会跳过这些ID，不会重做旧失败或产生新试验。下一次只需针对实际前表面和初始化命令一致性、正常接近与近场速度区间兼容、接触卸载三个具体问题建立有界新ID及对应增量预算；不是补签名或重建研究计划。最少先做匹配空场/刚板启动，再复验一次RGB-D制动，随后才补2cm及不对称。

```bash
cd /home/ivy/curtein/round4070-g-5090
python -c "import json; s=json.load(open('outputs/round4070_comprehensive_traversability/sim5090_skills_v1/PROGRESS_CHECKPOINT.json')); print({k:s.get(k) for k in ['status','heartbeat_utc','current_job','remaining_jobs','research_complete']})"
systemctl --user status sim5090-falcon-skills.service --no-pager
# 只有新增独立ID和合法增量预算登记后，才会有新的物理工作：
systemctl --user start sim5090-falcon-skills.service
# 离线重现报告（不会启动Kit）：
PYTHONPATH=scripts/round4070_g:. /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_standing_revision.py
```

代表视频仍4/8；没有新的“完整接近—停靠—探测—撤回”成功episode，本轮未新增MP4。原视频及失败诊断不改写、不拼成假成功。Stage2开帘PPO和正式56场景监督队列仍暂停；当前不需要行政审批，阻塞是具体技术问题及已耗尽的本轮有限调用预算。保存本地scoped commit，不push。
