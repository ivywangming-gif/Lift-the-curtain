# Core V4：draw001 / draw002 墙6接触返回配对诊断

仅 Train 控制开发证据；协议 `CORE_V4_DOCK_40_Q06_HOLD80`，formal=false。只读200Hz原始状态/保护、10Hz布节点及失败瞬时全节点、已存在native库；未运行Kit/GPU/PPO，未改控制器/队列/collector，未操作后台draw3。

**结论：确认draw001首个撤回周期被共同速度门控置零；尚未证实其与交叠触发的因果关系，也没有证据证明无条件共同参考/索引bug。物理配置、seed和实际停靠状态共同变化，不能单独归因为布重或宽度。draw001仍为UNKNOWN，问题未解决。**

| 原始证据 | draw001 | draw002 |
|---|---:|---:|
| 面密度 / 宽度 / seed | 226 g/m² / 1.24 m / 7402 | 278 g/m² / 1.40 m / 7404 |
| HOLD→RETRACT事件 | 41.840 s | 42.260 s |
| 首个RETRACT控制周期 | 41.860 s | 42.280 s |
| 该周期合法FK表面最大速度 L/R | 0.5864/0.4456 m/s | 0.0211/0.0243 m/s |
| governor / alpha每臂减量 | 0 / 0 | 1 / 0.003268579 |
| 原始HOLD窗口布节点全局速度峰值 | 1.7668 m/s | 0.6777 m/s |
| RETRACT交接时关节负载比 L/R | 0.2167/0.2009 | 0.2103/0.2177 |
| 结果 | step8374 / 41.870 s保护停止 | 完整返回，L/R误差1.249/1.315 cm |

冻结代码 `scripts/round4070_g/sim5090_core_probe.py:275–308` 对双手、进退共用 `clip(min((.13-max(vx))/.07,(.32-max(vnorm))/.14),0,1)`。draw001在41.78–41.86 s任务参考与alpha无跳变；首次撤回周期被速度反馈置零，故阶段名RETRACT不等于已命令撤回。低层反馈和电机target仍工作。draw002的alpha减量与公式逐周期一致（完整数值在JSON）。这是状态触发的共同实现机制；未证明违反注册协议，也未证明改门控即可安全消除此例，冻结控制器不修改。

失败精确配对：`left_rubber_hand`（body37），布面701=节点[364,390,389]，step8374、41.870 s（事件后30 ms）。离线重算包络witness **5.342370 mm**；world坐标[0.769618,0.133748,1.099447] m，最近包络plane4，world法向[0.934331,-0.211093,0.287167]。保守hull上最大内距LP为5.499376 mm。原native闭合三角边界最近face60，条件距离同为5.342370 mm、winding=+1，故不能直接断言只是URDF包络误报。native记录面存在0.573360 mm凸性不一致，`exact_intersection_allowed=false`；上述距离**不是认证PhysX精确穿透深度**，维持UNKNOWN，不放行。

交接前已出现不同动力状态：draw001左手link侧向速度从HOLD起始+0.2278 m/s变为交接时−0.3612 m/s；其交接时native表面速度与布节点速度峰值见JSON/图。布全局峰值1.7668 m/s发生41.840 s、node365（相邻701面，但非其顶点）。draw002交接时两手link速度约0.02 m/s。draw001最后布全节点10Hz帧41.800 s→失败41.870 s，node390平均vx=−0.0330 m/s，而node365平均vx=+0.0119 m/s：是混合局部运动，不能把全局峰值解释为整块布向机器人回弹。200Hz布日志不含逐节点速度向量，不能认证瞬时冲量或接触力。负载比为关节effort/limit，未用普通地面global contact或scheduled force_truth作布接触证据。

初始化源SHA相同（v65稳定站姿），实际并非同一PhysX中间态。最早root yaw为−6.2328/−6.2268°；ADVANCE前实际root x=0.334059/0.319384 m，相差14.675 mm；双手对x=.72平面深度为[−79.946,−82.845]/[−96.066,−96.461] mm，draw001提前约16.1/13.6 mm。最终合法投影L−R为0.999/1.492 mm，合法heading误差1.294/2.072°；实际root yaw为−0.937/−1.152°。两者坐标框架不可混用。各自冻结trim与全waist反馈状态已原样收录JSON，不能把初始已对齐等同于接触中始终对齐。

保护证据：draw001已检查8373个先前帧，第8374帧触发UNKNOWN；draw002全部9968个样本无此项失败。均无speed/stretch/attachment布保护触发。V2手速跨越旧阈值属于既有诊断，不冒称本轮新增或被绕过的保护。失败`phase_elapsed=25 ms`与事件到失败30 ms之差来自capture使用`elapsed+1`、phase_elapsed用`elapsed`的5 ms记账差，并非参考提前撤回。离线证据不能证明连续时间安全。

证据目录：
- draw001：`/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue/ordinary_core_v4_draw001_q06_h80_BI_B_WALL_06CM_d040_probe_s7402`
- draw002：`/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue/ordinary_core_v4_draw002_q06_h80_BI_B_WALL_06CM_d040_probe_s7404`
- native库：`/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json`
- `CORE_V4_CONTACT_RETURN_DIAGNOSIS.json`含原始输入SHA、chunk校验、逐控制周期门控复算、精确witness和初始化/停靠快照；`CORE_V4_CONTACT_RETURN_DIAGNOSIS.png`为配对时间曲线。

后续判断限于Train/dev：保留该失败配置与完整原始终止帧；后续版本修正应在现有研究授权内，先用Train/dev配对验证区分返回门控停滞与实际接触形变。当前不建议据这两个混杂样本修改冻结控制器、保护、阈值或标签。
