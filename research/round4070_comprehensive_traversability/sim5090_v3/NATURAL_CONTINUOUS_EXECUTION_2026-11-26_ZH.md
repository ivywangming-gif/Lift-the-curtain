# SIM5090 V3：自然双手连续探测实际执行记录

状态：进行中。原有 56 场景、冻结 FALCON ONNX、E1、V2 的 400 条数据与模型未改动。旧固定站位采集队列已停止；本记录中的 `natural_continuous_v4` 是 V3 内独立版本的动作适配入口，不是新场景矩阵。所有结果来自 RTX 5090 上的 Isaac 虚拟 G1。

## 首条完整实际流程与视频

普通布帘运行 `BI_A01_BASIC_CLOTH_s0001_naturalv4_d500_h1050_e035_a120_p120_src5d0f7e8d_execf6ae782b`：Native USD 创建并重开，记录 **44,279 个 5 ms 物理步**。G1 从初始帘面前约 5 m 接近，胸部高度抬臂，保留屈肘，双手接触并使布帘形变，保持前伸随身体推进。独立后续动作进展不足后停止、撤回、后退、绕行，最终到达帘幕后约 2 m 的 PointGoal。

这是 **未认证直接通行后的绕行成功**，不是 PASSABLE 或 BLOCKED 标签。`path_result=DETOUR_POINTGOAL_REACHED`，`hard_stop=null`。原始数据、布料节点、实际控制命令、USD 和源码快照均保留。

- [完整侧面视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_A01_BASIC_CLOTH_s0001_naturalv4_d500_h1050_e035_a120_p120_src5d0f7e8d_execf6ae782b_render5182c510/side.mp4)
- [完整正面视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_A01_BASIC_CLOTH_s0001_naturalv4_d500_h1050_e035_a120_p120_src5d0f7e8d_execf6ae782b_render5182c510/front.mp4)
- [双手接触近景](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_A01_BASIC_CLOTH_s0001_naturalv4_d500_h1050_e035_a120_p120_src5d0f7e8d_execf6ae782b_render5182c510/hand_closeup.mp4)
- [原始运行摘要](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/raw/BI_A01_BASIC_CLOTH_s0001_naturalv4_d500_h1050_e035_a120_p120_src5d0f7e8d_execf6ae782b/summary.json)
- [实际动作与导航曲线](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/natural_progressstop_full_video_qa/actual_motion_and_navigation.png)
- [1080p 三视角合成完整视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/natural_progressstop_full_video_qa/actual_cloth_full_system_1080p.mp4)：2214 帧、221.4 秒、10 Hz，无黑帧；第四格为明确事后分析的真实运动曲线，未伪造模型预测。

三视角均为 1280×720、10 Hz、2214 个可解码帧、221.4 秒，H.264；三路黑帧数均为零，文件 SHA256 已保存于视频目录的 `video_quality.json`。这是同一物理运行的同步机器人与布料节点记录回放；渲染不推进物理，无插帧，不冒充 30 Hz 物理观测。已人工查看抬臂、接触和推进帧。正面存在真实布帘遮挡，侧面及近景用于观察双手。没有叠加未计算的模型预测。

## 实测动作与保护

近场探测阶段左右手 FK 最深分别在初始平面后 99.985 / 98.011 mm；该值使用 rubber-hand link 原点及固定世界 +X，不使用旧 AABB 前沿。手臂抬到约 1.0–1.05 m，正常平衡时身体高度约 0.74 m。首次判断后的独立后续动作与绕行不属于 100 mm 近场探测，也不进入首次判断输入。

撤回阶段左右手在身体坐标中分别后移 152.7 / 139.9 mm，末端指令回中立，实际最大跟踪误差 0.0971 rad。[撤回核验](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/natural_progressstop_first_goal_retract_v2.json)通过。旧摘要中 `retract_return_verified=false` 是旧固定站位阶段名判据的结果，不能代表本次已执行的撤回；没有回写原始摘要。

该运行最大倾角 0.0816 rad。布料节点速度峰值约 0.755 m/s、边伸长比峰值约 1.0401、顶部 attachment 位移峰值约 0.0902 mm。在线 5 mm Native 几何保护检查 27,394 个样本，无失败；这是采样安全检查，不能解释为连续时间的零穿透证明。左右手局部形变邻域候选样本 5695 / 5837，仅表示真实局部几何与形变证据，不是精确接触数量或测力。

资源采样峰值 GPU 5063 MiB、进程 RSS 4522.7 MiB；资源采样间隔 200 步，不能称为连续峰值。当前独立诊断每次最多 60,000 步、900 秒墙钟，视频另限 900 秒；显存上限 24,576 MiB、RSS 上限 36,864 MiB、可用 RAM 下限 4096 MiB。预算与配置写入新队列，不重置 V5/V6 账本。

## 已解决的具体问题

1. 原先手位偏低、世界系进展不足：已采用自然屈肘的胸部参考姿态、提前抬臂、近场步行及有界 IK 修正，并取得上述真实交互。三个姿态的早期比较受到横向站位漂移干扰，尚不能声称所选姿态最优。
2. 旧 AABB 前沿虚高：新动作改用固定方向的真实 link FK。旧试验不改写。
3. 阶段转换重启撤回时钟、重新抬臂引发力矩异常：撤回时钟持久化，并在新 DECISION 记录当前参考。刚板旧失败保留，当前版本正在回归。
4. 绕行横移时参考 X 跟随身体漂移：改为保持绕行起点 X。
5. 未认证布帘后续动作长期原地推进：加入 6 秒进展不足停止，随后平滑撤回、后退、绕行。没有把该情况标成 BLOCKED。
6. RTX 透明布料只显示线框：视频派生渲染使用不透明表面和同一真实节点状态，源 USD 不变。早期透明诊断视频仍保留。
7. 控制事件时钟与 PhysX 绝对时钟相差约 15 ms：派生分析按原始步号匹配；首次按绝对时间最近邻得出的不完整撤回诊断保留，由新版本核验纠正。新输入导出明确写出两种时钟与排他 cutoff。

关节真实位置、速度、力矩限制未提高；冻结 ONNX 未改。新动作对正常横向步态的手部速度保护采用独立版本：世界法向 0.20 m/s、合速度 0.50 m/s，横向 0.35 m/s 记警告。该版本及理由在每次原始配置中保存，不能与旧限制下的试验混计。

## 正在执行与尚未完成

队列 `v4_natural_progressstop_representative7` 已完成 **5 / 7 个实际尝试，其中 3 个完整动作成功、1 个未认证撤回、1 个崩溃隔离**，随后为采用已登记的新动作版本保存了剩余任务。已报告准确主循环步数共 **140,240**，另有重帘至少 5000 个保存步，不能将其最终步数写成零。普通布帘的完整三视角视频已通过；刚板已完成 31,452 步，Native USD 重开、441 条 Native 手部接触样本、278 条非零机械力样本，最大手部传感器力约 33.09 N、最大倾角 0.0825 rad，`hard_stop=null`，接触后停止并绕行到 PointGoal。之前阶段转换的力矩故障没有在本次刚板回归中复现。刚板[侧面](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_A02_RIGID_BOARD_s0001_naturalv4_d500_h1050_e035_a120_p120_src5d0f7e8d_execf6ae782b_render5182c510/side.mp4)及另两视角各 1573 帧、157.3 秒，三路解码均通过、无黑帧。

重帘子进程返回 -11（SIGSEGV），最后 stdout 记录到仿真 26 秒的远距离接近阶段。已保存至少 5000 个完整原始步，最后一个分块全为有限值、布料节点速度峰值约 0.00142 m/s；最终准确步数未知。Native 日志无可用崩溃栈，Python 60 秒看门狗采样停留在 `sensor_base.py`，它不能作为根因证明。[崩溃证据与原日志 SHA256](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/heavy_approach_crash_src5d0f7e8d/evidence_v1.json)已保存；不生成完整视频或标签。

8 cm 隐藏墙随后完成 **42,724 步**，保持双手前伸进行有保护后续动作，进展不足后 STOP、撤回、后退、绕行到 PointGoal，无硬停止。左右形变邻域候选样本 4048 / 4110；176 条 Native 接触点记录均为零力，不能声称手直接撞墙或据此赋 BLOCKED。[侧面视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_B_WALL_08CM_s0001_naturalv4_d500_h1050_e035_a120_p120_src5d0f7e8d_execf6ae782b_render5182c510/side.mp4)及另两视角各 2137 帧、213.7 秒，解码通过、无黑帧。

队列曾在两次健康运行后以 `CHECKPOINT_NOT_COMPLETE` 收尾；旧日志不包含停止来源，不能确定是启动数限制还是外部停止请求。已按 SHA256 保存该状态，明确恢复剩余五项，未重复两个完成的 episode。单条件失败隔离；资源问题全局停止。最新状态以 [队列 state.json](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/queues/v4_natural_progressstop_representative7/state.json) 为准，不把剩余任务当成已运行。

本轮新增自然动作的正式监督 episode **0 / 2120**，M0–M6 新训练 **0**。已实际导出普通布帘 3700 个、刚板 1165 个抬臂至首次判断前的 200 Hz 同步样本，各有 196 个合法输入特征，包含 q/qdot/q_cmd、tracking error、effort proxy、左右 FK/速度、身体 IMU、运动及执行命令。只使用可见障碍估计，排除真实平面、隐藏墙、接触真值和所有未来记录。覆写未来数据及禁用真值字段后，输出逐字相同。它们是未标注诊断历史，**不能代替独立左右通行结果**。

尚需完成当前代表条件、可运行场景覆盖、连续动作下独立左右后续结果核验，再采集有监督数据及完成统一 M0–M6 比较。旧 V3 的 40 份固定站位导出、32 条结果监督候选、18 个配置均单列，不抵扣新目标。当前没有证据支持选定主方法或备选，也没有经校准的在线学习判断。

移动门需另行接入实际门碰撞体保护，不能按“无布料、无静态墙”当空场运行。旧 6 cm 墙及密集网状场景的 SIGSEGV 原因仍未确定，继续独立进程隔离；四角/高密度等数值失稳不得转成 BLOCKED。三项真实材料缺失仍为缺失。

## 恢复位置

[完整 56 场景状态及视频索引](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/SCENE56_COVERAGE_AND_VIDEO_INDEX.csv)、[本机视频画廊](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/SCENE56_VIDEO_GALLERY.html)、[PROGRESS_CHECKPOINT.json](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/PROGRESS_CHECKPOINT.json)持续更新。checkpoint 更新前按 SHA256 归档旧版。`next_exact_resume_command` 保存当前队列完整命令；恢复会跳过已完成物理运行，补缺失视频，不覆盖旧 trial。正在运行时不要重复启动该命令。

代码按范围本地提交，已有的场景计划 JSON 本地修改不纳入本轮提交；当前 Git 显示这 56 份计划仅有路径分隔符差异；不 push。

已启动串行接续进程：当前七项完成且普通布帘、刚板、空场均完成有保护的 PointGoal 后，自动调用同一授权 Runner 执行其余 **42 个非门条件**，每项一次初筛及真实记录视频。预算独立登记上限 2,520,000 个新物理步，每次物理/视频各 900 秒，绝不重置旧账本。四个门条件因实际门碰撞保护尚未绑定而单独保留；三项缺失材料仍缺失。这是场景验证增量，不是 2120 条监督数据的替代。[接续状态及准确恢复命令](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_natural_remaining_static_and_cloth49/state.json)与[预算登记](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_natural_remaining_static_and_cloth49/budget_registration_v1.json)可恢复；控制场景失败、源码变化、全局资源故障或磁盘不足会保存技术阻塞状态，不继续盲目启动。

### 2 cm 条件暴露的下一版动作修订

2 cm 隐藏墙原版本运行完成 21,785 步并生成可解码三视角视频，但 `V4_MOTION_INCOMPLETE`：12 秒连续阶段结束时左/右局部形变候选样本为 2202 / 14，91 条 Native 接触点记录均为零力，不能当作实际受力阻挡。系统撤回，未完成绕行，标签 UNKNOWN。缺口是“未认证分支直接终止”及固定的短计时预算，不是提高关节上限的理由。

后续动作版本 `NATURAL_V4_2_BUDGETED_CONTINUATION_AND_UNCERTIFIED_BYPASS` 已实现：连续计时预算作为 Runner 显式参数登记为 24 秒；空间、关节和资源上限不变；预算后仍无法认证时，撤回、后退、绕行到目标，绝不改为 PASSABLE/BLOCKED。控制/Native 时钟与步号同时记录，首次判断为排他输入边界。门条件在没有实际门碰撞保护时明确停止。当前 8 cm 运行仍使用其已存档旧源码完成；旧队列随后由源码固定检查保存剩余任务，新任务采用独立队列与准确新哈希。前述尚未执行的接续和调试预算保留为未花费，不把等待状态算作物理启动。

该修订尚须真实 2 cm/8 cm 及控制回归，不能仅凭编译通过声称问题已解决。重帘安排一次独立 GDB 复现获取 Native 栈，之后继续其他条件；调试器截获的信号与子进程真实退出状态分别保存。

新队列 **`v4_2_budget24_representatives` 已实际启动 Isaac**，worker SHA256 `5719ae8c54cf8b5dfb014b4b38dfe2e97280c2b773285e46e9c35c3596b3fc91`，Runner SHA256 `dd056c6b3392b62a42028d09858c04064a5c51d6a3e5b3aae06d48cc4a806103`。预算为独立最多七次、420,000 个物理步，每次物理/视频各 900 秒。[版本切换状态](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_2_handoff/state.json)、[预算及完整执行命令](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_2_handoff/budget_registration_v1.json)、[实际队列](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/queues/v4_2_budget24_representatives/state.json)均可恢复。旧队列 `PINNED_SOURCE_CHANGED` 是明确的版本切换，不是物理失败或签名要求。

新七项完成后串行接续 `v4_2_natural_remaining_static_and_cloth49` 的其余 42 项；优先 4/6 cm 墙、右镜像固定、三角/四角、中开/左右开、PVC 和网状代理。若新重帘再次 SIGSEGV，先执行登记的一次 GDB 隔离复现。未运行的后续步骤不计为完成。单独恢复接续使用：

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/continue_sim5090_natural_motion_coverage.py --after-queue v4_2_budget24_representatives --queue-name v4_2_natural_remaining_static_and_cloth49
```

存在活动接续进程时不要重复启动。新增正式监督标签与 M0–M6 重训仍为零；当前技术阶段不能声称完成了 2120 条采集或算法比较。
