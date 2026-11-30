# 新版站立式双手探测与 RGB-D 实测结果

实际快照：2026-11-30T07:00:29.772187+00:00；延续本地提交4c810b9。当前累计 **21次新真实物理运行、116,028个200Hz物理步**。新增PPO更新0；原FALCON/ONNX未改，checkpoint192仍隔离。
**阶段尚未认证完成**。程序完成、物理保护停止、视觉/流程未完成分别记录；不把停稳、进程正常退出或空场位移当成完整停靠/接触技能成功。正式监督采集、Stage2开帘PPO及R1–R3/M0–M6扩展未恢复。

## 实际高度与站立前伸

|绝对高度命令|末5秒实测骨盆|左右膝角均值(rad)|
|---|---|---|
|0.75m|0.74217m|0.7683/0.7945|
|0.77m|0.74914m|0.7089/0.7370|
|0.80m|0.75508m|0.6541/0.6841|

官方commands[:,8]为绝对高度；本机观测映射经源码与实际命令核对。0.77命令从0.75按0.005m/s缓升，确实减小屈膝，但**尚未实现实际骨盆0.77m**。0.80只作一次映射诊断，实际仍约0.755m；没有继续增高或训练。当前可用候选是0.77命令下约0.749m的实测站立，不能将其改称0.77m实测。标准reset使用有哈希来源的真实站立记录，此后没有抬根节点、锁骨盆或重写物理状态。

V3弯肘初姿的固定手部前端点前进 **9.97/10.72cm**，掌心前进12.00/12.42cm；骨盆后移2.12cm、高度变化+2.44mm。末端前伸没有被身体后坐抵消，但不能宣称完全没有后移。前臂最终实际几何仰角约3.26/1.85度，接近水平。
左3N、右0.5N持续2秒扰动时，固定前端点进展9.84/10.92cm，均完成撤回、无保护失败。只是单次小扰动验证，不是广泛鲁棒性证明。
手部参考是已校验原生碰撞凸几何中的**固定顶点**，不逐帧换成AABB最前端；实际手指无独立驱动。掌心速度包含角速度贡献，与旧link原点速度分开。新增手部所有凸顶点的v+omega×r近场速度保护，原0.20m/s世界X、0.50m/s范数以及关节/力矩/5mm保护均未放宽。
空场10Hz实际碰撞包络审计中，两手分别领先非手部包络的最小值约7.34/1.85cm、领先膝盖约21.70/16.25cm；这不是连续时间零接触证明。完整200Hz原始关节/根状态及实际Native保护另存。[真实曲线](STANDING_ACTUAL_TRAJECTORIES.png)。

## RGB-D停靠及接触复验

控制只使用实际机载RGB-D、编码器FK、IMU/足部里程计和电机反馈。真实根位姿、布料节点、障碍平面和碰撞库用于初始化审计、物理保护和事后评价，不传给视觉距离估计或学习模型。相机为本机理想仿真标定，不能外推为硬件视觉精度。

已定位DINO偶发将前臂当作帘幕：在线先以稀疏编码器FK/深度排除机器人占主导的候选框，选中SAM后仍进行全分辨率自体像素排除。保留原始SAM、过滤后mask、被删像素数、候选框、RGB/depth/K/外参及时间戳。旧真实坏帧复算恢复3张，另一张仍不可靠，未填造遮挡处。
完整左右边缘在近场可能不可见；正面停靠因此改为从当前真实RGB-D点拟合局部可见平面，保留最少1500有效像素、平面残差P95≤25mm及方向检查，不推断隐蔽边缘、开口或通行性。0.30秒过期/最新视觉失败即停止身体前进。冷启动与失效帧计入统计。
修复了无效新帧复用旧目标、阶段计时、里程计传播及流程超时误报。身体完全停稳后，站立式探测使用有界上肢参考和本体反馈，腿命令保持0；近场遮挡不授权身体继续前进。孤立E4从有来源的站立状态初始化，**不是RGB-D停靠成功证据**。
刚板初次在17.075秒触发旧手速保护；真实窗口显示跟踪误差先升高，随后出现瞬态运动。修复受阻侧参考每周期重写的问题；新控制采用相对稳定基线RMS误差增加0.03rad持续0.10秒后停止，0.20秒保持后连续撤回。该阈值仅是技能控制保护，不修改E1，不产生BLOCKED监督标签。
旧刹车模型在约30cm间隙就制动，实测最大手前端继续闭合5.54cm、骨盆制动位移3.64cm。最后复验使用6.5cm实测有界刹车模型、当前速度/图像延迟及局部传播裕量；接近航向由当前可见平面法向估计。此前多个STOP已按每次指令—对应停稳重新配对，不再把首次STOP配到最后一次停稳。

末次E3三次实际制动原因均为VISUAL_UNRELIABLE_STOP，最后一次暖态图像耗时约0.326秒，未能验证新的预测制动模型。当前间隙已用里程计传播到当前时刻，代码仍额外加完整speed×墙钟帧龄；独立源码审计确认存在重复补偿风险，同步仿真推理期间也没有对应物理位移。该源级问题已定位，但本轮没有把删去该项冒充已经实测通过的修复，更不能据此宣称解决无效视觉帧。

|真实运行|状态|物理步|原因|
|---|---|---:|---|
|standing_v39_E3_dock077_online|TECHNICAL_INCOMPLETE|3388|NEAR_HAND_DOCKING_NOT_DEMONSTRATED|
|standing_v42_E3_dock_guarded_resume|TECHNICAL_INCOMPLETE|5056|STOPPED_TOO_FAR_OR_VISION_UNRELIABLE|
|standing_v44_E3_rgbd_filtered_contact|TECHNICAL_INCOMPLETE|4260|STOPPED_TOO_FAR_OR_VISION_UNRELIABLE|
|standing_v44_E4_left_fixed|PHYSICAL_PROTECTION_STOP|4122|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v44_E4_normal|TECHNICAL_INCOMPLETE|3608|NO_RELIABLE_INITIAL_RGBD|
|standing_v44_E4_right_fixed|MOTION_PROGRAM_COMPLETE_NOT_STAGE_CERTIFICATION|7004|—|
|standing_v44_E4_rigid|PHYSICAL_PROTECTION_STOP|3415|HAND_NEARFIELD_SPEED_LIMIT|
|standing_v47_E3_optimized_rgbd_contact|TECHNICAL_INCOMPLETE|5488|STOPPED_TOO_FAR_OR_VISION_UNRELIABLE|
|standing_v53_E4_empty_response_stop|MOTION_PROGRAM_COMPLETE_NOT_STAGE_CERTIFICATION|7004|—|
|standing_v53_E4_normal_response_stop|MOTION_PROGRAM_COMPLETE_NOT_STAGE_CERTIFICATION|7004|—|
|standing_v53_E4_rigid_response_stop|PHYSICAL_PROTECTION_STOP|3628|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v54_E4_left_fixed_response_stop|PHYSICAL_PROTECTION_STOP|4079|HAND_SURFACE_NEARFIELD_SPEED_LIMIT|
|standing_v55_E3_measured_brake_contact|TECHNICAL_INCOMPLETE|5572|STOPPED_TOO_FAR_OR_VISION_UNRELIABLE|

完整逐运行高度、膝角、固定tip/掌心位移、骨盆轨迹、视觉FPS/延迟、逐次STOP距离及资源峰值见[结果JSON](STANDING_ACTUAL_RESULTS.json)和[逐任务CSV](STANDING_ACTUAL_RUNS.csv)。普通帘幕的节点动态及原生穿透门禁与机器人状态同步保存；仅节点运动不足以单独证明通行，本阶段不评全身开帘通过。
普通帘幕、刚板及左固定条件的实际固定前端深度和关节响应对照见[接触诊断曲线](STANDING_CONTACT_DIAGNOSTICS.png)。刚板几何有真实厚度，名义平面并非其前表面；负名义深度不等于无接触。
本次没有执行隐藏墙新增物理队列：可靠近场停靠、两侧受阻安全撤回及重复稳定性仍须先闭合。单个失败保留原始样本并隔离；不转成BLOCKED，不降低验收标准。

## 视频、预算与保护状态

视频服务真实状态：**VERIFIED**；当前已验证代表视频数4/8。新增代表视频索引为[STANDING_VIDEO_INDEX.json](STANDING_VIDEO_INDEX.json)，本机当前输出路径为`/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/04_standing_rgbd_reach_multiview_v2.mp4`。1920×1080，平滑侧面全身主画面、斜前方及手部近景辅助；标注实际episode、阶段、命令/实测高度和NO TRAVERSABILITY MODEL。采用同物理时刻机器人及布料节点10Hz回放，暂停PhysX，不补帧。停靠失败部分以明确标识的不同episode诊断片段呈现，不伪造成端到端成功。代表视频04因辅助镜头被帘幕遮挡进行一次相机QA修订，首版和两次渲染日志均保留；两次Native渲染分别计入启动账本，未增加物理试验或重复计算代表视频。
当前实测GPU峰12488MiB、进程RSS峰7861.3MiB；保持24GiB/36GiB、可用RAM≥4GiB/磁盘≥80GiB、单Kit、每任务1800秒及GDB原生栈捕获。历史SIGSEGV根因未明，本轮未出现不代表已修复。
累计预算上限131次Native调用（含渲染）；PPO仍1418/1472，54次未使用。旧108次启动账本保留，逐次有目的增量不重置，新增训练更新0。实际服务状态：`FINITE_QUEUE_ENDED_SKILLS_NOT_AUTOMATICALLY_CERTIFIED`，剩余任务：`[]`。队列结束不是研究完成。
全部新raw分块SHA验证错误数0；原56个dirty场景文件字节保持结果：True。冻结ONNX SHA256：`8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0`。[执行清单、协议、来源快照哈希和增量账本](STANDING_EXECUTION_CONFIGS.json)。原trial、模型、56场景及R1–R3/M0–M6/A1–A13均保留，本地scoped提交，不push。

## 精确恢复与限制

读取真实状态，勿重复旧ID；原生物理中途不伪称可恢复：

```bash
cd /home/ivy/curtein/round4070-g-5090
systemctl --user status sim5090-falcon-skills.service sim5090-standing-video.service --no-pager
PYTHONPATH=scripts/round4070_g:. /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_standing.py
cat outputs/round4070_comprehensive_traversability/sim5090_skills_v1/standing_video_checkpoint.json
```

只有checkpoint尚有未启动的登记ID时才`systemctl --user start sim5090-falcon-skills.service`；已有中断目录会保留并要求恢复审计，不覆盖重跑。视觉停靠技术失败、物理速度保护、任务依赖未满足与预算/队列结束必须分开。当前不需要人工签名或新增通行判断网络，也没有足够证据据此宣布需要更多基础PPO；先基于实际失败窗口修复和复验。
