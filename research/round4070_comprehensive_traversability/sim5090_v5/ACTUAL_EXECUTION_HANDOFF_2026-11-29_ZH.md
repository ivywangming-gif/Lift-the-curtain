SIM5090 Natural V5 实际执行交接（2026-11-29）

新的独立物理队列已经实际运行；本研究尚未完成。精确交接时刻、PID、任务、源哈希和数量保存在同目录的 `EXECUTION_CHECKPOINT_2026-11-29.json`。之后的动态进度应读取 `outputs/round4070_comprehensive_traversability/sim5090_v5/state.json`，不要把本快照作为实时状态。

交接快照中，5 次已经返回的新物理运行累计 **146,401 个受控 PhysX 步**。包括两次不同修订的空场成功，以及三次技术失败。旧修订的空场证据保留，但不混入当前学习 cohort。当前协议有 **1 个有效单侧参考结果、0 个完整左右配对监督 episode、0 次 V5 正式训练、0 个新增代表视频合集**。正在运行普通布帘的针对性复验。旧 V2 的 400 条、旧 V4 density40 cohort 的 23 条及其模型均保留，未冒充 V5 数据或新确认集。

实际验证通过的 V3 空场分支为 `BI_A03_EMPTY_CONTROL_d0_s31_right_repair2_repair3`，31,953 步，完成 STABILIZE、ARMS_EXTENDED、CENTRAL_PROBE、UNLOAD、REPOSITION、SIDE_EXTEND、SIDE_PROBE、PASSAGE、REFERENCE_SETTLE、POINTGOAL、GOAL_REACHED。独立审计确认原始 200 Hz 时钟、关节/命令/速度/effort 范围、PD proxy 重算、native 参数读回、初始状态重跑及全身越过原障碍平面。无硬停止。记录采样中的 GPU 峰值 4,073 MiB，进程 RSS 峰值 3,726.9 MiB。这只能证明空场分支，不能证明布料、门、滑轨、PVC 或 mesh 已通过。

实际修复与证据如下。

| 问题 | 本轮实际处理 | 验证边界 |
|---|---|---|
| 旧 coverage17 父进程消失、状态仍写 RUNNING | 核对原队列文件，计入 7 次已实际启动的旧 main；保留旧账本和尾部刚板证据 | 新队列使用独立用户服务，不再依赖 Codex 执行会话 |
| 中央探索直接向侧面通行 | 新增真实 UNLOAD、合法宽度内 REPOSITION、SIDE_EXTEND、SIDE_PROBE；左右从初始条件分别重跑 | 空场实测通过；普通布帘也实际到达 SIDE_PROBE |
| 横移前后站位不收敛 | 使用实际卸载站位作为横移 X 目标，采用已有有界 gait 范围 | 横移已实际成功；没有提高关节上限 |
| 空场侧探触发 0.210 m/s 手速 | 保留 0.200 m/s 硬保护，在 0.100 m/s 实测 FK 变化处提前暂停前伸/身体前进 | 后续空场全流程通过；原失败保留且无标签 |
| 旧审计器寻找不存在的 follow-up 终态 | 新 worker 保存同一 native 时钟的终止身体状态；失败参考不再触发错误的 follow-up 文件依赖 | 原失败重新审计为 missing，不生成 BLOCKED 标签；布料完整几何审计仍须实际通过 |
| 普通布帘撤回横向漂移 | 发现 RETREAT 使用瞬时测量 Y 作为目标，修复为固定候选走廊 Y 的闭环纠偏 | 原 35,634 步失败不算负例；修复已通过控制测试，当前真实复验尚未返回 |
| 构型别名/镜像可能扩大独立配置数 | 新建结果无关的有效物理签名及外层/镜像匹配家族分组 | 209 个名义配置对应 189 个有效物理组、154 个家族；同组/家族不跨集合 |

最终决策入口只输出 PASSABLE/BLOCKED；CONTINUE 仅为剩余预算内的内部动作。没有可靠放行条件而耗尽预算时 BLOCKED，若真实可通行则计 false-reject。缺失参考标签保留 -1/mask；技术失败和历史 U 不改成负例。Y_ref 是本注册机器人、动作和预算下的候选执行结果，不能替代提前执行的 Y_now(t)。当前在线模型放行权限关闭。

新源码独立于 Natural V4。FALCON ONNX、冻结 E1、旧原始试验、旧冻结模型及原 56 场景没有改写；原工作树中 56 个 scene-plan JSON 修改未纳入本次提交。新增 worker 复用旧实现的 Native USD、PhysX、FALCON、IK、native 几何与保护逻辑，并单独替换动作状态机。手部深入采用实际 native convex support 和固定世界方向，不使用膨胀 AABB。门分支移除了旧的 blanket unbound 拒绝，显式绑定 native panel；动态场景采用完整初始状态重跑，未宣称 USD 能恢复内部接触状态。门/滑轨的新路径尚未获得本轮实测通过结果。

原 56 行状态保存在实时 `sim5090_v5/SCENE56_STATUS.csv`，同目录提供交接快照。旧 400/V4 的计数和旧视频单独列出，不计入 V5 准入。三个真实材料缺失条件保留原记录。当前 `physics_valid` 为完整参考审计合格的保守计数；更细的物理检查结果见每条 raw 的 `reference_audit_v1.json`，加载成功、运动完成、独立标签和闭环完成不能互相替代。

为什么历史场景/视频多而有效标签少：Builder-ready 和可解码视频没有证明全身通行；旧候选参考中有缺失标签及失败分支；旧动作存在探测范围、重新站位和恢复问题；旧 coverage17 父队列还发生过中断。新普通布帘虽然完成连续探索，但未在注册通行预算内完成全身通行，随后恢复又触发技术保护，所以本轮仍不能把它报告为有效 B。不能靠加载、视频或模型训练文件数弥补这些缺口。

正式学习入口已接通：R1/M1、R2-M、R2-P、R2、M2–M6，及单帧、因果统计量、拼接 GRU、联合时间置乱、每帧重置、重新站位后重置、Left-only、Right-only、Both-no-body。每种五初始化；另有 Train/Validation 有限 lambda 选择。当前固定比较预算为 12 supervised epochs、4 SSL epochs，是否充分收敛尚未实测，不代表最终算法充分性。归一化和 SSL 只用 Train，Validation 选权重/epoch，Calibration 独立固定终帧阈值，Test 不调参，Confirmation 不打开。CNN 对每个合法前缀独立执行，避免卷积和 GroupNorm 读取未来；时间置乱在当前前缀内共同置乱命令及反馈。输出逐配置 bootstrap 区间、逐场景指标、错误 episode 和对比损失实际使用计数。完成 checkpoint 不等于方法胜出。

V5 R3 离线入口也已实现：匹配家族三折、每折保留两类支持、R2 编码器、250 ms 观测继续价值、五初始化。各折只输出概率及当前物理特征，不混合独立编码器 hidden space；remaining = 固定 90 s 减已观察时间；不读未来总长度/控制修正。该入口只研究 Y_ref 下继续观察的代理价值，不提供真实提前放行风险认证。

已实测 31 项网络/控制/分组检查通过，覆盖逐帧与整段一致、padding、修改未来不影响过去、joint masked loss、响应/记忆头有限梯度、CNN 合法前缀、时间置乱无未来、镜像分组、错侧选择单独计错和撤回目标纠偏。另对当前真实空场前缀重算了 10 行冻结 E1 原始规则，阈值和旧 EMPTY 参考哈希保持不变，RESPONSIVE 没有变成 PASSABLE。

已完成一项真实离线机制诊断：从旧 8 cm 墙已使用的 Validation episode 读取 10 个冻结模型的 6,400 帧预测，生成 150 行同步频谱/互相关结果。M1 seed 40700 分数与右膝的谱峰均约 1.584 Hz，零延迟 r≈−0.718；左膝 r≈0.537，左手前向速度 r≈−0.489。图及完整表保留在 `sim5090_v5/diagnostics/wall8_spectral_v1/`。这提示步态干扰，是单条已选样本的描述；没有证明因果，也没有证明 R2 已改善该现象。

后台执行规则和边界：

- 登记 836 次初始状态参考运行、4 次针对性修复（修复上限 8）；旧未花额度不静默重置。当前有限登记最多形成 418 个完整配对 episode，实际可能因物理失败更少；2120 的最终目标尚未全部登记，更不能宣称完成。
- 先首批动作验证，再覆盖其余 53 个 Builder；个别失败隔离，资源/共享安全故障停止。仅一个 Kit，GPU 24 GiB、RSS 36 GiB、可用 RAM 至少 4 GiB、磁盘至少 80 GiB。原始失败和独立进程崩溃证据保留。
- 在 ≥120/≥400 个完整监督 episode，且两类各 ≥30、≥20 个物理组、≥6 个场景大类后，冻结当时 cohort 并启动五初始化比较。CPU 训练、物理采集及渲染串行，训练有原子 checkpoint 和有限恢复调用预算。之后可触发离线 R3；支持不足明确记录。
- 最多 8 个三视角合集，目标为普通布帘、刚板、极重帘、2/8 cm 墙、左右边固定、四角固定。在首批动作验证后低优先级生成；仅使用实际同 tick 机器人/布料/动态体历史，10 Hz，不插帧冒充新增物理观测，不推进原物理，不虚构预测。新临时视角文件只在合集完整解码验证后清理，旧视频不删除。
- **尚未实现完整 V5 提前执行 Y_now 分支及逐 episode 重复预测的风险校准；A11 无接触残差重训、A12 已验证前缀一致性重训尚未接通；M0 的在线谨慎推进/候选放行适配器仍待验证。** 这些阶段有明确技术状态，不能说完整自动科研链已经实现。当前队列会推进已经可执行的物理覆盖、参考标签、固定预算比较和有限视频；不会用 Y_ref 冒充 Y_now，也不会自动授权未校准网络控制。

用户服务为 `sim5090-natural-v5.service`，交接父 PID 108778，真实子进程及 heartbeat 见状态文件。服务已 enabled，用户 linger=yes；已核对其 cgroup 独立于 Codex/IDE。它不需要新的行政签名；真正的资源或共享技术故障仍会停止，单场景失败继续其他任务。

检查命令：

```bash
cd /home/ivy/curtein/round4070-g-5090
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/sim5090_v5_control.py status
systemctl --user status sim5090-natural-v5.service --no-pager
tail -n 40 outputs/round4070_comprehensive_traversability/sim5090_v5/campaign.log
```

恢复命令（已运行时只检查状态，不重复启动）：

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python /home/ivy/curtein/round4070-g-5090/scripts/round4070_g/sim5090_v5_control.py recover
```

恢复依据真实完成记录跳过已完成任务；中断 raw 目录隔离，不伪造中间 PhysX 状态或监督。固定源发生变化时必须登记准确的针对性版本；旧快照/账本仍保留。此次仅本地 scoped commit，不 push，不提交大型 raw、NPZ 或模型文件。没有新证据可选出主方法和备选，不能提前宣布 R2/R3 获胜。
