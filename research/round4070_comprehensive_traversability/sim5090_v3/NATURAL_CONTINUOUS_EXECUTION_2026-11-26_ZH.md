# SIM5090 V3：自然双手连续探测实际执行记录

状态：进行中。原有 56 场景、冻结 FALCON ONNX、E1、V2 的 400 条数据与模型未改动。旧固定站位采集队列已停止；本记录中的 `natural_continuous_v4` 是 V3 内独立版本的动作适配入口，不是新场景矩阵。所有结果来自 RTX 5090 上的 Isaac 虚拟 G1。

## 当前接续快照（2026-11-26 13:43 UTC）

`v4_12_forward_stance_remaining42` 已完成 **33/42** 次真实主运行，共 **1,272,844 个物理步**。26 项完成诊断动作流程，5 项按物理保护停止，2 项零受控步技术失败；**30 项三视角视频通过完整解码与质量检查**。`BI_E_CLOTH_PROXY` 最新完成 48,491 步，无硬停止，STOP 后左右实测回撤 141.6 / 131.7 mm，绕行到达目标；三视角各 2425 帧、零黑帧、完整解码通过。当前正在实际运行密集 mesh；之后三种 PVC 变体及五种移动支撑条件继续串行执行。预张紧帘幕最新完成 49,023 步、无硬停止，STOP 后撤回并绕行到达目标。

三项关节超速的原始 `hard_stop_state.json` 已核实：右下角固定、全边框固定及高摩擦分别为 **左踝 roll 38.9152 / 40.6499 / 39.6376 rad/s**，冻结上限 **37 rad/s**，不是该批次手臂 IK 超速。连续 NPZ 不含拒绝步，而独立停止文件保存触发当刻。此前“触发关节未保存”的说法已据原始文件更正。另两次保护为布料数值/attachment 停止和 4 cm 墙的保守包络无法认证；后者不得解释为确定穿透。阈值均未提高。

独立 PVC 在 step 0 的节点速度为 6.4217 m/s（上限 5 m/s），首先被数值保护停止，再因零样本汇总数组形状错误异常；重叠 PVC 则在受控步进前因 Native 表面偏离名义面超过 50 mm 被拒绝。这两个不同故障均保留，不能赋 BLOCKED。Hem-mass 已完成真实运动，但因原记录缺少动态重物/支撑位姿，视频明确失败；不得伪造静态支撑回放。新版同刻记录的实际回归仍未执行。

已从健康主运行导出 **26 组未标注连续历史 / 159,019 个同步时刻 / 每时刻 196 个合法输入**。前 24 组全部通过未来/禁用真值不变性检查；26 组均使用现有导出器的排他首次 DECISION cutoff。25 组静态源前缀已逐步通过原 **200 Hz / 5 mm** 几何核验；hem-mass 的 FALCON 前缀可以重建，但缺少运动支撑状态，明确排除完整场景复原。这些历史和核验不增加任何监督标签或物理启动。

新增 [12 场景真实三视角合集](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/natural_scene_contact_compilation_v1/actual_12scene_contact_multiview_1080p.mp4)：**1920×1080、180 秒、1800 个可解码帧、10 Hz**。覆盖普通布帘、刚板、2/8 cm 隐藏墙、左右镜像固定、三角/四角、很重帘幕、阻尼、褶皱和开放网状代理。每段均来自同一个 episode 的真实机器人/布料记录，无新物理步、插帧或虚构模型预测；包含受保护失败，不能将视频覆盖当作通行认证。[逐片源哈希及时间索引](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/natural_scene_contact_compilation_v1/manifest.json)和[实际截帧](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/natural_scene_contact_compilation_v1/actual_six_excerpt_contactsheet.jpg)已保存。

56 行索引当前列出 **37 个**有解码视频的场景及 **68 组**视频目录，来自不同诊断动作版本。全局 checkpoint 为 238 个请求记录，其中 191 个 Isaac 启动尝试、47 个启动前拒绝，准确报告的累计物理步为 **3,093,582**；另有 8 个最终步数未知的旧运行，保留完整分块下界，不补造总数。自然双手完整结果监督候选仍为 **3 / 2120，P=1 / B=2**，本 42 项队列尚未完成独立左右结果验证；冻结配置划分及 V3 M0–M6 新训练仍为 **0**。见[56 场景索引](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/SCENE56_COVERAGE_AND_VIDEO_INDEX.csv)、[可恢复 checkpoint](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/PROGRESS_CHECKPOINT.json)和[证据哈希清单](NATURAL_EXECUTION_EVIDENCE_2026-11-26.json)。33 个完成源的资源采样峰值为 GPU **5063 MiB**、进程 RSS **4726 MiB**，最低可用 RAM **32138 MiB**；这是采样值而非连续峰值，见[逐运行资源及触发关节核验](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/completed33_resource_and_stop_audit_v1.json)。研究未完成，实际任务继续执行。

## 动态场景记录修复（已实现，等待实际回归）

独立版本 `sim5090_g1_natural_recorded_v2.py` / `run_sim5090_recorded_queue_v2.py` 增加同刻 Native PhysX 动态支撑/门 actor 位姿，每 20 个原物理步保存一次，与机器人及布料 10 Hz 回放帧严格匹配。新版回放器拒绝缺失或时间不匹配的动态位姿，不用静态支撑冒充旧 episode；旧 `BI_D_HEM_MASS` 的视频失败保持原样。零受控采样时保留原 hard-stop、UNKNOWN 和无接触测量状态，避免在汇总时崩溃。移除只读记录调用后的整个物理控制循环 AST 与现行 worker 一致；六项记录/时钟/四元数/缺失值回归已通过。上述检查不代替实际 Isaac 验证。

新 CPU 等待器 `continue_sim5090_recording_repair_v2.py` 已启动，等待原 42 场景及其独立结果队列结束，之后仅运行 hem-mass 记录验证、独立 PVC 显式零初始节点速度验证。增量预算为 **2 次启动 / 120,000 受控步**，旧账本不重置、原物理限值不变，不增加独立配置计数。原始重叠 PVC 的表面偏离问题仍未修复，不能声称全部 PVC 已恢复。预算及源码哈希见证据清单的 `recording_revision_v2`；实际启动数目前为 0。

## 历史工程回归快照

以下内容记录本队列之前的工程回归状态，不代表上方最新批次。研究仍未完成。

- 新自然动作目前 **3 条完整双手结果监督候选 / 2120**，来自 **3 个独立物理配置**，P=1（空场对照）、B=2（刚板、8 cm 墙）；分组划分与新 M0–M6 训练均未开始。它们是不同版本工程试运行的独立结果候选，不能冒充同一冻结正式采集批次。左边固定帘幕保持前伸后续动作为 P/U，普通布帘和重帘为 U/U，均不计完整监督 episode；没有一条真实帘幕 P/P 被认证。
- 七项首批代表条件已实际尝试，六项保存完整摘要，共 187,950 个准确主循环步；普通布帘崩溃另保留至少 11,000 步、最终数未知。当前左边固定帘幕已实际穿过并到达 PointGoal，重帘/8 cm 墙/刚板完成有保护停止和绕行；2 cm 条件几何包络无法认证，保留技术失败，不赋 BLOCKED。
- 新空场回归已完成 **27,808 步、139.04 秒**，Native USD 重开、无硬停止、`PASSAGE_POINTGOAL_REACHED`，最大倾角 0.08246 rad。左右世界系探索进展 **423.35 / 394.82 mm**，近场 FK 深度 **95.53 / 80.18 mm**。总行程包含自由空间，不把总行程误当成穿入帘面深度。三视角已逐帧解码通过。摘要 `retract_return_verified=false` 原样保留；该空场实际直接通过，不要求伪造一次撤回。
- 普通布帘新版已完成 **44,247 步**，无硬停止，绕行到达 PointGoal，三视角解码通过；但左右局部交互候选均为 **0**，两手最前仍距初始帘面约 **44.4 cm**。这是看门狗修复的技术回归成功，**有效接触失败**，不进入监督数据，不扩大这组远站位动作。

**确证的崩溃根因。** 普通布帘独立 GDB 复现捕获 SIGSEGV，faulting Thread 2 为 `faulthandler_thread → _Py_DumpTracebackThreads → dump_frame → PyCode_Addr2Line(co=0x0)`。主物理线程当时在等待 PhysX 步进。调试器退出 0 不表示被调试实验成功；inferior 的信号与未知退出码分别保存。完整 GDB 日志 SHA256 为 `788b673cb21012709bcc7631450a49adcaada54758fe6043ce33a6c7a4bdd91b`，见[实际栈及源码差异](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/actual_gdb_watchdog_root_cause_v1.json)。这证明本次复现是周期异步 Python 栈诊断导致的故障；不能据此将全部旧 6 cm/mesh 崩溃宣布修复。

新入口 `run_sim5090_natural_queue.py` / `sim5090_g1_continuous_no_asyncdump.py` 保留旧源码，仅在新 worker 取消 `dump_traceback_later(60, repeat=True)`，仍保留当前线程 fatal handler、独立子进程超时及资源/物理保护。新 worker SHA256 为 `9d500e84ae9a58e6afac0fd275fb224016c91c2de2f9db0c83785065193d004f`。另在执行参数中把身体连续命令从 0.08 降至 0.04 m/s、IK 参考变化从 0.25 降至 0.15 rad/s；真实关节和手速上限不提高。仅降至 0.06 的旧空场已实际完成 16,920 步但再次速度保护停止，原始失败保留。

**独立结果与版本边界。** 8 cm 墙左右候选均已实际执行并通过原独立核验，得到 B/B。刚板的左右各 1001 步，在第 1 步测得手部接触力峰值 76.083 N，同刻协调 STOP、双手实际撤回 124.82 / 131.41 mm、静稳。原审核因“尚未进入候选推进阶段”仍为 UNKNOWN，未回写。新补充证书 `SIM5090_NATIVE_GLOBAL_WALL_STOP_CERTIFICATE_V1` 要求 Native 固定墙完整覆盖两候选的所有合法站立 witness 管道、真实机械接触、同刻零命令 STOP、双手实测撤回及全部原物理检查。两侧 17 项检查均通过，才形成新版本 B/B。没有用“推进不动”代替阻挡真值；范围不涵盖任意爬行/绕行，也不提供连续时间保证。见[新证书索引](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_8_native_wall_stop_certificate/state.json)。

独立墙测试还修复了一个只读墙证据 adapter 的目录缺失错误：新 adapter `9b3696e1` 在写派生源之前创建父目录，旧源按 SHA256 归档；它不改变碰撞或控制。8 cm 左侧和刚板两侧共三次真实重跑单列登记 52,800 步上限，旧失败启动不删除。

**保持前伸后续动作的四次实际结果。** worker `71e2ca5d` 已执行：左边固定左侧 **5391 步、PASSABLE**，所有独立物理检查通过；右侧 **1078 步、LABEL_UNKNOWN**，在候选前进阶段布料节点 200 的速度达到 **5.126 m/s**，触发既定 5 m/s 数值停止，未降低门槛。重帘左右分别 **5482 / 4449 步**，无硬停止、完成 STOP/撤回和静稳，但没有完整通行或完整墙证明，均 UNKNOWN。四次合计 **16,400 个真实物理步**。新左固定结果为 P/U，不计完整双手 episode。旧右侧收臂后通过与新左侧保持前伸通过是不同后续动作版本，不挑选混合成虚构的 P/P episode。

**0.15 m 参数错误与真实零启动。** 前移 20 cm 的尝试被现有 `approach_standoff >= 0.30 m` 参数检查拒绝。两个控制加 42 个场景请求均在创建 raw 目录/Kit 前退出，**44 个执行请求、0 个 Isaac 启动、0 个物理步**，不是新的场景覆盖。该错误与原队列/日志未删除，见[拒绝证据](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/actual_forward_stance_preflight_rejections_v1.json)。这是执行器配置错误，不是 44 个物理失败场景。

**当前真实接续及已完成控制。** `continue_sim5090_validated_stance.py` 使用允许范围内 **0.30 m standoff**（比原版前移 5 cm）、身体连续命令 0.06 m/s、IK 参考变化 0.15 rad/s。物理 worker 仍为 `9d500e84`，真实关节/手速/负载/布料限制不提高。两个控制均已真实完成：

| 条件 | 主循环实际步数 | 真实路径结果 | 连续探索双手世界进展 | 初始面后双手最大 FK 深度 | 独立左右结果 |
|---|---:|---|---|---|---|
| 空场 | 24,763 | 直接通过并到达后方 PointGoal | 332.3 / 322.1 mm | 99.6 / 91.5 mm | P/P |
| 普通布帘 | 49,953 | 未认证直接通过，停止、撤回、绕行到达 PointGoal | 356.8 / 335.4 mm | 49.0 / 40.6 mm | U/U |

两次主循环合计 **74,716 步**，四次实际保持前伸的独立后续动作另计 **18,864 步**（空场左/右 3168/2166；普通布帘左/右 7153/6377）。空场四类独立物理/稳定性/通行核验通过；普通布帘两侧无硬停止且完成静稳，但未证实全身通过，也没有固定墙全管道证明，故保留 UNKNOWN。

普通布帘确实发生双手交互：首次判断前左右局部形变邻域候选样本为 **1991 / 3577**（不是 Native contact callback 数量或测力）；整次运行布料节点速度峰值 **0.826 m/s**、边伸长峰值 **1.0407**、顶部 attachment 漂移 **0.0993 mm**。最大倾角 **0.0815 rad**，采样 GPU/RSS 峰值 **5063 / 4672 MiB**。在线 Native 几何检查 32,837 次、无失败；离散保护不等于连续时间零穿透保证。证据为 `diagnostics/actual_forward_stance_curtain_interaction_v1.json`。

新三视角视频保留真实 10 Hz 时间戳，不插帧。普通布帘每路 **2498 个可解码帧、249.8 秒、零黑帧**，由同次记录的机器人和布料节点状态重放；重渲染不增加物理步或监督样本。新 renderer `e9108d2f` 隐藏未来路径/停止/最终状态，直到实际终止事件再显示事后结果，没有虚构模型概率。七项代表视频均已通过，新原始日志均保存；原 42 场景物理验证已启动，首项为 4 cm 隐藏墙；只暂停了等待子任务的 CPU 父调度器，未暂停任何物理进程。

- [当前普通布帘 1080p 三视角合成](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/actual_forward_stance_causal_video_qa/actual_cloth_causal_multiview_1080p.mp4)：2498 帧、249.8 秒、10 Hz，完整解码与零黑帧核验通过。
- [当前普通布帘正面](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_A01_BASIC_CLOTH_s0001_naturalv4_d500_h1050_e030_a120_p120_src9d500e84_execf30d6283_rendere9108d2f/front.mp4)
- [当前普通布帘侧面](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_A01_BASIC_CLOTH_s0001_naturalv4_d500_h1050_e030_a120_p120_src9d500e84_execf30d6283_rendere9108d2f/side.mp4)
- [左侧固定真实全身通过侧面](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_C_LEFT_EDGE_FIXED_s0001_naturalv4_d500_h1050_e035_a120_p120_src5719ae8c_exec9b1cb3d2_rendere9108d2f/side.mp4)
- [七项实际视频进度](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_14_causal_representative_videos/state.json)

新的执行器遇到启动前配置错误会停止，不再扩展到下一批；普通布帘无有效交互时保存动作修复状态，不把绕行成功当作有效接触。本次动作已获得真实交互，因此继续其余场景，不因普通布帘 U/U 阻断其他合法条件。

视频窗口完成后，旧 CPU 父调度器退出码为 143（SIGTERM），没有活动物理子进程遭中断；不能据此推断信号发送来源。按原 SHA256 预算原样恢复为独立会话进程，两个已完成控制和四个候选由原缓存跳过，没有重复物理启动。`v4_12_forward_stance_remaining42` 已创建真实 4 cm 场景 raw/物理分块，不再停留在待运行状态。

**首个新增条件的真实失败。** 4 cm 隐藏墙执行 **24,152 步**后在左手/布料包络核验停止，`hard_stop=NATIVE_CLOTH_ENVELOPE_UNVERIFIED`。第 24,152 步的左手、布料三角面 703，外包络内侧见证距离 5.1098 mm，不能排除超过既定 5 mm 门槛的穿透；这不是精确 Native 手形的已证实穿透。此前 7035 次样本检查、84 次窄相检查通过，双手形变邻域样本 3449/1210。该试验保留为技术未认证，不赋 B，也不进入监督集；诊断视频仍可展示实际失败，其他独立场景继续。不以调高穿透阈值修复。

**6 cm 隐藏墙实际完成，继续镜像固定场景。** 新 worker 在该条件已完成 **44,895 步**，无硬停止、没有重现此前 SIGSEGV，未认证直接通过后完成 STOP/撤回/绕行并到达目标。首次判断前双手局部形变邻域候选样本 **2968 / 3452**，整次 4762/5199；不把后续动作信息混入合法观察。27,779 次离散 Native 布料保护检查、93 次窄相检查通过。最大倾角 0.0815 rad、采样 GPU/RSS 峰值 4947 / 4541.7 MiB。该主运行尚无独立左右标签，不能标 B。

实际 STOP/retract 遥测核验通过：两手身体坐标后移 **137.6 / 134.3 mm**，跟踪误差约 0.099 rad，停止至撤回结束底盘指令为零。原摘要在首次 WITHDRAW 样本读取了尚待下一次 50 Hz 更新的 0.0000215 rad 目标，因此原 `v4_bounded_safety_retract_verified=false` 保留；15 ms 后真实目标为零，在同一个控制周期内达到原有严格阈值。新只读核验不改阈值、不回写摘要、不升级通行标签，见 `diagnostics/actual_bi_b_wall_06cm_stop_retract_telemetry_v2.json`。相同核验对当前普通布帘也通过，两手撤回 140.3 / 138.0 mm。

4 cm / 6 cm 新视频共六路均完成完整解码及零黑帧检查，各路分别 **1208 / 2245 帧、120.8 / 224.5 秒、10 Hz**。加上七项代表视频，新标注自然动作视频当前覆盖 **9 个场景、27 路视角**。4 cm 视频明确是保护停止诊断，不是有效场景。当前动作参数的两个控制加这两个新增主场景共 **143,763 个准确物理步**，控制场景四次候选动作另 **18,864 步**；不得与其他版本的试运行重复计数。

`v4_12_forward_stance_remaining42` 已完成两项实际尝试，目前运行右侧镜像固定帘幕，其他条件继续按原串行队列推进。后续候选验证等待器已保存为独立会话，只在主队列完成后使用健康、已建立交互的真实源执行左右动作。2120 条、独立配置划分、完整 M0–M6 比较尚未完成，不因本批视频/初筛完成而宣布研究完成。

**右侧镜像固定帘幕完成直接通过。** 该条件实际执行 **28,308 步**，`PASSAGE_POINTGOAL_REACHED`、无硬停止：双手维持胸部前伸并与帘幕交互，随后身体穿过障碍，到达后方约 2 m 目标后才收臂。首次判断前左右局部形变邻域候选样本 **189 / 158**，两手连续探索的世界系前进 **415.0 / 386.6 mm**，FK 深度约 **99.6 / 78.4 mm**。11,192 次采样几何检查、647 次窄相检查通过；采样 GPU/RSS 峰值 5063 / 4094.2 MiB。主运行通过不替代独立左右候选标签，因此监督候选总数仍为 3。

- [右侧镜像固定：完整侧面视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_C_RIGHT_EDGE_FIXED_s0001_naturalv4_d500_h1050_e030_a120_p120_src9d500e84_execf30d6283_rendere9108d2f/side.mp4)
- [右侧镜像固定：完整正面视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_C_RIGHT_EDGE_FIXED_s0001_naturalv4_d500_h1050_e030_a120_p120_src9d500e84_execf30d6283_rendere9108d2f/front.mp4)

三路各 **1416 帧、141.6 秒、10 Hz、零黑帧**，已完整解码并查看接触/通过/终点帧。当前新标注视频共覆盖 **10 个自然动作场景、30 路视角**，包含 2/4 cm 条件的保护失败诊断，不能把视频覆盖数当作物理有效场景数。当前 .30 m 参数批次完成 **5 个主运行 / 172,071 个物理步**、控制左右后续 **4 次 / 18,864 步**。42 场景队列完成 3 项，三角固定（缺左下角）已启动；其余条件继续执行。

当前顺序为 **两次真实控制及视频 → 控制场景的独立左右实际后续动作 → 原 42 场景物理初筛及三视角视频 → 各健康、真实交互源的独立左右标签动作**。控制后续最多新增 4 次/70,400 步；主增量总上限 48 次/2,710,400 步，其中 44 次的未花费物理额度来自上述零启动参数拒绝批次，只净增加 4 次。未执行的 42 项原预算仍按 SHA256 转移，旧 V5/V6 账本从未重置。随后 84 个候选分支是同一份汇总预留的子分配，不重复相加；上一监督等待器没有启动任何候选，其额度完整转移。单场景技术失败隔离，资源问题全局停止。

四个门仍需实际门碰撞保护和状态记录；移动支撑缺少完整动态支撑历史时仍明确拒绝伪造回放；三项真实材料缺失保持缺失。[当前主接续](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_12_validated_parameter_repair/state.json)、[后续真实监督接续](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_13_natural_supervision/state.json)、[最新 checkpoint](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/PROGRESS_CHECKPOINT.json)保存实际任务与状态。主接续恢复命令（已有活动进程时不重复启动）：

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/continue_sim5090_validated_stance.py
```

后续监督等待器恢复命令：

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/continue_sim5090_natural_supervision.py
```

[实测手部世界系前进与身体补偿曲线](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/actual_natural_motion_body_compensation_v1/world_advance_and_hand_height.png)来自空场、左边固定和重帘的合法前缀：从抬臂到首次判断，世界系手部前进 0.58–0.65 m、身体局部手部前进 0.137–0.161 m，手高升至约 1.05 m。这不是所选姿态最优或材料可通行的证明。

共享双手/身体/动作 GRU 只有真实前缀的因果性功能核验，尚未训练。没有新的模型概率、校准 false-pass、NOT_CERTIFIED 率、M0–M6 排名或“主候选/备选”结论。缺少可通过的完整左右标签及独立配置覆盖时，不用技术运行数冒充学习结果。所有原始 trial、冻结 ONNX/E1/V2 和 V5/V6 证据保留，本地 scoped commit，不 push。[已完成证据 SHA256 清单](NATURAL_EXECUTION_EVIDENCE_2026-11-26.json)只收录完整原始文件、独立核验与已完成视频，不将正在写入的数据当作完整证据。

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

### 24 秒版本的实际回归结果

重帘 `BI_D_DENSITY_HIGH` 已完成 **45,674 个真实物理步**，`V4_MOTION_DIAGNOSTIC_PASS`、`hard_stop=null`、Native USD 重开，最终 `DETOUR_POINTGOAL_REACHED`。左右 FK 近场最大深度 80.88 / 82.66 mm，左右世界系探索进展 206.16 / 208.42 mm；接近、胸部屈肘前伸、持续交互、后续进展不足、撤回与绕行均有实际记录。布料在线 Native 保护检查 28,789 个样本，无失败。此次没有复现旧重帘 SIGSEGV；旧故障根因仍未知，不能称为已修复。

- [重帘侧面完整视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_D_DENSITY_HIGH_s0001_naturalv4_d500_h1050_e035_a120_p120_src5719ae8c_exec9b1cb3d2_render5182c510/side.mp4)
- [重帘正面完整视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_D_DENSITY_HIGH_s0001_naturalv4_d500_h1050_e035_a120_p120_src5719ae8c_exec9b1cb3d2_render5182c510/front.mp4)
- [重帘双手近景](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/videos_v4/BI_D_DENSITY_HIGH_s0001_naturalv4_d500_h1050_e035_a120_p120_src5719ae8c_exec9b1cb3d2_render5182c510/hand_closeup.mp4)
- [重帘 1080p 三视角合集](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/v4_2_heavy_actual_video_qa/actual_heavy_full_system_1080p.mp4)
- [真实视频抽帧检查](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/v4_2_heavy_actual_video_qa/actual_frames_contact_sheet.jpg)

三视角各 2284 帧、228.4 秒、10 Hz，无黑帧，全部解码通过；1080p 合集同样逐帧解码通过，SHA256 `ba2a3cb87747ef6ab1cf95d3948b682c65df310255ab161cc6e7361690a0f1e3`。第四格为明确事后分析的真实运动曲线。视频没有增加物理帧或伪造学习预测。前视角有实际布帘遮挡，侧面和近景清楚显示接触。

重帘原摘要的撤回判断仍为 false，具体原因是阶段切换步的零目标在下一控制更新才写入，残留目标最大值 0.193 mrad，下一保存步（5 ms 后）为零。[独立精确步号核验](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/v4_2_actual_heavy_retract_v1.json)在不超过一个 20 ms 控制周期的范围内验证两手身体局部后移 146.43 / 137.31 mm、跟踪误差 99.07 mrad，结果 `VERIFIED_BOUNDED_RETRACT`。原始摘要不回写。

2 cm 隐藏墙新版本完成 **23,631 步**后，左手与布料第 746 个三角面触发 `OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN`，5 mm 保守包络核验无法继续确认安全，因此 `NATIVE_CLOTH_ENVELOPE_UNVERIFIED` 停止。它不是实际穿透证明，也不是 BLOCKED 标签；不调大容差掩盖该停止。三视角诊断视频已经完整解码通过；该条件隔离，其余独立条件继续。8 cm 新版本已完成 **44,902 步**，无硬停止，绕行到达 PointGoal；三视角完整解码通过。它仍不是独立左右通行标签。

为打通新的监督数据路径，已用同一冻结 ONNX 对普通布帘、刚板、8 cm 旧健康运行、重帘新运行的首次判断前 FALCON 历史分别逐步复算 **5197 / 3618 / 5272 / 5872** 次，全部目标逐字匹配。控制器状态、同一物理步的机器人与布料状态派生保存于 `natural_outcome_states/`。这只是显式状态准备，绝不计作已执行的左右结果；原生求解器 warm start、接触缓存与内部 RNG 未序列化。

串行接续为：七项代表运行及视频完成后，独立进程分别重开源 USD、恢复并读回显式状态，在原关节与物理保护下执行左右候选后续动作；再继续同一份其余 42 条场景增量。最早 `v4_2_independent_candidate_regressions` 登记 12 次、192,000 步；下述实际失败和修订各有独立账目，不把旧未花费额度与新额度重复相加。当前恢复接续使用：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/run_sim5090_natural_outcomes_then_coverage.py --after-queue v4_2_budget24_representatives --queue-name v4_4_independent_candidate_regressions --coverage-queue-name v4_2_natural_remaining_static_and_cloth49 --supersedes-increment v4_3_independent_candidate_regressions
```

活动进程存在时不重复启动。[串行接续 checkpoint](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_4_independent_candidate_regressions/state.json)保存实际任务和剩余状态。正式新监督 episode 与新 M0–M6 训练仍为零；全部任务尚未完成。

### 独立后续动作已运行两次；静稳故障的具体修订

重帘同一首次判断状态的左候选已实际运行两次，各自原始目录带 worker 哈希：`src0ea83fb8` 为 6,443 步，`src42342e29` 为 7,896 步。显式机器人/布料状态恢复读回匹配，第一项独立 200 Hz 布料核验通过，但两项均未通过最终速度条件，均保留 UNKNOWN。第二项最后速度为 0.13649 m/s，静稳阶段全部 1601 个样本仍有偏航命令（-0.08565 至 -0.02313 rad/s）。`world_velocity_command` 因非零偏航选择 walk mode，零平移指令没有真正切到站立。这是实际控制路径错误，见 `diagnostics/actual_candidate_settle_walk_flag_error_v1.json`。

后续动作 V3 改为静稳/释放阶段显式 `VelocityCommand(walk_mode=False)`、三轴命令为零，并记录实际 `policy_walk_flag`；保留原关节及最终速度限制，要求连续 0.5 秒实测静稳。当前 `v4_4` 增量最多 12 次、211,200 步、每次物理 500 秒，额外 timeout 650 秒。旧 `v4_2`、`v4_3` 各实际花费一次，原始失败保留；每次升级替代前版未花费的 11 个启动名额，仅增加一次回归余量，不重置账本。

V3（worker `4467ff55`）现已实际完成 **5,588 步**、5,589 个保存状态，退出码 0，无硬停止，撤回/后退后静稳成功。最终速度 **0.006782 m/s**、倾角 **0.026705 rad**、连续满足静稳条件 **1.435 秒**；静稳阶段 401 个样本的 walk flag 全为 0、命令严格为零。独立审核的所有关节/负载/显式状态/时钟/布料检查均通过，5,589 个同刻布料样本全部 `DISCRETE_200HZ_5MM_CLEAR`。该候选没有完成全身通行，也没有固定墙全管道阻挡证明，故最终仍为 **LABEL_UNKNOWN**，不是把静稳修复等同于科学标签。原始回归在 `natural_candidate_outcomes/..._left_src4467ff55/`；精确核验见 `diagnostics/actual_candidate_explicit_stand_v3_regression_v1.json`。七项主队列及串行接续已自动恢复，当前空场正在实际运行。

### 左侧固定帘幕取得完整实际通过过程

`BI_C_LEFT_EDGE_FIXED`（worker `5719ae8c`）完成 **26,893 步**，无硬停止，`PASSAGE_POINTGOAL_REACHED`。5 m 接近、胸部屈肘抬臂、连续探索、受保护后续前进和到达后方目标都有同步机器人与真实布料节点。三视角各 **1345 帧、134.5 秒、10 Hz**，无黑帧且完整解码通过。另有 [1080p 完整合成视频](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/v4_2_left_fixed_actual_video_qa/actual_left_fixed_full_system_1080p.mp4)，同为 1345 个真实采样帧，第四格明确标记为事后遥测，SHA256 `508cd4df0da449f0a67dd183848041374c1b928647725be195bffd527af8b042`。已查看 85/94/100/108/126/133 秒的正面与侧面实帧，双手保持胸部前伸，布帘真实变形让开，机器人实际穿过并到达后方。

首次判断前 4,969 次冻结 FALCON 调用逐步重算，目标误差为零；合法输入导出 2,790 个 200 Hz 样本、196 特征，未来及禁用真值覆写不改变输入。包含终端恢复状态的 2,791 个机器人/布料同刻样本均通过独立 5 mm 几何核验。该次中央路径成功不直接赋给左右候选，仍等待分别实际执行的独立结果。

为避免误报，checkpoint 对独立候选按实际 raw 路径去重；同一父 episode/侧别的不同 worker 回归均计为真实启动，但不计为新的训练 episode。56 场景 CSV/画廊分别列出旧固定站位数据与新自然动作监督计数。移动支撑/门当前缺少完整动态支撑历史时，渲染器明确拒绝回放，不把冻结支撑位置的视频冒充原场景动态。

### 七项代表运行已结束，空场速度回归已实际启动

当前 `v4_2_budget24_representatives` 为 `QUEUE_COMPLETE`，表示七次实际尝试已收尾，**不表示研究完成**。四项完成受保护 PointGoal（重帘、8 cm 墙、左边固定、刚板）；2 cm 墙在布料保守几何无法认证时停止；空场在抬臂期间触发 0.20 m/s 法向速度保护；普通布帘发生 SIGBUS。六项有完整摘要，共 **187,950 个准确主循环物理步**；普通布帘另保存至少 **11,000 个完整步**，最终准确步数未知，不能按 Runner 的缺省零计为零运行。

刚板本次完成 **31,452 步**，无硬停止，真实 Native 手部接触触发 STOP 后绕行到目标，三视角视频完整解码通过。其合法前缀 1,165 个样本；首次判断前 3,618 次冻结 FALCON 目标逐步复算误差为零。

空场失败出现在 `ARMS_EXTENDED` 的 73.49 秒，左/右手法向速度为 0.211677 / 0.094077 m/s；左手超过既定上限，实际停止并撤回，最终未完成 PointGoal。保留旧试验，新独立队列 `v4_3_empty_control_speed006_single` 已启动 Isaac，把身体连续/抬臂阶段速度命令从 0.08 降到 0.06 m/s，其他姿态与真实关节、手速、负载限制不变。新执行参数 SHA256 前缀 `9e0bf943`，不是重复原 episode。

普通布帘进程退出 **-7（SIGBUS）**，最后 stdout 到仿真 59 秒，仍处于远距离接近；保存分块至第 10,999 步，全身尚未与障碍交互。60 秒看门狗的 Python 栈不是故障瞬间 Native 栈；没有日志证据支持把它归为碰撞或材料导致。内核日志未提供对应错误，`/dev/shm` 使用约 85 MiB / 24 GiB，磁盘仍有约 1.1 TiB 可用。后续安排一次单独 GDB 实际复现，分别保存截获信号、inferior 退出码、debugger 退出码和 Native 栈；不能将 debugger 成功退出解释为物理成功。

当前串行入口为：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/recover_sim5090_empty_then_continue.py
```

它正在运行，不要重复启动。状态和完整命令在 `continuations/v4_4_empty_and_native_control_recovery/state.json` 与 `budget_registration_v1.json`：先完成空场低速实际回归，再做普通布帘 Native 复现，接着恢复原独立左右结果队列；其余 42 项改用单独恢复入口读取真实控制回归。该增量最多两次、120,000 步：转移上一份未花费的一个空场回归名额，仅净增加一个 Native 复现名额。原 42 项未花费预算按原哈希转移，不重复加预算；旧 V5/V6 不变。门四项仍单独隔离，缺失材料三项仍缺失。

已实现请求的共享双手/独立身体及动作历史 GRU，以及普通拼接 GRU 的结构消融入口 `sim5090_natural_gru.py`。仅在真实合法左侧固定历史上完成 CPU 因果性功能检查：196 个输入按左 50 / 右 50 / 身体 91 / 动作 5 分组；覆盖未来观测为 NaN 后过去输出逐字不变，完整与截断前缀最大差 4.5e-8。**两个网络尚未训练，此检查不是算法结果**。新自然动作有监督 episode 仍为 0，M0–M6 新训练仍为 0；不得拿旧 400 条固定动作数据抵扣，也不选择没有依据的主模型和备选。
