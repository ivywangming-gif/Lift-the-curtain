# SIM5090 V3 当前研究报告

**最新实证见 [2026-11-27 实际数据、视频及 M1 结果](NATURAL_DATA_VIDEO_AND_M1_PROGRESS_2026-11-27_ZH.md)。** 密度批次已完成 9/40 项及 16 次左右候选验证，共 471,542 个物理步，接纳 7 条新监督 episode；累计自然连续动作完整监督候选 **13 条 / 11 配置（P7/B6）**。PVC 第二个重复正在执行，旧账本不重置。新增 1080p、205.1 秒真实三视角对照视频，以及 5 初始化共享双手 M1 和 5 初始化普通拼接结构对照。它们只拟合固定的 4 条 Train 记录，未加载独立评估数据；真实 BLOCKED 训练序列在 75% 历史处仍有 0.991–0.997 的通行分数，说明末端拟合尚不足以支持序贯提前决策。新 M0–M6 公平比较、风险校准及学习导航闭环未完成。下文为较早固定站位快照，不代表最新自然动作结果；[较早接续记录](NATURAL_CONTINUOUS_EXECUTION_2026-11-27_ZH.md)保留当时状态。
**更新：** [最新 M1 Validation 与队列接续记录](NATURAL_M1_VALIDATION_AND_CONTINUATION_2026-11-27_ZH.md)取代上面的旧批次状态。截至 13:41 UTC，新物理批次已完成 34/40 项、1,662,415 个物理步；完整监督 21 条/13 配置（P14/B7），全局自然动作监督 27 条/19 配置（P17/B10）。M1 及拼接结构各五初始化已在两个预分配 Validation 配置上产生实际因果前缀预测；虽末端两条均正确，8 cm BLOCKED 样本在 75% 历史时仍给出 0.955–0.999 通行分数。未拟合阈值，未读取 Test/Confirmation；不据此评选方法。

**状态：未完成，研究仍在进行。** 本报告以 2026-11-26 刷新的 V3 checkpoint、真实 Isaac 队列状态、episode metadata、PhysX 参数回读及视频索引为准。它记录已取得的证据和当前技术缺口，不把计划、启动记录或单纯 USD 加载成功等同于实验完成。

## 历史固定站位结果（不计新增自然动作）

| 项目 | 当前实证状态 |
|---|---|
| 研究机器 | Ubuntu 24.04.4、RTX 5090 32 GB、Isaac Sim 5.1、Isaac Lab 0.48.0；V2 与冻结证据未改写 |
| Isaac 运行 | 115 次启动；627,022 个主探测步 + 298,715 个后续分支步 = 925,737 个已报告物理步；3 次 SIGSEGV 的准确步数未知 |
| 场景矩阵 | 原始 56 行完整保留；53 个 Builder-ready 场景均有至少一次运行记录，3 个真实材料缺失场景保持缺失 |
| Native 接触 | 9 次运行记录到 Native 手部接触采样，全部属于 `BI_A02_RIGID_BOARD`，且撤回验证通过；其余场景尚无已确认的 Native 手部接触。PhysX contact-report 事件通道当前记录为 0，不能替代 tensor 接触证据 |
| 双手数据导出 | 40 条；32 条分支结果监督资格；整体标签 P/B/U = 17/14/9，左右标签见 checkpoint；18 个物理配置组 |
| 数据划分 | 40/40 条仍为 `UNASSIGNED_CONFIGURATION_GROUP_SPLIT_REQUIRED`；训练准入 0 |
| Domain Randomization | 普通布帘完成 4 个 LHS 物理配置 Native USD/PhysX 参数回读，均无手部接触；这是配置实现证据，不是布料交互有效性证据 |
| 视频 | 9 个通过解码检查的视频目录，覆盖 4 个不同 Scene ID；未覆盖所要求的 5 m 接近至后方 2 m PointGoal 完整导航 |
| V3 学习 | Action-Conditioned Bimanual GRU 与 M0–M6 的 V3 重训、风险校准、固定/自适应闭环对照均未开始 |
| 完整导航 | 当前运行器仍是固定站位探测/撤回及分支后的离线通行审计；尚未实现并验证完整接近、边探测边行走、绕行/通过和 PointGoal 流程 |

计数来自 [PROGRESS_CHECKPOINT.json](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/PROGRESS_CHECKPOINT.json)。40 条导出样本中左右标签计数分别为：左 P/B/U = 16/14/10，右 P/B/U = 17/15/8。它们包含 UNKNOWN，且未按配置组隔离，不能用于当前 V3 的公平训练/测试结论。45 次独立 paired-run 审计中另有 5 次未导出，因此 run-level 的 P/B/U 与 export-level 计数不同。

## 本轮真实运行

队列 `v3_paired_broad_seed005` 对 17 个代表场景各执行一次 paired probe。普通布帘、空场、无隐藏墙、右边缘固定布帘和开孔 mesh 代理获得 PASSABLE/PASSABLE 分支结果；刚板、4 cm 与 8 cm 隐藏墙获得 BLOCKED/BLOCKED 结果。2 cm 墙出现一侧 UNKNOWN；三角固定、四角固定及高密度/厚度条件有 UNKNOWN 或关节速度技术失败。两底角固定场景在第 2,970 步触发 `CLOTH_NUMERICAL_OR_ATTACHMENT_LIMIT`，未验证撤回。6 cm 墙及密集 mesh 代理进程以 SIGSEGV 退出，步数未知、无标签。mesh 结果仅代表代理结构。

上述 PASSABLE/BLOCKED 标签来自独立的后续路径结果或全身几何证据，不代表前面的双手已与布料发生接触。`BI_B_WALL_04CM` / `08CM` 的阻挡结果由独立全身路径几何证明支持，接触门禁仍未通过。

另完成 3 个普通布帘 LHS 新配置（seed 17/18/19）。每个运行有 6,401 个主物理步、Native USD reopen、PhysX 参数匹配读回及已验证双手撤回，Native hand-contact 计数均为 0。其独立分支标签依次为 UNKNOWN/UNKNOWN、PASSABLE/PASSABLE、UNKNOWN/UNKNOWN。四个 LHS 配置均列于 [PHYSICAL_DOMAIN_RANDOMIZATION_V3.csv](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/PHYSICAL_DOMAIN_RANDOMIZATION_V3.csv)，状态是 `CONTACT_NOT_CONFIRMED`，未标记为 physics-valid。

本轮全体 raw resource telemetry 共 3,275 个采样点：GPU 峰值 5,063 MiB、进程 RSS 峰值约 3,651 MiB、最低可用系统 RAM 约 16,419 MiB。资源未触发既有停止限制。3 个 SIGSEGV 均保留原始日志并作为失败记录；不把失败运行补成标签。

随后执行 `BI_A02_RIGID_BOARD_s0020_jv250`：Native USD reopen 成功，4,545 个 5 ms 物理步完成，记录 213 个 Native tensor 手部接触采样及 17 个机械力采样，协调停止原因为 `NATIVE_OBSTACLE_CONTACT_STOP`，双手撤回位置误差分别小于 0.3 mm。它是刚板诊断运行，不是正式 episode。新增的 articulation-root contact-report API 记录 `/World/envs/env_0/Robot/pelvis`、阈值 0，但轮询和回调仍均为零事件；tensor 接触数据存在，因此空事件日志说明报告通道未工作，不能解释成无刚板接触。

对普通布帘 seed19 做了独立只读碰撞几何复核。使用 6,402 个同步 cloth/robot 样本、39 个经过验证的 native 刚体碰撞形状和 1,536 个 cloth triangles，cloth 状态间隔为 5 ms。19,883 个广相候选 triangle-shape pairs 的窄相结果全部是 `DISJOINT`；真实闭集相交为 0，保守包络重叠也为 0。左右手候选分别为 11,947 和 7,936 对。每一候选对都存在分离面，最小的候选对分离面间隔下界为 11.526 mm；该数值只约束这些广相候选对，不是全局最短距离。结果见 [几何审计 JSON](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/diagnostics/BI_A01_BASIC_CLOTH_s0019_contact_geometry_v2.json)，可复跑实现见 [audit_sim5090_v3_contact_geometry.py](../../../scripts/round4070_g/audit_sim5090_v3_contact_geometry.py)。这说明在保存的 5 ms 状态上，探测中的手部碰撞体没有与当前布料三角网格相交；它不证明帧间连续无接触，也不能证明碰撞求解器在发生几何相交时的响应。

此运行的“无接触”有一个已定位的测量根因：深度使用布料 reset 后全局最小 `x=0.388421 m` 作固定参考，并以 hand collider AABB 的最大 `x` 角点作前沿。左手最大读数处，该 AABB 前沿为 `x=0.440247 m`，而核验过的保守 native 碰撞包络的最大 `x` 不超过 `0.412612 m`，AABB 高估至少 27.6 mm；右手分别是 `0.412642 m` 与不超过 `0.391106 m`，高估至少 21.5 mm。两处手旁最近 Y-Z 投影布节点的 X 分别约为 `0.413776 m` 与 `0.411919 m`。因此“越过初始全局平面 51.8 mm”不是局部布面接触深度；固定参考面和 AABB 前沿共同造成虚高。该证据解释 seed19 为什么深度读数增加却仍没有离散几何相交，支持先校准局部变形布面及 collider support，再检查碰撞求解，而不是把 attachment 失效当成已确诊原因。此诊断没有修改动作或原始试验。

## 56 场景与视频

场景矩阵没有增删。53 个 Builder-ready Scene ID 都至少尝试过 Native 场景运行，但“有运行记录”不等于“物理有效”。当前唯一有重复 Native 手部接触证据的场景是刚板；普通布帘及布帘拓扑/材料场景尚未通过真实手部交互门禁。PVC、mesh、门的已有运行也不能超出其实际代理/场景证据范围外推。

逐场景状态、试验数、标签和视频位置见 [SCENE56_COVERAGE_AND_VIDEO_INDEX.csv](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/SCENE56_COVERAGE_AND_VIDEO_INDEX.csv) 与 [VIDEO_INDEX.md](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/VIDEO_INDEX.md)。[场景视频 gallery](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/SCENE56_VIDEO_GALLERY.html) 保留本机相对路径。现有视频覆盖基本布帘、刚板、2 cm 墙和无隐藏墙等 4 个 Scene ID；最新 batch 尚未制作新视频。没有可靠 cloth 节点历史的运行没有被伪造成原 episode 动画。

## 研究结论与限制

1. **场景覆盖：** 56 个矩阵项均保留，53 个 Builder-ready 项有尝试记录；完成 Native USD/参数回读不等于完成物理门禁。目前无法声称 53 个场景已验证。
2. **布料交互：** 四个 LHS 配置和多次普通布帘试验均能生成并重开 Native USD、读回 PhysX 参数并撤回，但手部接触传感器仍为零。seed19 几何审计证明保存状态下无手/布相交；进一步定位到固定初始全局平面加 AABB 最大角点导致接触深度虚高，现有证据优先支持探测几何度量与实际局部布面不一致，而非 attachment 已失效。刚板上 tensor 手部传感器确实记录到接触；而另一路 `get_contact_report()` / callback 对该刚板回归仍为零事件，root API 诊断未修复这条报告路径。校正度量并通过有界接触回归前，尚无可信 PASSABLE cloth contact episode。
3. **可用标签：** 40 个导出中 32 个达到分支结果监督资格，但物理配置 split 未冻结，故训练准入为 0。UNKNOWN 保留为 UNKNOWN；技术失败和无接触不被转成 BLOCKED。
4. **算法：** V3 Action-Conditioned Bimanual GRU 尚无训练 checkpoint 或测试指标；当前不能回答双手时序、TS2Vec、SupCon 或序贯停止是否有增益。冻结 V2 E1/学习模型尚未由本报告重新审计，V2 400 条数据未充当 V3 确认集。
5. **安全与控制：** 刚性刚板上已有 9 次 Native 接触采样和撤回结果；这不证明边探测边 locomotion 的持续上身跟踪安全。已知 cloth attachment/数值失败及速度限制失败均保留并隔离。模型目前未驱动关节命令。
6. **导航与风险校准：** 尚无完整 5 m 起步、双手连续探测、通过/绕行和后方 2 m PointGoal 实验；无配置级独立 Calibration/Test/Confirmation，不能报告 false-pass 风险上界、coverage 或完整任务成功率。
7. **方法选择：** 暂不指定主方法或备选方法。当前不存在符合 V3 划分与公平比较要求的 M0–M6 新结果。

## 未完成的先决技术工作

- 将固定初始全局平面和 AABB 最大角点深度量替换为同一世界坐标系下的局部变形 cloth surface 与 native collider support 量测，再在原 100 mm 安全上限内做接触/停止/撤回回归；若真实几何相交而无力反馈，再查 collision filtering/PhysX deformable contact。
- 完成保持探测姿态时的有界下身前进与上身持续跟踪单次物理验证；当前有效结果仅覆盖固定站位探测及分支路线审计。
- 根因分析两个本轮 SIGSEGV（6 cm 隐藏墙、密集 mesh 代理）和已有高 IK 速度布帘崩溃；场景级失败继续隔离。
- 在不改变旧 V2/V5/V6 证据的前提下，设计并冻结版本化 V3 配置级 split；只有达到数据准入后才启动 M1–M6 训练和独立校准/测试。
- 逐步扩展 53 个场景的独立物理配置和有效 episode，并生成真实完整导航视频。当前数量与每场景 20 配置 × 2 seed 的目标相差很大。
- 对旧 V2 400 条 cohort 的完整标签、泄漏和 E1 根因审计仍不是本报告已完成的工作；旧数据与 checkpoint 维持冻结。

## 可恢复状态

原始运行、queue state、Native USD、NPZ、summary、日志、物理配置与视频均位于被 Git 忽略的 `outputs/round4070_comprehensive_traversability/sim5090_v3/`。本地最新 checkpoint 将 broad seed 006 记作形式上的下一条命令；但相同固定站位 profile 尚未解决布料接触/连续前进门禁，不建议把重复该队列计作有效研究进展。应先针对上述门禁完成单场景技术诊断，再在新版本 queue 中记录运行。

主要索引：

- [SIM5090 V3 最新执行状态](EXECUTION_STATUS_2026-11-26.md)
- [此前执行状态](EXECUTION_STATUS_2026-11-25.md)
- [进度 checkpoint](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/PROGRESS_CHECKPOINT.json)
- [56 场景与视频索引 CSV](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/SCENE56_COVERAGE_AND_VIDEO_INDEX.csv)
- [Domain Randomization 证据 CSV](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/PHYSICAL_DOMAIN_RANDOMIZATION_V3.csv)
- [视频索引](../../../outputs/round4070_comprehensive_traversability/sim5090_v3/VIDEO_INDEX.md)
