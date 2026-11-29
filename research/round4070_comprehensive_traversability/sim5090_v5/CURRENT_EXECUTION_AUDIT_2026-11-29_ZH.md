本轮结论：已经实际运行修订后的普通布帘动作，取得同步物理记录及一条三视角失败视频；尚未获得可复现的普通布帘全身直接通行。这个共同执行器问题仍阻止规模化监督采集。不能把撤回、绕行抵达 PointGoal 或代码测试通过写成普通布帘通过。

截至 2026-11-29 19:56 HKT：11 次已结束的真实运行、459001 个 PhysX 步、4 个实际启动场景；本轮新增结束 3 次、151743 步。第 12 次修订运行已启动。完整左右监督 0 条、正式训练 0 项、真实 Y_now 分支 0 条、视频 1/8。新动作版本尚无认证参考侧；历史两个未退休单侧结果不自动继承为新版本通过。

精确计数、当前进程、最后物理步、服务 cgroup、源码哈希和门禁见同目录 `ACTUAL_EXECUTION_SNAPSHOT.json`。完整逐项命令见 `EXECUTABLE_EXPERIMENT_INDEX.csv`，56 个原始场景逐层产出见 `SCENE56_EXECUTION_LEVELS.csv`。这些是本次审计快照；实时状态位于 `outputs/.../sim5090_v5/state.json`。

11 次结束运行的真实资源采样见 `ACTUAL_RUN_RESOURCES.csv`：全局观测 GPU 峰值 5063 MiB，worker RSS 峰值约 4935 MiB。采样每物理秒一次，属于观测峰值，不声称覆盖采样间的瞬时峰值；独立原生资源停止机制保留。

本轮普通帘幕的实证诊断

1. 旧 `repair2_repair4`：中央探索 12 秒、侧向探索 12 秒，分别没有任何满足局部几何＋变形条件的手部交互样本。双手真实 FK 有前进，但中央结束最前端仍距估计帘面约 10–13 cm。不能说这两个阶段已充分接触帘幕。
2. 同一旧运行的 PASSAGE 才出现双手交互：局部布料位移约 0.27 m。35 秒内骨盆仅前进 0.421 m，双手前进 0.385/0.394 m。原通行代码只是胸前参考加小幅肩外展，没有持续开帘轨迹。旧记录必须保留；其预算内未通过不能证明物理不可通行。
3. 身体高度变化只有毫米至约厘米量级，当前证据不支持把失败主要归因于明显下蹲抵消。微小步态命令的实际世界前进不足、探测前站位及通行参考才是直接证据支持的问题。
4. 卸载后手部退出并恢复跟踪，横移进入约 -0.25 m 合法候选附近；SIDE_EXTEND/SIDE_PROBE 均实际发生。修复撤回横漂确实没有解决通行本身。
5. `executor5`：可见站位前移，横移后再次接近，加入持续开帘和已有 0.12 m/s 步态。实际身体从通行起点前进 0.750 m，到达初始平面后约 0.208 m；双手存在大量同步交互及真实布料变形。34268 步时左手触发 `NATIVE_CLOTH_ENVELOPE_UNVERIFIED`。保守包络见证约 5.0615 mm；这不是已经确认的实际穿透，更不能取消保护或生成 BLOCKED 标签。
6. `executor5_repair6`：增加先开帘再前进，35 秒身体前进约 0.625 m，但未完成全身通过。之后安全撤回、绕行到目标。离线检查发现 PASSAGE 原先漏用了同一手速保护：近场法向峰值 0.2102 m/s，合速度峰值 0.5396 m/s，超过原 0.20/0.50 限值。该记录被排除，不作为不可通行负例。
7. 抬帘修订另发现控制条件错误：要求实际手间距 >=0.50 m 才允许身体前进，而当前有界参考只能达到约 0.44 m，导致通行前进命令恒为零。这是执行器错误。已取消这个“手间距代表开口”的前进前提，保留六秒准备、真实手位在前、关节/手速/稳定性/原生碰撞保护；增加胸肩高度的开帘参考。修订必须由真实新运行验证，不能倒改旧结果。
8. 普通布帘直接通行仍未认证。`NATIVE_ALL_BODY_CLEAR_INSIDE_ORIGINAL_WIDTH` 仍需实际全身原生碰撞体越过原平面及独立布料审计；绕出原帘幕宽度后的 PointGoal 从未用于正标签。

`diagnostics/curtain_execution_audit_v1/CURTAIN_PHASE_METRICS.csv` 和 `ACTUAL_CURTAIN_TRAJECTORIES.png` 保存逐阶段测量。距离始终参考初始可见估计平面，使用原生手碰撞顶点的固定世界 +X 支撑；10 cm 是近场探索上限，通行确认阶段另行执行，不能混成探测深度。

旧 V4 对照：现有场景表中普通布帘有 6 次 motion diagnostic pass，但自然动作有效监督数为 0。抽查 `BI_A01_BASIC_CLOTH_s0022_cfgdb98be1e...exec8db0e263` 的真实结果是 `DETOUR_POINTGOAL_REACHED`，左右独立候选审计均 `LABEL_UNKNOWN`。没有发现可直接作为“同配置已认证全身通过”的 V4 正例；不得将旧固定探测正例或绕行成功替代。

源码及队列修复

- 沿用 `sim5090-natural-v5.service` 和同一 manifest，任务边界停止派发再版本化更新。没有第二个采集服务，没有重新生成 56 场景计划，没有修改 FALCON/ONNX/PPO、旧原始 trial 或冻结模型。
- 已将变采样率布料审计放入独立 `audit_sim5090_cloth_v5.py`，保留旧审计器。逐样本严格配对：远处接近 50 Hz，交互阶段 200 Hz，最后多出的布料 tick 必须有真实同钟机器人记录；不插值、不宣称整个接近阶段也是 200 Hz。真实 USD 重开和 39 个原生碰撞体绑定已检查。`repair7` 已实际完成 45348 个布料样本的独立几何审计，交互 200 Hz、最大接近采样间隔 20 ms，结果 `DISCRETE_MIXED_50_200HZ_5MM_CLEAR`；它仍因通行动作未实现而没有标签。旧失败报告保留；修时钟不代表已经通过穿透审计。
- `reference_audit_v3.json` 分开记录物理有效性和参考标签有效性。控制超时、缺少动作、速度超限、几何未验证都不转成负例。新标签、辅助无标签历史和早停真值分别入库；不改 V5/V6 历史标签意义。
- `sim5090_v5_readiness.readiness` 要求**当前动作版本**空场完整通过、普通帘幕至少两个 seed 的实际全身通过、刚板受阻/恢复。近墙、重帘及镜像两侧仍作为优先代表验证。共享执行器未验证时阻止大规模参考采集；版本与物理配置不变的失败任务按配置隔离，剩余任务和预算保留。
- 新修订中每次启动前检查实际配置及代码 SHA。56 个原先 dirty scene plan 字节与本轮开始前记录完全相同。源哈希差异通过版本链登记，不改历史文件。
- 两侧强制参考是独立真值实验。不能冒充模型自主选侧。M0 在线适配、冻结模型在线适配另有模式，左右同分优先右；有限两侧机会、共享探索和安全预算。实时模型只使用合法历史，候选方向来自 Y_ref 模型，实际放行提议来自真实 Y_now 模型及 Calibration 规则，随后仍需受保护的候选确认。
- 最终导航只有 PASSABLE/BLOCKED；预算耗尽为 BLOCKED。若有独立有效正例真值，拒绝必须算 false-reject。技术无效与缺失参考真值保持 mask。

R1–R3 的实际实现和限制

| 项目 | 真实实现 | 当前实证 |
|---|---|---|
| R1/M1 | `sim5090_predictive_memory.PredictiveMemoryNetwork.encode`：共享左右 GRU、Body-Action GRU、四状态头、`marginal_loss` | 真实 Train 历史小规模反向传播；不是正式五初始化比较 |
| R2-M | `sim5090_predictive_memory_v5.StageMemory`：两头、Query/Key 含动作阶段/候选条件，当前隐藏直接连接，90 秒因果缓存 | 流式/整段、padding、未来修改不影响当前等检查通过；卸载后不清中央历史 |
| R2-P | `response_targets` + `planned_response_mask`：100/250/500 ms 真实位移/跟踪/effort/身体变化；当前注册策略条件；跨阶段和末端 mask | 实际辅助预测损失参与反向传播；未来实际控制修正不进输入 |
| R2 | `PhasePredictiveMemory(memory=True,prediction=True)` | 两模块同数据/同入口；真实梯度检查通过，性能收益未证实 |
| 离线 R3 | `train_sim5090_v5_continue_value.py`：Train 家族 OOF，不混隐藏空间，固定剩余预算 | 仅 Y_ref 继续观测代理价值；不拥有早放行权 |
| 真实 Y_now R3 | `train_sim5090_v5_now_value.py`：真实两次前缀执行、家族 OOF 概率＋当前观测、真实后续代价监督 | 可执行；等待真实分支及每折类别支持，尚无正式结果 |

物理有效但没有参考标签的 Train 历史可以进入 R2-P 辅助损失；监督标签全为 -1，不计有效监督条数。held-out 不用于辅助训练。源码位置及具体行号记录于 `ACTUAL_EXECUTION_SNAPSHOT.json`。

本轮补齐的实验入口

| 项目 | 可执行入口与自动触发 | 尚缺证据 |
|---|---|---|
| A1–A10、M1–M6、R1/R2 系列 | `train_sim5090_v5_formal.py`，同一 `sim5090_v5_stage_hooks.advance` 触发，五初始化 | 达到 120/400 有效左右配对、P/B/配置/场景家族与四角色支持；目前 0 正式拟合 |
| A11 | `sim5090_v5_mechanisms.fit_free_response`、`ResidualInputMemory`，正式方法名 `A11_INTERACTION_RESIDUAL` | Train 空场拟合已实测；增加交互残差的正式独立重训待数据 |
| A12 | `matched_history_pairs`、`repeat_dispersion`、`prefix_similarity`、`consistency_loss`，正式方法名 `A12_MATCHED_HISTORY` | 真实匹配 Train 墙/无墙与同配置重复仍不足；没有用合成配对冒充实验 |
| M0/E1 在线 | `sim5090_v5_e1_online.FrozenE1Online` + worker `--decision-mode e1`，同一队列自动追加有界验证 | 已在 600 帧真实 Train 空场历史上评价 30 次，出现三种原始规则；尚无新物理闭环结果 |
| 真实早分支 | worker `--early-probe-s 2` / `6`；`sim5090_v5_early_branches` 登记、逐 tick 核查共同前缀 | 尚无真实 Y_now 运行结果；完整参考标签不能替代 |
| Y_now 概率拟合 | `train_sim5090_v5_now.py`，仅实际执行前缀及实际尝试侧监督 | 等待真实分支；不把更早时刻或另一候选强行赋同标签 |
| A13/episode 风险 | `calibrate_sim5090_v5_episode_risk.py` + `train_sim5090_v5_now_value.py` | 整个 episode 各次放行均纳入评价；正式风险/停止收益仍待真实数据 |
| 冻结模型真实闭环 | `sim5090_v5_live_model.py` + worker `--decision-mode model --online-registration ...` | 自动等待真实 Y_now checkpoint、Calibration、Y_ref 候选选择器；未宣称运行完成 |

A11 使用上一帧合法本体与已执行命令预测下一帧空场自由响应，拟合及尺度只来自 Train 空场，再以实测偏差构成交互残差。它是 R1 输入消融，不是新增主要架构。已检查因果、流式等价、未来不变及真实梯度。

A12 用登记的外部物理匹配家族确定有墙/无墙候选，权重由合法命令和反馈整段过去差异、Train 重复尺度决定。出现响应分化后，运行最大距离 mask 永不重启一致性；不强制概率为 0.5。匹配损失真实加入梯度。没有真实配对时是 WAITING_FOR_DATA，不是 COMPLETED。

Calibration 在完整 episode 上模拟固定预算、固定概率及 R3 规则，独立家族采用所有时间/重复的失败最大值，有限阈值网格给出多重选择后的风险上界，同时报告 FP、FN 与放行后失败率。纯虚拟受保护开发可以在明确披露小样本不确定性的经验校准规则下评价；`risk_bound_supported=false` 时绝不宣称满足 5% 保证，也不把统计置信度当行政授权。最终仍严格二分类。

8 cm 墙振荡的新增实际分析

使用冻结 M1 shared/concat 各五初始化，在已使用的 15 条 Train/Validation 历史、10 个物理配置上重新计算真实因果稠密预测，输出 750 行频谱/滞后测量。没有打开 Test/Confirmation 观测，没有训练新模型。主要分数频峰中位数：2 cm/6 cm 墙约 1.542 Hz，8 cm 墙约 1.584 Hz，镜像固定/mesh/PVC 约 1.53–1.58 Hz。shared M1 与右膝零延迟关联在多条件中重复出现；墙条件约 -0.64 至 -0.80。

这支持“步态关联并非只在一条 8 cm 样本出现”，仍不支持因果归因或残差输入一定改善。缺少严格匹配的空场、重而可通过、不同墙距及位置扰动独立配置；所有这些旧数据已参与研究，不是全新确认集。

实际文件：`diagnostics/multicondition_oscillation_v2/MULTICONDITION_SPECTRAL_LAG.csv`、每条真实概率 NPZ 及 `complete.json`。A11 的正式收益要在同一分组划分、同一五初始化消融中检验。

场景、样本和预算口径

- 仍为原始 56 Scene ID；3 个真实材料资产缺失保留，不伪造实验或视频。
- 209 个名义配置、189 个有效物理参数组、154 个匹配家族是**登记口径**，不是实际完成数。V5 实际启动场景和逐层结果以 56 行快照为准。
- 左右两个初始状态独立运行构成一条可比配对；不同前缀不算新物理样本；技术失败与无标签辅助历史不算 120/400。当前仍没有正式完整左右配对结果。
- 当前基础登记最多约 418 对；不声称已能完成 2120。最终更多独立物理配置扩展尚未登记，必须在执行器及有效场景验证后继续，不能通过重复空场或少数隐藏墙凑数。
- 增量预算仅登记一次：修复上限 8→12；真实早分支 32→48（6 Train 家族＋其他三角色各 2 家族，左右×两个前缀）；另 16 次受限在线开发评价。旧账本和已消耗次数全部保留。没有隐式无限重试。
- 不在当前数据不足时排名主/备方法。M0 的 RESPONSIVE 仍为谨慎继续，不直接 PASSABLE。

视频及可恢复状态

本轮仅一条诊断合成，计入全轮最多八条额度：

`outputs/round4070_comprehensive_traversability/sim5090_v5/representative_videos/BI_A01_BASIC_CLOTH_d0_s31_right_executor5_composite.mp4`

正面／侧面／双手近景，源控制时间约 80–171.4 秒，91.4 秒、10 fps、914 解码帧、0 黑帧。源为同次机器人、真实布料节点和动态物体记录，没有新 PhysX 步、没有插帧。视频保留失败，没有模型预测伪装成动作控制；旧叠字的“V3/no trained model”是继承显示文本，不代表已训练 V5。真实技术结局以索引中的 `TECHNICAL_STOP; NOT A BLOCKED LABEL` 和原始 summary 为准。

`VIDEO_INDEX.md`、`video_quality.json`、视频 SHA256 和 `failure_diagnostic_contact_sheet.jpg` 均留本机；没有为每次重试生成视频。

独立服务已启用，`Linger=yes`。实际进程位于 user manager 的 `app.slice/sim5090-natural-v5.service`，不是 Codex 会话 cgroup。只有一个 Isaac worker；GPU 采集、渲染、训练串行。`Restart=no` 意味着安全/技术停止不会自行无限重启；修复后用下面同一恢复入口继续，不重复创建队列。

```bash
cd /home/ivy/curtein/round4070-g-5090
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/sim5090_v5_control.py status
systemctl --user status sim5090-natural-v5.service --no-pager
loginctl show-user ivy -p Linger
# 若服务已停止，修复当前明确问题后恢复同一个队列；运行时此命令不会启动副本。
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/sim5090_v5_control.py recover
```

尚未实现的部分明确保留：超过近场后通过真实视觉信息进行新障碍复查，尚未接入该物理 worker；目前使用原生安全检查 STOP/绕行，不能冒充视觉闭环。模型第二候选的提前放行尚无相应独立校准数据；保守保留停止，不用第一候选标签外推。所有全系统性能、五初始化方法排名、2120 条有效数据和新确认集结果均未完成。

在线开发记录分别保存放行/确认提议和实际确认结果。目前尚未形成实际闭环方法性能表；最终导航的 FP 不能代替模型提议后的失败率。提前分支风险评价入口按首次实际放行机会计算失败，不用事后安全停止把放行错误抹掉。

本轮代码验证：44 项检查通过；真实 Train 历史上的 R1、R2-M、R2-P、R2、A11 各一次优化器步及 M0 30 次在线规则评价只用于实现验证，正式训练数仍为 0。本地保存 scoped commit，不 push。原 56 个 dirty 场景计划、旧原始 trial、冻结模型和失败记录保持不变。
