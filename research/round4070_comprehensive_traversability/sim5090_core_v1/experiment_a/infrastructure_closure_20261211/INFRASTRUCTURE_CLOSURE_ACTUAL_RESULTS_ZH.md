# Experiment A：基础实验平台工程关闭结果

日期：2026-12-11。基线 scoped commit：`27d9788`。本报告只总结此次有限的基础设施工程诊断，不启动正式规模化采集、R2-M训练、Calibration、Test、Confirmation 或泛化研究；不修改冻结 FALCON、R2-M 网络或旧协议结果。

## 结论

**当前结论：`NOT_READY_FOR_FORMAL_COLLECTION`。** 多数基础机制已可用于受限工程验证，但 S4（2cm 隐藏墙）在精细网格条件下仍有可复现性风险：粗网格立即释放的一次运行通过本报告冻结的恢复筛查，49×65 网格/API16 的一次匹配流程未通过最终静稳筛查。该场景先隔离；其它场景按矩阵限定用途，不因此停掉独立工程验证。现有证据不支持宣称所有九类场景都已完成物理有效性认证。

遗留工作收敛为一个技术问题：在固定 `49×65 + PhysxSurfaceDeformableBodyAPI position iterations=16 + immediate release + 12s稳定观察` 协议下，复现并解释 S4 2cm 墙的末段运动是否来自柔性体约束响应、控制器平衡恢复，或两者耦合。其余项目限制是样本量、材料标定和任务范围不足，不是已证明的平台故障。

## 执行账本与当前状态

| 指标 | 实际结果 |
|---|---:|
| 账本条目 | 29（G1 23、无G1最小 Native 6） |
| Native 已启动 | 28（G1 22、无G1 6） |
| 实际推进至少一步 | 27，合计 130,164 个显式物理步 |
| 启动前预检失败 | 1，未启动 Native |
| Native 零步启动失败 | 1，PhysX schema Python binding 不存在 |
| 逐条重算 G1 恢复遥测 | 26 条，36,593 个50Hz派生时间点；底层200Hz chunk 哈希验证通过 |
| 新版恢复筛查通过 / 未通过 | 19 / 7；通过只表示恢复姿态及静稳，不代表任务或导航通过 |
| Native guard failure / physical error | 0 / 0；5次任务记录为稳定观察技术超时 |
| 正式标签、训练更新、Calibration | 0 / 0 / 0 |
| 中央累计启动账本 | 已用 1536 / 分配 1537；本次独立关闭队列开销单独记账，未重置累计账本 |

队列为 `FINITE_QUEUE_ENDED`，`worker_pid=null`、无当前任务、剩余任务为空。当前进程检查没有实验 worker；RTX 5090 空闲采样约 540MiB 显存、0%利用率。运行期观测峰值约 12,438MiB GPU、8,031MiB RSS、可用 RAM 最低约24.4GiB、磁盘可用约610GiB，未接近本轮资源上限。四个旧 systemd 单元均为 failed/inactive 历史状态，不是运行中的实验服务。

29条账本记录含1条预检失败；所以“Native启动28次”与“27次实际推进物理步”是不同口径。`PRE_NATIVE_FAILURES.csv` 保留了三类启动问题及处理记录。旧失败条目没有被覆盖。

账本G1任务状态是10条 `COMPLETED`、12条 `TASK_INCOMPLETE` 和1条预检失败。该任务状态沿用运行时的整项验收字段；新分析另有26条G1遥测（22条本轮G1运行和4条PATCH3参照），因此19/26新工程筛查通过并不等于19条job status `COMPLETED`。多个旧世界系回位/运动质量失败与新躯干相对恢复结果不同；五条稳定观察超时也不代表Native碰撞保护触发。

## 受阻与撤回：测量定义及判断

身体最大平移由**首次 `retract` 样本到最后 `final_settle` 样本**之间的根节点 XY 位置相对于撤回起点计算：`sqrt(dx²+dy²)`，并单独保存发生时刻、`dx`、`dy` 和最终位移。它不包含 Z，也不说明运动朝向；仅凭最大距离不能称作“后跳”。同步时间轴以200Hz原始/合法遥测为来源，绘图和CSV时间轴降采样到50Hz。没有在运行期写入根状态；探测及撤回阶段 base command 为0。上肢参考每控制周期最大步长约0.00594rad，最终PD目标最大步长约0.0100rad，未发现撤回切换造成的目标阶跃。effort 是执行器负载代理，不是真实布料外力或冲量。

| 条件 | 撤回期最大XY位移及方向分量 | 结束状态和解释 |
|---|---|---|
| 空场机制对照 | 最大约13mm | 相对手姿及末段静稳通过；与障碍接触不是位移来源 |
| S3 裸墙，立即释放12秒观察 | 179.8mm；峰值点 `dx=+135.0, dy=-118.7mm`；结束 `dx=-30.7, dy=+66.8mm` | 相对手返回1.05/2.18mm；末段root速度p95 0.021m/s、角速度p95 0.044rad/s、手link速度p95 0.039m/s、XY末段跨度6.18mm；足底接触保持，分离包络下界54mm。呈现带恢复步的稳定回正，不是持续弹射。撤回期峰值发生在21.135s。 |
| S4 2cm，粗网格立即释放 | 190.4mm；主要 `dx=-190.2mm`；结束 `dx=-166.4mm` | 新静稳筛查通过，分离包络下界180mm；最大平移作为运动代价保留。单次结果不足以判定普遍稳定。 |
| S4 2cm，49×65/API16立即释放 | 246.3mm；峰值 `dx=-246.2, dy=+8.4mm`；结束 `dx=-234.1mm` | 相对手返回0.64/1.40mm且保守包络分离；但末段手link速度p95 0.130m/s、XY跨度19.1mm超出冻结筛查，故不通过。短暂最大离地计时0.070/0.075s；无持续腾空或native guard事件。 |
| S4 2cm，先前HOLD/ PATCH3记录 | 约145–162mm峰值XY位移 | 遥测显示恢复时出现显著速度/姿态振荡，部分末段速度高；不是身体位移单指标造成的失败。 |
| S5 4cm | 69.8mm；结束 `dx=-43.4, dy=+2.4mm` | 相对手返回0.69/0.65mm；末段root/角/手速度p95分别0.025/0.050/0.056，XY跨度4.96mm；筛查通过，分离下界74.7mm。 |
| S6 6cm，49×65/API16 | 10.2mm；结束 `dx=+7.8, dy=+5.8mm` | 相对手返回0.06/0.24mm；末段root/角/手速度p95分别0.0063/0.0319/0.0288，XY跨度0.85mm；脚底接触持续、姿态稳定、包络分离下界38.4mm。 |

S3裸墙在8秒稳定观察时触发 `LEGAL_PROPRIO_POST_RETRACT_STABILITY_TIMEOUT`，延长为12秒后同一立即释放流程通过；S3有HOLD的12秒运行也通过。因此已确认8秒上限不足以覆盖此恢复过程，不能把超时当作物理穿透或撤回动作失败。立即释放避免了多余固定HOLD，但不消除恢复时间需求。

对 S4 精细网格运行，稳定失败的具体指标是手部link速度p95及末段XY跨度；root速度0.0495m/s和角速度0.1199rad/s仍在冻结限值内。它不是物理保护器触发，也不是“完全回位失败”：相对躯干手姿已恢复且末态几何包络分离。其根因尚未被唯一识别，不能把差异归咎于单一网格参数。撤回前上肢误差RMS约0.044/0.036rad，effort比例峰值0.202，基座命令为0，参考目标变化受限；更强的误差累积、后退控制命令或root写入均没有证据支持。

### 新旧验收口径

旧 `full_return`、`motion_quality` 原值及失败状态全部保留。旧 `full_return` 以世界坐标手端误差阈值判定，因此身体平衡移动会使已恢复的身体相对手姿仍被标失败；旧 `motion_quality` 使用骨盆XY范围80mm和手部高度范围80mm。它们适合保留为历史字段，不足以单独定义危险、脱离或稳定失败。S5在旧 motion_quality 中失败，主要是这些全局范围略超阈值，但新末段运动指标通过；不得据此改写旧标签。

新 `RETRACT_RECOVERY_EVALUATION_V1` 在新运行前冻结：使用13–14s初始姿态与最后1s恢复窗口比较；相对躯干手端误差≤20mm、手方向差≤5°；末段root平移速度p95≤0.05m/s、角速度p95≤0.15rad/s、手link速度p95≤0.10m/s、root XY跨度≤10mm，并要求Native guards无错误。身体整体位移单列为恢复代价。手/前臂与障碍的分离只用离线保守包络证明；包络重叠不证明接触，包络分离也不构成控制输入。该版本是有限工程静稳筛查，不是经过硬件验证的安全标准，也不证明之后能够正常行走。

## 已确认修复与剩余问题

| 类别 | 结果 |
|---|---|
| 已确认修复 | 保留 PATCH3 连续浮点 `wall_gap_m`、USD几何读回及方向净距修复；旧S4的−22.537mm是方向/节点选择错误，修正后为+19.489mm，不是初始穿透。沿用 PhysX107.3 surface-deformable beta 对应参数，不称为 Particle Cloth。 |
| 已确认修复 | 显式Offset在本轮诊断中固定为 Rest Offset 0.00102710m、Contact Offset 0.00602710m。Builder 可选写入attachment overlap参数并读回；不声称已完成材料定标或全局数值收敛。 |
| 已确认修复 | 设备SDK未生成 `PhysxSurfaceDeformableBodyAPI` Python类导致一次零步失败。改用USD `prim.ApplyAPI('PhysxSurfaceDeformableBodyAPI')` 并写入 `physxDeformableBody:solverPositionIterationCount=16`；Native读回确认API、值及Offset均已authored。FALCON位置/速度solver参数保持原值32/8。 |
| 已确认修复 | 首次S8 source revision冲突发生在Native之前；首个S3续跑也因Runner源码漏入revision digest而无法注册。修正revision纳入项后以新不可变任务运行，旧条目保留。 |
| 已确认修复 | S3八秒观察限时对恢复流程不足。固定HOLD并非必要：立即释放、连续受限撤回，在12秒上限内达成同一连续1秒本体静稳条件；撤回阶段不依赖布料节点、碰撞距离或root真值。尝试过的 `MEASURED_ANCHOR_RETURN_V1` 未改善裸墙恢复，没有晋升为默认协议。 |
| 已确认修复 | PVC初始速度峰值由reset后布料激活阶段出现，非G1接触动作。不同碰撞Offset的最小配对运行表明显式Offset把无G1启动最大节点速度从8.542m/s降到0.322m/s、初始attachment漂移从2.522mm降到0.017mm；邻节点最大伸长由1.203降到1.007。该对照改变了接触Offset，物理状态随之不同，因此支持“初始化/接触参数耦合”的根因，不是单变量材料因果证明。 |
| 不支持的PVC修复 | 将support拟合到条片未消除异常：原始变体峰值8.640m/s，显式Offset变体仍3.415m/s且attachment漂移约27.8mm。该方案不采纳。保留原始和拟合失败数据。 |
| 未关闭、需隔离 | S4 2cm精细网格/API16运行最终静稳未通过；与粗网格单次结果不一致。没有足够重复数分离网格、柔性体约束及机器人平衡恢复贡献。S4不进入正式采集。 |
| 后端限制 | Isaac Sim 5.1 / PhysX 107.3 surface-deformable beta未提供可用的deformable原生接触报告、精确冲量或完整内部接触历史。报告采用节点形变、手部/关节/IMU响应、有效刚体脚接触及配对对照；没有捏造外部接触力或首次接触时刻。NVIDIA 107.3文档列出 deformable body contact reports 不支持、static friction 不支持，并注明 Particle Cloth 正由 surface deformable bodies 替代；见[Physx Deformable Schema](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/physx_deformable_schema.html)和[Known Physics Limitations](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/current_limitations.html)。 |
| 正常物理行为 | S3与部分S5/S6运行中存在恢复步、足部位置变化和较大瞬态身体位移，但末段稳定且脚接触未出现持续双脚离地。此类位移是运动成本，不自动判撤回失败；异常持续高速运动、振荡或姿态失稳仍单独判失败。 |

PATCH3原S7记录的启动峰值12.1677m/s及t=0.010s原值保留。此次无G1最小配对场景采用相同六条PVC代理条片的几何/材料参数、平移后的相同布局，只改变接触Offset：自动Offset变体的初始最大节点速度为8.542m/s（reset两个原生回调后，未附着row16/column6节点），显式Offset变体在初始化过程峰值为0.322m/s。它是复现同类reset异常的最小配对，不覆盖原S7的12.1677数值。自动Offset短程高速度超过1m/s约0.300s，动能代理峰值约5.881J；显式Offset变体无>1m/s样本，动能代理约0.020J。拟合support对照反而产生约27.8mm attachment漂移，故隔离。随后使用显式Offset的S7全身通过episode在初始化0.321m/s，正常 `normal_pass_advance` 阶段仍出现4.922m/s节点峰值；初始化尖峰改善不等于PVC代理动力学完全稳定，也不证明真实PVC材料定标。

## 网格和时间步敏感性

最小场景不含G1或policy；同一1kg刚体探头、同一尺寸/材质/初始条件，对比无墙和2cm墙，3秒物理时间。25×33与49×65网格、5ms和2.5ms时间步均维持了墙/无墙的任务相关探头速度差。

| 网格 / dt | 无墙末速 X (m/s) | 有墙末速 X (m/s) | 墙-无墙差值绝对值 | 方向节点最小gap (mm) | 最大邻边stretch | attachment漂移 (mm) |
|---|---:|---:|---:|---:|---:|---:|
| 25×33 / 5ms | −0.03742 | −0.08325 | 0.04583 | −1.424 | 1.00946 | 0.040 |
| 25×33 / 2.5ms | −0.04046 | −0.07766 | 0.03721 | −0.026 | 1.00850 | 0.013 |
| 49×65 / 5ms | −0.03779 | −0.08673 | 0.04894 | −1.477 | 1.01567 | 0.087 |
| 49×65 / 2.5ms | −0.03700 | −0.08344 | 0.04644 | −0.322 | 1.01245 | 0.029 |
| 49×65 / 5ms，PhysX API16 | −0.03779 | −0.08676 | 0.04897 | −1.477 | 1.01567 | 0.087 |

49×65下将dt从5ms改为2.5ms，刚体探头末速差约0.0033m/s（约4%）；墙约束信号保留。改变网格/时间步时控制器因素不在场，因此没有控制频率混杂。节点到墙的有向间隙不是连续三角面的穿透证明。PhysX API16最小实验与缺省求解器结果几乎相同，说明本组简单探头没有显示position iteration的明显敏感性；不能据此断言G1全系统数值收敛。G1的S6在49×65缺省配置和API16均达到约59mm手部深度并通过新恢复筛查；S4在精细网格失败，仍是限制核心结论的例外。此处是任务相关的有限敏感性检查，不是FEM收敛证明。

## 九类场景工程准备度

详表见 [SCENE_READINESS_MATRIX.csv](SCENE_READINESS_MATRIX.csv)。表中“ready”仅授权矩阵描述的有界A1工程验证，不代表正式数据资格、材料定标或统计结论。

| 场景 | 工程状态 | 实际证据与边界 |
|---|---|---|
| S1 普通自由帘 | `READY_FOR_BOUNDED_A1` | 兼容PATCH3 probe；新关闭回归有一次全身通过。仍是代理材料单次证据。 |
| S2 重帘代理 | `READY_FOR_BOUNDED_A1` | 一次全身通过烟雾运行；没有材料定标和重复统计。 |
| S3 裸墙 | `READY_FOR_BOUNDED_STOP_RETRACT` | 12秒静稳观察下停止、卸载、撤回通过；最大身体恢复路径约180mm。没有验证撤回后的继续行走。 |
| S4 帘后2cm墙 | `ISOLATE_FROM_COLLECTION` | 新静稳筛查结果随协议/网格不一致；精细网格失败。当前唯一正式收集阻塞。 |
| S5 帘后4cm墙 | `READY_FOR_BOUNDED_A1` | 约40/39mm峰值深度，新恢复筛查与离线分离通过；不宣称获得正式标签。 |
| S6 帘后6cm墙 | `READY_FOR_BOUNDED_A1_WITH_FIXED_NUMERICS` | 25×33与49×65手部深度约59mm，API16运行稳定；后续研究须固定网格、Offset、API参数和撤回协议。 |
| S7 PVC条片代理 | `READY_FOR_BOUNDED_PASSAGE_SMOKE` | 一次全身通过episode；三条crossing record属于同一episode。PVC节点后续峰值4.922m/s，尚非真实PVC定标。 |
| S8 网状帘代理 | `READY_FOR_BOUNDED_PASSAGE_SMOKE` | 一次全身通过episode；代理峰值5.647m/s，保留为烟雾验证。 |
| S9 滑轨帘代理 | `READY_FOR_BOUNDED_PASSAGE_SMOKE` | 一次全身通过episode；代理峰值6.510m/s，不证明真实滑轨材料/机构定标。 |

S1、S2、S7、S8、S9的全身通过都只是单次工程样例，没有转成监督标签或通过率。S7的3条记录不是3次独立试验。正式A1采集、模型训练和统计确认仍暂停；A2视觉定位与Experiment B绕行也未在本轮评价。

## 视频和数据位置

[视频索引](VIDEO_INDEX.md)含完整MP4哈希、片长、QA状态和分段对应的Native episode。合集不是一个episode，不包含R2-M预测，不代表端到端导航。视频以独立侧面、斜前方和手部视图展示探测/恢复或全身穿越。

派生工程表：`ENGINEERING_RUN_ACCOUNTING.csv`、`RECOVERY_METRICS.json`、`OLD_VS_NEW_RECOVERY.csv`、`NUMERICAL_SENSITIVITY.csv`、`SCENE_READINESS_MATRIX.csv`、`PRE_NATIVE_FAILURES.csv`。`RETRACT_TIMELINE.csv`保留完整派生时间轴；原始200Hz分块telemetry、USD、scene config、任务注册和Native日志在 `outputs/.../INFRASTRUCTURE_CLOSURE_20261211/` 与各运行目录，哈希列于索引/账本。

## 最终工程判定

- 已关闭：PATCH3数据接口继承、S4方向净距诊断修正、显式Offset/API读回、初始化SDK调用错误、task runner源哈希注册遗漏、停止—立即卸载—连续受限撤回实现、裸墙12秒稳定观察流程、PVC reset初始尖峰的有效参数候选，以及九类场景的有界工程readiness分类。
- 尚未关闭：S4 2cm隐藏墙在固定精细数值协议下的稳定恢复；PVC代理整个通过过程中的后续高速度响应；通过后的继续行走/导航能力；各代理材料真实材料参数和多配置统计。
- 不应再作为失败的单独理由：身体最大平移距离或世界系手端回位误差；旧S5运动质量80mm条件。旧字段保留，新的工程指标单列。
- 物理平台边界：当前surface-deformable beta没有精确接触冲量与完整接触历史；几何分离仅作为事后证据。

**本轮不批准进入正式规模化采集。** 下一项只做固定精细协议下的S4定向复验/根因分离；先用已有遥测定义空场、裸墙、S4的匹配终态观测点，固定评价条件与网格/Offset/API，再运行最少能区分柔性约束与G1恢复步的对照。如果仍无法形成可重复稳定结果，S4继续隔离，其它已列为 `READY_FOR_BOUNDED_*` 的场景可在独立有界工程队列中推进。不要因S4而把九类全部判失败，也不要把其它场景单次通过外推为S4或正式采集已就绪。
