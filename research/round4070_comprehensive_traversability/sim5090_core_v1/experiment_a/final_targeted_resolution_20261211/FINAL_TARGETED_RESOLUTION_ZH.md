# Experiment A：Final Targeted Resolution

日期：2026-12-11。基线 scoped commit：`ab37670`。本轮只做基础平台的定向工程验证，未启动正式规模化采集、R2-M 训练、Calibration、Test、Confirmation 或泛化研究。历史数据、冻结 FALCON、R2-M、旧协议和失败记录均保留。

## 结论

S4 的唯一必要结论已经从“初始化穿透或撤回接口错误”收敛为：**真实刚性阻挡后的负载相关全身恢复响应仍不稳定，S4 的柔性帘幕窄间隙贡献尚未能与机器人受阻恢复机制唯一分离。** 因此 S4 继续隔离。

这不是全平台不可用的结论。无墙、S6 以及已有证据支持的多个代理场景可以分别进行有界工程验证；S3 裸墙本轮的 3 次匹配中只有 1 次满足最终静稳条件，故降为条件性可用。没有足够证据支持对所有场景给出一个全局 `NOT_READY`。

## 实际执行

本轮完成了 10 次新的 Native 物理运行：

- A/B/C 匹配对照各 3 次，共 9 次：A 为 S4 帘幕加 2 cm 墙，B 为同墙前表面的裸墙，C 为同外层帘幕无墙。
- S6 稳定阻挡条件下 1 次撤回后恢复行走诊断。
- 新增运行共推进 45,752 个显式物理步；匹配对照 41,240 步，恢复行走 4,512 步。
- 匹配队列 9/9 完成；恢复行走 1/1 完成。没有零步 Native 失败，没有 `physical_error`；B 条件有 2 次 `LEGAL_PROPRIO_POST_RETRACT_STABILITY_TIMEOUT`。
- 全部使用 49×65、PhysX API16、当前显式 Offset、原始 FALCON、相同初始化和立即释放协议；没有修改 R2-M、FALCON、碰撞保护或历史物理参数。

运行期峰值约为 GPU 12,438 MiB、RSS 约 8.0 GiB；没有触发全局资源停止。原始结果见 [S4_MATCHED_ABC_RESULTS.csv](S4_MATCHED_ABC_RESULTS.csv) 和 [ACTUAL_RESULT_SNAPSHOT.json](ACTUAL_RESULT_SNAPSHOT.json)。

## A/B/C 匹配结果

指标中的“撤回根位移”是从 `retract` 首样本到 `final_settle` 末样本的根节点 X 方向变化；它不等同于后跳。末段速度为 `final_settle` 最后约 1 s 的 p95。

| 条件 | 结果 | 撤回根 X 变化 | 根 X 峰峰值 | 末段 XY 跨度 | 手 link 速度 p95 | 备注 |
|---|---|---:|---:|---:|---:|---|
| A_S4 帘幕+2 cm 墙 | 0/3 full_return，0/3 motion_quality | −199.3 至 −232.7 mm | 241.0–271.7 mm | 8.3–22.1 mm | 0.085–0.113 m/s | 无物理错误；三次均出现大幅受阻恢复位移 |
| B_BARE_WALL 同前表面裸墙 | 0/3；2/3 稳定超时 | −36.8 至 +118.6 mm | 131.5–174.2 mm | 11.0–76.3 mm | 0.051–0.557 m/s | 两次出现持续振荡或高末段速度 |
| C_NO_WALL 同帘幕无墙 | 3/3 full_return，3/3 motion_quality | +4.2 至 +5.0 mm | 4.8–5.2 mm | 1.09–1.13 mm | 0.0258–0.0263 m/s | 三次稳定完成 |

C 条件稳定而 A、B 条件均出现受阻后恢复问题，说明主要差异由刚性阻挡触发的全身负载/平衡恢复机制产生。B 的两次超时说明裸墙本身也不能作为已关闭的稳定恢复基线。A 比 B 更一致且位移更大，提示帘幕与窄间隙可能增加响应，但本轮没有足够证据把它唯一归因于柔性体接触或某一个求解器参数。

运行过程中没有发现 root state 写入；probe/retract 的 base command 为零。effort 只是执行器负载代理，不能解释为真实外部接触力。PhysX 5.1/107.3 surface-deformable 后端没有可用的完整 deformable contact report、精确冲量和内部接触历史，因此本报告不伪造这些量。

## 受阻前后统一时间轴

`[S4_MATCHED_ABC_RECOVERY.png](FIGURES/S4_MATCHED_ABC_RECOVERY.png)` 同时显示 settle、extend、retract、final_settle 期间的根 X 变化、双手 link 速度和足部速度；[S4_MATCHED_ABC_TIMELINE.csv](S4_MATCHED_ABC_TIMELINE.csv) 是从原始 200 Hz 轨迹按 50 Hz 导出的可复核时间轴。

现有证据支持以下解释：

1. S4 和裸墙的身体位移主要发生在受阻后的恢复阶段，伴随足部运动和较短离地时间；不能仅凭根位移称为弹射或后跳。
2. C 无墙条件的根位移、手部速度和足部速度均显著更小，说明仅有撤回参考本身不足以产生 A/B 的响应。
3. A 的三次运行没有 Native guard 或 `physical_error`，但不满足冻结的末段运动质量条件；这是真实运动质量失败，不是保护器误杀。
4. B 的两次稳定超时使“裸墙正常、只有布料异常”的假设不成立；需要保留“刚性受阻构型与全身恢复耦合”的解释。

本轮没有实施未经唯一根因支持的 FALCON 或物理参数修复。新增代码只包含匹配任务注册、恢复行走诊断和离线时间轴分析。

## 撤回后恢复行走

在此前已稳定的 S6、49×65/API16、显式 Offset 条件上，执行了不使用地图、障碍真值或模型输出的恢复诊断：撤回完成后以 −0.25 m/s 后向命令行走 0.8 s，再以本体速度和角速度条件确认静止 1.0 s。

实际结果：`completed=true`、`proprioceptive_stop=true`、`geometry_not_used=true`；Native 4,512 步，无物理或技术错误，`full_return=true`、`motion_quality=true`。这证明 S6 的当前恢复协议可以继续执行短距离运动任务，但不证明完整导航或通行成功。原始结果在 `outputs/.../expa_infrastructure_closure_v1_s6_recovery_walk_f64d7ec5dcf9d2e5/`。

## 旧验收与工程判断

旧 `full_return`、`motion_quality` 和所有历史失败原值不改写。身体整体平移单独记录为恢复代价，不能直接等同于撤回失败；但本轮 A/B 中的持续高速度、振荡和稳定超时仍然是真实的工程失败。

本轮采用的判断是：

- **稳定通过**：相对躯干手姿恢复、接触解除、末段速度和姿态处于冻结筛查范围、没有 Native 错误，并能在本体反馈下稳定停住。
- **条件性可用**：可以完成有界动作，但重复性或恢复代价仍需要限制；不能直接进入正式统计采集。
- **隔离**：同一固定数值协议下仍有可重复的运动质量或稳定性问题，不能用一次浅探测成功覆盖。

## 分场景工程准备度

| 场景 | 本轮独立结论 | 证据边界 |
|---|---|---|
| S1 普通自由帘 | `READY_FOR_BOUNDED_A1` | 兼容的 PATCH3 和关闭回归证据；代理材料，未做正式统计 |
| S2 重帘代理 | `READY_FOR_BOUNDED_A1` | 兼容的工程成功证据；未做材料定标和重复统计 |
| S3 裸墙 | `CONDITIONALLY_READY_FOR_BOUNDED_STOP_RETRACT` | 本轮同前表面匹配为 1/3 稳定，2/3 稳定超时；不得按完全就绪处理 |
| S4 2 cm 隐藏墙 | `ISOLATE_FROM_COLLECTION_PENDING_RECOVERY_RESOLUTION` | A 0/3 通过旧静稳条件；仍是最小主要阻塞 |
| S5 4 cm 隐藏墙 | `READY_FOR_BOUNDED_A1` | 既有匹配证据满足有限工程筛查；未完成正式统计 |
| S6 6 cm 隐藏墙 | `READY_FOR_BOUNDED_A1_WITH_FIXED_NUMERICS` | 49×65/API16 稳定证据和恢复行走 smoke 验证；仍不代表标签有效性 |
| S7 PVC 条片代理 | `READY_FOR_BOUNDED_PASSAGE_SMOKE` | 显式 Offset 改善初始化；通过记录仍为代理材料单次样例 |
| S8 网状帘代理 | `READY_FOR_BOUNDED_PASSAGE_SMOKE` | 既有全身通过 smoke evidence；不是真实材料认证 |
| S9 滑轨帘代理 | `READY_FOR_BOUNDED_PASSAGE_SMOKE` | 既有全身通过 smoke evidence；不是真实滑轨机构认证 |

以上状态只表示各自限定范围的工程可用性，不表示正式数据采集、监督标签、材料定标或统计充分性已经完成。A2、Experiment B、R2-M 正式训练和 Calibration/Test/Confirmation 本轮均未启动。

## 账本、worker 与资源

中央账本没有重置。此次运行前为 `1536/1537`，匹配 9 次后为 `1545/1546`，恢复行走后为：

- `native_invocations_used=1546`
- `native_allocation=1547`
- `status=FINITE_QUEUE_ENDED`
- `worker_pid=null`、`current_job=null`、`remaining_jobs=[]`

滚动注册把本轮明确注册的任务加入分配额度，因此旧的累计值没有阻止合法任务启动，也没有通过重置掩盖实际使用量。预算账本最后一条记录仍保留 `pending_physics=1`、`reserved_renderer=1` 和 `projected_native_calls=1547` 的历史预留；这不是当前运行 worker，也没有阻止本轮任务。当前 Experiment A runner/Kit worker 已退出；`nvidia-smi` 显示 RTX 5090 32,607 MiB 总显存、约 540 MiB 已用、0% 利用率。运行期峰值约 12.4 GiB GPU、8.0 GiB RSS。原始 checkpoint 和运行日志保留在 sim5090_skills_v1 输出目录。

## 最终工程判定

本轮已关闭：

- 1536/1537 不是不可突破的永久 Native 启动门禁；滚动注册可以在保留累计账本的前提下增加明确任务。
- A/B/C 最小匹配对照已实际完成，且无墙控制明确通过。
- 已稳定的 S6 撤回后短距离行走和本体停稳已实际验证。
- 没有发现新的 root 写入、特权几何控制或物理错误；本轮也没有引入这些机制。

仍未关闭：

- S4 2 cm 墙在固定 49×65/API16 协议下的受阻恢复稳定性。
- 裸墙恢复的重复性限制，尤其是两次本体稳定超时。
- PVC、网状和滑轨代理的材料真实性、重复统计和后续导航能力。

因此本轮结论是：**平台已具备分场景、有界工程验证条件，但尚未达到全场景正式规模化采集条件。** S4 不应继续用新的重复采集掩盖问题；若继续关闭工程问题，唯一必要动作是围绕 A/B 的加载构型和恢复阶段做一次更窄的机制隔离。若该隔离仍无法证明稳定恢复，则保持 S4 隔离，并使用各自状态允许的其他场景开展独立工程工作。没有启动正式训练或正式数据收集。
