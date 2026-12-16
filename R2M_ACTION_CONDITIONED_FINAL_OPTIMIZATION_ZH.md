# R2-M 动作条件化早停研究与 Linux 交接

**唯一建议送往 5090 的模型是 D1，限旁路复核。当前保留 G 实控。** 现有证据支持改进决策规则，尚不能证明 R2-M 比 H 或 G 更可靠。Windows 本轮没有运行 Native，没有修改 FALCON、COUPLED_V3、视觉、停靠、导航、保护、网络结构或 20 Hz 频率。

## 主要结果

以完整 G 轨迹作同输入配对，62 个物理配置、10 个开发家族，18 P 和 44 B。含用于开发的配置，以下都属于开发诊断。分类按首次预计实际写入或有效终止锁定，错误首请求另计。每条轨迹只计一次。

|方法|正确|Accuracy|BA|P 召回|B 召回|误放|误拒|减速同拍误拒请求 / 18 P|证据后可调度 B / 44|证据前 B 写入|全 B 平均余量 ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|G|61|98.39%|97.22%|17/18|44/44|0|1|0|0|0|0|
|H|57|91.94%|86.11%|13/18|44/44|0|5|1|13|7|14.09|
|C|48|77.42%|61.11%|4/18|44/44|0|14|10|13|9|13.18|
|D1|57|91.94%|86.11%|13/18|44/44|0|5|4|14|8|14.55|
|D2|55|88.71%|80.56%|11/18|44/44|0|7|5|13|9|15.00|

1. **正常减速误拒部分缓解。** 统计标记为 P 上任一手相邻参考速度下降至少 10 mm/s 且此前至少 20，或已到 85 mm 且参考速度低于 20，同时首请求误判 B。18 条 P 均有这种时刻。同拍相关不等于因果。C 的 10/18 降至 D1 的 4/18，H 为 1/18。重帘正确放行 C、D1、D2、H、G 分别为 1、7、5、6、9 条，分母 9。
2. **改善主要来自规则。** D1 和 C 用同一份权重。D2 一次微调后额外损失 2 条 P，及时 B 减少 1 条。保留负结果，不继续试参。
3. **没有稳定超过 H。** D1 和 H 正确率相同，及时 B 只多一条，按家族比较为 3 胜、2 负、5 平。D1 证据前误触发还多一条。提前余量的条件中位数 D1 为 30 ms，H 为 40 ms。只有十个家族，不能推断可靠优势。G 的 B 全靠终止判据，所有方法的零误放都受 85 mm 资格和保护影响。
4. **选择 D1 做影子验证。** 依据是同一网络下较少的误拒和较多的有效早停。D1 仍有 4 个错误主动 B，发生在家族 05、06、07，较浅手估计深度分别约 30、15、12、69 mm。另一例 b_cd08_02_ordinary_0 估计与实际双手共同峰值只有 67.59 和 68.63 mm，G 和 D1 都保守拒绝。保持原预算。
5. **实际有效性待验证。** 用未参与开发的新家族重复重帘、单手先到、低噪声和组合扰动、不同采样相位及连续间隙。保留同外层无墙和有墙、独立通行参考。用完全相同的 20 Hz 时钟和 G 轨迹先并排记录 H、D1，再由 Linux 独立审查是否授予撤回权限。需直接测量请求到达、写入、首个受影响物理步、停止前进及撤回。特别复核 05–07 中的接触前请求、位姿误差和传感器相位。不能从既有混合扰动中分离每个因素的因果影响。

![开发回放的正确率、判断时间、探索深度及余量](action/tradeoff.png)

左图按锁定时间累计正确数，中图按决定时较深手的深度累计正确数，分母均含错例和回退。右图按要求的最小余量统计有效主动 B，占全部 B。曲线无延长历史或新阈值试验。浅处的正确 B 可能先于证据，不能读成早停收益。

## 输入、标签与数据隔离

- 冻结算法父提交 [73c24c4](https://github.com/ivywangming-gif/Lift-the-curtain/tree/73c24c4661569d7713fdcc429ac9a1b490dea25f)。[04/05 数据](https://github.com/ivywangming-gif/Lift-the-curtain/tree/de5b3492c45f6653df0383a42d49e1e8c16a7bca) 的 48 条只覆盖 k、m 两家族的 16 个配置，含 G、C、V2 各 16 次不同停靠。20,228 个前伸步，2,046 个模型时刻。C、V2 的历史只回放到实际截止，D1 反事实有 7 和 16 条截尾，CENSORED 表示未知后续，不是第三类输出。
- [连续开发 08](https://github.com/ivywangming-gif/Lift-the-curtain/tree/89c709abed07d45fc29d4600e741f55b5467b9dc) 已完成 64 项登记，16 项独立参考，48 项探测。03 重帘无墙未完整运行，06 普通帘参考超出行走时间预算，对应探测缺少独立标签。保留在 [attempts](action/attempts.csv)。纳入 46 条 G，14 P、32 B，27,112 个前伸步、2,719 个模型时刻。P 由相同物理条件的直接全身通行和停稳证实，B 由固定碰撞封闭及间隙检查证实。保护和模型后验均不生成标签。
- 两包逐文件校验，200 Hz 物理原始流共 627,872 步，含非探索阶段。只读 ADVANCE，按步号替换 observed 分支一次，保留 0/1/4/7/9 采样相位。全部 4,765 帧重建 241 维最大绝对差 0，C 分数最大绝对差 2.99e-7 以内，深度与生产记录对齐。65 条主动首请求时刻与生产记录一致，其余 29 条为截止终止，无主动请求。[旧审计](action/initial/audit.csv) 和 [新审计](action/cd08/audit.csv) 区分 first_C 含终止和 replayed_C 仅主动。
- 训练和 H 开发用 k、m、01–04 共 39 条完整 G。05–08 共 23 条初次留出，7 P、16 B。[首次留出记录](action/first_pass/summary.csv) 中 G、H、C、D1、D2 分别对 23、17、17、18、16 条。D1 在证据前判 B 13 次，曾在双手远未到帘面时触发。低绝对分数和单窗口残差可在自由运动中共现。仅增加一次同手 50 ms 确认、可接近帘面约束并移除绝对低分捷径。重新核查后依次对 23、19、17、19、18 条，及时 B 为 0、2、2、3、2。**最终表中 held 指复查组，已不具独立性。** 未读取 DR64 逐样本、正式 Calibration、Test 或 Confirmation，未混入旧 145 条。
- 04/05 实控和反事实分开看。[原生记录](action/native.csv) 中 C 发出 10 次请求、9 次标签正确，8 次写入、7 次正确，保护抢占 2 次，含回退最终 15/16，主动 B 4/12。V2 请求与写入均 12/16 正确，主动 B 0/12。G 04 为 16/16，08 为 45/46。C 的实际误拒发生在 b_p05_C_k_ordinary_0，分数 0.832739，D1 在已知前缀没有发出错误请求，后续无法判定。没有找到题述 0.924 同一首判，测试仅合成复现相应边界。

## 机制、训练与计时

[原始流重建](ac_data.py) 和 [在线旁路](ac_native.py) 使用已有 241 维编码器，按旧合同顺序与 checkpoint 反射、均值、标准差和截断处理。仅读入当前及更早记录。q_cmd 是施加目标，upper_ref 是已执行上身参考。sim5090_core_probe.py 的 planned_upper 由当拍进度、冻结位和已知路径推算，保留为已知计划通道，不代替已执行指令。记录命令 FK、参考进度差、跟踪、双手不对称、负载变化和速度见 [prefix](action/prefix.csv)，后续影子诊断不改变首判。

[策略](ac_policy.py) 对每只手用当前姿态和关节状态替换当前与前一模型时刻的上肢参考，取两次 FK 在冻结法向的位移除以 50 ms 得 u。记相邻 u 均值为 a，里程计 FK 的 20 ms、50 ms 后向差分为 v、w，残差 r=a−v，单位 mm/s。首拍无差分证据。驱动要求当前与上次 u 均至少 20，a 至少 30，u−v 和 a−w 均至少 10，且该手深度至少 −15 mm。最后一项来自既有估计误差预算，排除离帘过远的误触发，不用真实墙距。冲击指同手最大关节速度变化 ≥0.08 rad/s、最大 effort 变化 ≥0.20 Nm 或跟踪误差范数上升 ≥0.002 rad 中任一项。

H 强证据要求驱动且 r≥k，并有冲击、此前 r≥10 或当前 r≥25。只在开发家族比较 k 为 16、20、25、30，先最少误放和误拒，再最少证据前触发，最后最多有效早停及余量，选 25。[校准表](action/H_calibration.csv)。D1/D2 需要强证据，或驱动且 r≥k/2、v 下降至少 6 并有冲击，同时两种情况均要求过去至多 150 ms 的最高 logit 比当前高至少 2。单手停住、分数下降或负载升高都不能单独触发。没有强制等待帧数。

[微调](ac_study.py) 保留动作条件化双手 GRU 和选择性记忆、归一化、20 ms 差分。令 z 为通过截断分数反算的 logit，y 为 P 的 +1 或 B 的 −1。每条历史在有资格帧上取加权平均 softplus(1−yz)，另加 0.15 倍全部合法前缀 z 与原 C 的平均 SmoothL1。P 从估计双手均进入帘面后监督，跟踪不足、主动降速或手已到位加倍。B 只在独立物理证据出现后至截止前监督，最先两拍加倍。每家族每类同权，类内按历史平均。长度仅屏蔽 padding，未来证据不用作模型输入。一次 AdamW 全批 10 步，种子 216，学习率 0.000025。[训练记录](action/train.csv) 中目标从 1.749 降至 1.483，P 项从 0.075 升至 0.195。D2 权重仅作为负结果保存。

空间资格用冻结可见平面、里程计姿态与重力倾角补偿 FK，双手当拍均 ≥85 mm。90 mm 名义、5 mm 单侧容差沿用旧合同的 3.99 mm 峰值残差 P95 与 1 mm 配置噪声。15 mm 总误差上限仍需独立标定。直接用旧无倾角投影与当前深度差最大 10.98 mm。G 全程共同峰值估计和真实各有 17 条过 85，08 的首次估计资格中有 4 条当时真实较浅手不足 85，最低 83.60 mm。空间资格只支持当前探测，不能证明任意环境全身通行。

独立保护优先，写入前可抢占。D/H 有可信证据先请求 B，其他情况合格则请求 P，否则内部继续。G 对照无主动 B，统一用 20 Hz 资格请求 P，实际 G 控制仍按原 90 mm 目标。有效终止时保护或未合格回退 B，已合格无保护回退 P。C 保留冻结首判及保守终止。预算不超过起始后 1100 步或原控制终点。技术无效独立退出。

[事件日志](action/events.json) 区分请求、接受和写入。按 native_source.zip 的 v3_plane_stop.py，唯一可接受边界为 4×(floor(t/4)+1)，同拍不能接受，禁止补发。写入必须和接受同拍，dispatch、target_set、write 顺序及令牌一致才锁定。失效保留原请求，D/H 可在新观测重新判断。主表假设计算 5 ms，无额外执行滞后。D1 首请求正确 51/55，预计写入正确 35/39，16 次保护抢占、0 次过期，23 次回退含 22 次保护。44 条 B 的证据后保护前有 5 条仅一帧、28 条两帧。有效 B 要求证据不晚于请求且写入加执行滞后严格早于保护。D1 成功子集证据到请求中位 65 ms，未成功的提前量计零。额外执行滞后 20 ms 后仅剩 7/44。计算改为 10 ms 时有 19 次过期，另加 20 ms 滞后时有效 4/44。[延迟敏感性](action/delay.csv)。全部时间为回放估计。

## 5090 复核入口

先核验 [合同](R2M_ACTION_CONDITIONED_DECISION_CONTRACT_V2.json) 和 [校验清单](action/SHA256SUMS)。原 C / D1 用 [mm90/tuned.pt](mm90/tuned.pt)，D2 用 [action/D2.pt](action/D2.pt)。合同的 sha256 是移除自身该字段后按键排序、紧凑 JSON 的摘要。旧 V2 权重及规则沿用原目录。复现用 Python 3.11、NumPy 1.26、PyTorch 2.7、SciPy 1.15 和 Matplotlib。在独立克隆的仓库根目录执行以下命令。

```bash
python ac_check.py
git fetch --no-tags origin refs/heads/codex/r2m-plane90-failures-20261216
git fetch --no-tags origin refs/heads/codex/linux-r2m-continuous-dr-dev
mkdir -p data/plane90 data/cd08
git archive de5b3492c45f6653df0383a42d49e1e8c16a7bca | tar -xf - -C data/plane90
git archive 89c709abed07d45fc29d4600e741f55b5467b9dc | tar -xf - -C data/cd08
python -I data/plane90/verify.py
python -I data/cd08/verify.py
python ac_data.py data/plane90 action/initial
python ac_data.py data/cd08 action/cd08
python ac_study.py
python ac_report.py
python test_ac.py
```

重训只在另一个副本中运行 python ac_study.py --fit，会重新生成开发权重和结果。最终以 action 根目录的 [逐条评估](action/episodes.csv)、[分组汇总](action/summary.csv)、[配对汇总](action/pooled.csv)、[家族](action/families.csv)、[材料](action/materials.csv)、[间隙](action/gaps.csv) 和 [划分](action/split.csv) 为准。pilot、preliminary、initial 下早期对照、cd08/dev、first_pass 均为保留的中间记录。SHA 清单覆盖新增文件和关键运行依赖，输入包另按合同所列提交和索引内 SHA256 复核。

每次 ADVANCE 新建 Observer，输入冻结的估计平面、经确认的误差预算和预先确定的相位。只接入合法观测分支一次。H、G 不加载神经网络。Linux 交接源码只登记 C/V2，尚未新增 D1 白名单。以下为旁路调用，不授予通行或执行权限。

```python
from ac_native import Observer
observer = Observer(point, normal, error_bound_mm, phase=phase, method="D1")
# 200 Hz, current legal sample before any selection
tick = observer.observe(row, protected=guard, terminal=end)
if step % 4 == 0 and not observer.life.final:
    cause = observer.life.consume(step, protected=guard, terminal=end,
                                  delay_steps=available_delay_steps)
    # Log only. In a separately authorized integration, retain pending["id"]
    # and call life.acknowledge(actual_event, token, guard) after the real write.
```

旁路时禁止伪造写入回执。记录 observer.life.events 和独立保护、实际执行、机械停止、撤回时间。未确认写入不得锁定模型决定，过期后复核新观测。Linux 先用与上游相同的实际控制边界、平面估计、传感测量和独立保护验证适配器，禁止覆盖原模型及冻结 V2。
