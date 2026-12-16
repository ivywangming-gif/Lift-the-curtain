# R2-M 独立研究收尾与 Linux 系统交接

**唯一执行方案为 G 固定空间探索，D1 只做旁路观测。** 模型没有停止、撤回、通行或导航权限。使用 [系统合同](R2M_FINAL_SYSTEM_CONTRACT.json) 和 [system_probe.Probe](system_probe.py)，不要把旧版 Observer 的 request 直接接入控制器。

父提交 [4675ac1ba6ba6de07ad1f73122d7dc6edb6f86aa](https://github.com/ivywangming-gif/Lift-the-curtain/tree/4675ac1ba6ba6de07ad1f73122d7dc6edb6f86aa)。D1 继续使用 [mm90/tuned.pt](mm90/tuned.pt)，SHA256 为 `d169c297ee2d257c6f5da201af6cd68f81883601cc4c329927e724e907258524`。保持 195457 参数的动作条件化双手 GRU、选择性记忆、原有 241 维特征与预处理。保留 [上轮报告](R2M_ACTION_CONDITIONED_FINAL_OPTIMIZATION_ZH.md) 和所有负结果。本轮没有训练、改动控制或导航、启动 Native 或运行绕路对比。

## 1. 冻结依据

一次有界对照，使用相同 G 轨迹，固定一种联合判据和三个时延假设。接口加固后按同一条件复核。全部属于既有开发数据，10 个物理家族，62 个配置，18 P 和 44 B。没有独立测试、确认或新环境结论。P 由独立全身穿越和停稳证明，B 由固定几何封闭独立证明，保护事件没有提供监督标签。

|方案|正确|平衡准确率|P 召回|B 召回|误拒|误放|证据后且保护前的 B|
|---|---:|---:|---:|---:|---:|---:|---:|
|实际 G，冻结执行|61/62，98.39%|97.22%|17/18|44/44|1/18|0/44|模型实际 0/44|
|假设模型可写入，计算 5 ms|59/62，95.16%|91.67%|15/18|44/44|3/18|0/44|预计 5/44|
|计算 5 ms，执行另需 20 ms|59/62|91.67%|15/18|44/44|3/18|0/44|预计 3/44|
|计算 10 ms，执行另需 20 ms|59/62|91.67%|15/18|44/44|3/18|0/44|预计 2/44|

- 实际 G 的 16 条目标结束全部放行，2 条预算结束分别放行和拒绝。唯一误拒为 b_cd08_02_ordinary_0，估计双手共同峰值 67.59 mm。44 条 B 全部来自保护接管。模型从未写入动作。按原生记录，分派到写入的主机时钟中位数 3.93 ms，截止到机械停推和开始撤回的物理时钟中位数分别为 35 和 50 ms。两种时钟不能直接相加。
- 假设组合只允许早判 B。D1 必须先产生 B，且同一手满足冻结 strong 判据、法向 20 ms 速度 ≤12 mm/s，并伴最大关节 effort 变化 ≥0.20 Nm 或跟踪误差范数增量 ≥0.002 rad。速度阈值沿用旧 stall，其他量沿用动作残差规则。无跨手拼接。D1 放行建议不提前结束 G。
- 19 条轨迹出现组合请求，其中 17 条真实 B、2 条真实 P。44 条 B 中证据前首请求为 0。按 5 ms 计算假设，12 条在控制边界被终止或保护抢占，7 条预计可写入，含 2 条错误重帘请求 b_cd08_05_heavy_0 和 b_cd08_06_heavy_0。较浅手当时分别约 71.04 和 57.12 mm。两者后来均由真实 G 放行。法向异常减速与重帘阻力仍会混淆，单靠更严格的共现判据无法保证无损早停。
- 调度只考虑下一 50 Hz 边界 w=4×(floor(t/4)+1)，同拍不执行。过期不能补发。只在更新后的合法观测上重新判断。10 ms 情况共 5 次过期。物理证据时刻只参与离线评价。要求请求不早于证据，写入加额外执行时延严格早于保护。5 ms 情况的五个正余量分别为 160、80、20、180、20 ms，成功子集中位 80 ms，按全部 44 B 且其余记零，平均 10.45 ms。额外扣除 20 ms 后平均 8.18 ms。没有由这些估计推断实际停手、节时、受力或通行收益。
- 组合方案的可通行误拒更多，收益仅覆盖少量 B，故不授予模型执行权限。此前原始 D1 的 14/44 是另一种早停规则的反事实结果。本轮没有优化阈值或据此再开训练。

[真实终止和动作时刻](closure/native.csv) · [全部截止前旁路时刻](closure/shadow.csv) · [逐条反事实与请求日志](closure/paired.csv) · [分家族和时延统计](closure/summary.csv) · [原始运行及技术无效记录](action/attempts.csv)

## 2. 系统调用约定

G 继续由 Linux 的 recovery_governor.reference 和 v3_mm90 负责。方向为前伸方向的估计帘面单位法向。名义目标每手 90 mm，容差下界 85 mm，已有 94 mm 单手深度上限及原独立保护不变。两手可先后达到 90 mm，目标成立时仍须同时满足 85 mm。G 允许保护或预算在目标前结束。只在真实 G 终止时分类，独立保护优先锁定 BLOCKED。目标、路径预算或深度上限结束时，末个合法当拍双手均达 85 mm 才输出 PASSABLE，否则保守 BLOCKED。空间资格不证明全身一定通过。

在单独环境或旁路进程导入本交付，避免旧模块搜索路径与 Native 同名依赖冲突。先核验合同及摘要并预热，实时循环不要加载权重。采集端保留现有 G 控制与保护，不等待推理。按序镜像已同步数据到模块，控制回执与状态更新由单个调用者串行传入。以下变量由 Linux 状态机提供。

```python
from system_probe import Probe
probe = Probe()
probe.reset(episode_id, point=p0, normal=n, error_bound_mm=declared_bound,
            exposure_step=exposure_step, exposure_ns=exposure_ns, phase=phase,
            max_age_ns=max_age_ns, recovery_timeout_ns=recovery_timeout_ns)

# Each ADVANCE step. For a normal frame g_end is None.
result = probe.observe(row, sample_ns=sample_ns, now_ns=received_ns,
                       protected=unload, terminal=g_end)
# Use only the actual G event. The advisory is telemetry.
if result["state"] == "RECOVERING":
    result = probe.record_write(g_event)
# Call separately when the corresponding physical event is actually observed.
result = probe.motion(event_name, event_step, event_ns)
```

1. 每次新探索用 reset 重建编码器、GRU、记忆、参考缓冲及日志，先归档前次 log。起始帘面由当拍 RGB-D 可见平面与曝光里程计冻结，曝光在首个 ADVANCE 前一物理步且为 50 Hz 边界。使用同一局部里程计坐标系，+X 朝前。若导航使用全局地图，接入前以固定刚体变换同时转换平面、机器人位姿和速度，禁止逐帧重置。沿用声明总误差上限 15 mm，未标定不能宣称满足。历史 5 mm 容差来自 3.99 mm 峰值残差 P95 和 1 mm 配置噪声，不是硬件保证。
2. 200 Hz 同步包仅含 system_probe.FIELDS，step 严格加一，首步为 exposure_step+1。仅接收 ADVANCE、valid 真且 candidate=0。phase 为预先固定的 0–9 采样相位。sample_ns、received_ns、控制和动作事件 ns 使用同一单调时钟。begin_ns、done_ns 记录本进程实际推理调用窗口。不要把物理步模拟时间当成主机计时。max_age_ns 和 recovery_timeout_ns 使用 Linux 现有超时配置，测试常数不构成硬件设定。宿主还需在无包期间调用 watchdog(now_ns)。
3. terminal 仅由 G 本拍事件产生，取 MM90_TARGET、ADVANCE_BUDGET、DEPTH_LIMIT 或 BIMANUAL_UNLOAD。宿主先处理保护。独立卸载可以调用 guard(step,ns)，同一事件只传一次。传感器丢失、时钟损坏、硬件异常或执行错误直接 abort(reason)，不能作为正常阻挡。未知事件、漏帧、坏值、无效姿态、未按预算结束、回执不一致或超时均进入 FAULT。技术故障时 decision 为空，已发生的事件留在日志中。保护由宿主独立执行，始终不得依赖本模块成功返回。
4. 返回 decision 在运行中为空，合法结束仅有 PASSABLE、BLOCKED，source 为 G_TERMINAL 或 PROTECTION。shadow.d1 和 shadow.advisory 分别保留原判断及附加确认，expires_step 只用于分析。stop_request 恒为空，model_authority 和 passage_authority 恒为假，没有接受模型请求的入口。不得调用旧 life.consume 或按影子输出直接控制机器人。
5. 收到真实写入后一次性传入 g_event，包括 cause、dispatch_step、target_set_step、write_step 及对应的三个 ns，必须同一物理步且时戳有序。motion 逐项记录 STOP_ADVANCE、RETRACT_STARTED、RETRACTED、STABLE，前两项按实际发生顺序传入。未停稳、未确认写入或存在异常时不得按通行成功处理。只有 COMPLETE 且无故障才可供上层消费，后续通行和导航仍由原系统授权。历史只证明已记录的停推和撤回起点，完整回执链通过接口测试，尚未在新 Linux 闭环运行。

## 3. 真实机器人输入审计

[241 维逐列来源、单位与归一化](closure/inputs_241.csv) 按零起始索引输出。[冻结特征合同](R2M_90MM_DECISION_CONTRACT_V1.json) 规定关节顺序、手端偏移和统计量。Linux 生产源码位于 [08 交接包](https://github.com/ivywangming-gif/Lift-the-curtain/blob/89c709abed07d45fc29d4600e741f55b5467b9dc/native_source.zip) 的 sim5090_core_probe.py、sim5090_ordinary_skills.py、v3_mm90.py、v3_plane_dr.py 和 recovery_governor.py。编码见 [CausalFeatureStream](source/sim5090_core_v4_online.py)。

|索引|实际来源与硬件要求|
|---|---|
|0–57|29 个编码器位置与速度。仿真 joint_pos、joint_vel 对应标定编码器和同步因果测速。|
|58–86|已作用于本步的 q_cmd，按 joint_names 排列。50 Hz 已执行参考边界为 4×floor((t−1)/4)，不可使用下一条命令。|
|87–115|仿真 applied_torque 是施加力矩代理。真机需要标定后的电机电流或驱动器力矩估计，核对减速比、符号、饱和、滤波及延迟。不能用接触力代替。|
|116–144|同拍 q_cmd−q。不得以未来目标、保护后状态补齐。|
|145–164|上肢参考 FK 进度、编码器与固定偏置重建的双手位置、局部里程计位移和速度。速度为 t 与 max(start,t−4) 的差除以 20 ms。空间深度单独做重力倾角补偿，模型速度不加该补偿。|
|165–173|三轴机体角速度、重力单位向量、足部约束里程计 XY 速度和踝部 FK 高度。仿真 root_ang_vel_b 和 projected_gravity_b 对应真机陀螺与姿态估计。里程计用足部 FK、IMU 和指令，速度按 0.98/0.02 因果滤波。|
|174–190|实际底盘指令与 14 个已执行上肢参考，顺序为 OFFICIAL_POLICY_JOINT_ORDER 的后 14 项。|
|191–232|冻结协议中的 100、250、500 ms 已知路径计划，由当前进度、冻结手和控制状态推算，不读取未来实际命令。残差只用已执行参考。|
|233–240|5 个阶段位、2 个候选方向位和 1 个有效位。只允许 ADVANCE 常量、无方向选择、有效包。|

RGB-D 只供合法可见平面和空间资格，不直接作为 241 维图像输入。倾角补偿使用机体系重力，空间深度为 1000×n·(R里程计 R倾角 FK + 平移 − p0)。编码保留原右侧反射、训练均值和标准差、截断到 ±10。禁止全局根位姿或速度真值、隐藏距离、材料、接触、节点、标签和未来终止事件进入接口。仿真器可在其他诊断路径记录真值，不可转接到这些输入。输入白名单能拒绝额外字段，无法认证上游是否将真值伪装为合法数值。真机时钟偏差、关节零位、手端 FK、相机外参、里程计漂移和力矩等效性仍需校验。

## 4. 复核与论文边界

在干净克隆根目录使用 Python 3.11、NumPy 1.26、SciPy 1.15、PyTorch 2.7。先跑不依赖原始包的检查，完整回放再取两个固定提交。Git 不重复存储原始 ZIP。

```bash
python closure_manifest.py
python -m unittest -v test_system_probe
git fetch --no-tags origin refs/heads/codex/r2m-plane90-failures-20261216
git fetch --no-tags origin refs/heads/codex/linux-r2m-continuous-dr-dev
mkdir -p data/plane90 data/cd08
git archive de5b3492c45f6653df0383a42d49e1e8c16a7bca | tar -xf - -C data/plane90
git archive 89c709abed07d45fc29d4600e741f55b5467b9dc | tar -xf - -C data/cd08
python -I data/plane90/verify.py
python -I data/cd08/verify.py
python closure_replay.py
```

[校验清单](closure/SHA256SUMS) 覆盖运行链与收尾文件。旧 test_ac 的原始流测试另需按上轮报告生成本地 verified.npz。Windows 运行 17 项新测试及 11 项既有测试均通过。回放使用同步原始流，observed 有则仅替换一次。保留原采样相位和 G 事件，逐步输入，不把截止时刻提前交给模块。62 条 G 分类和结束步完全一致。截止前 3590 个推理时刻相对历史记录的最大分数差 2.99×10⁻⁷ 以内，深度差小于 0.000001 mm。回放按物理步构造采样时钟，仅核对真实控制日志的原始时戳，不模拟真机时钟认证。

论文可报告受限开发环境下 G 的分类表现、D1 对部分阻挡的时序响应和早停与误拒之间的权衡。不能据此宣称优于传统方法、证明零误放、实现模型闭环主动早停或验证真机泛化。后续交由 Linux 接入现有自主导航，仅需复核同一冻结模块、独立保护与收手回执链。本轮独立算法实验结束。
