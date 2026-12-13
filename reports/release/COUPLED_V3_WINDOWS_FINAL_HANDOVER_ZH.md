# COUPLED_V3 Windows 最终交接与 RTX 5090 接手指南

2026-12-13 · Windows / RTX 4070 Laptop · 开发证据，未进入正式评测

**接手时直接使用 [codex/coupled-v3-r2m-handover](https://github.com/ivywangming-gif/Lift-the-curtain/tree/codex/coupled-v3-r2m-handover) 的实现。** 原始工程基线为 [66b8d298ceb6a04a3114f8f26a7d990421ba2048](https://github.com/ivywangming-gif/Lift-the-curtain/commit/66b8d298ceb6a04a3114f8f26a7d990421ba2048)，[a6d26487f874428d1dd5618dbdf38c28bb6f80d5](https://github.com/ivywangming-gif/Lift-the-curtain/commit/a6d26487f874428d1dd5618dbdf38c28bb6f80d5) 封存数据和代码，[96c70f82a35033cd93782376ee2f5b816c4d3658](https://github.com/ivywangming-gif/Lift-the-curtain/commit/96c70f82a35033cd93782376ee2f5b816c4d3658) 是含旧初态和种子校验的完整实现提交。报告随其后的文档提交发布。[远端最新完整 SHA](https://api.github.com/repos/ivywangming-gif/Lift-the-curtain/commits/codex/coupled-v3-r2m-handover) 见响应顶层 `sha`。下文有可执行的比对命令。文档无法在自身内容中预先嵌入包含它的 Git 对象哈希。

- **COUPLED_V3 已有可复核的物理修复证据。** 继承九次验证，补齐 S7–S9。无需重写控制器、重训 FALCON 或重新选择 R2-M。
- **研究可从离线复核继续。** 本轮 42 次启动，42 次完成，246,248 个物理步。27 条独立开发历史共 1,480 个因果时刻，11 P、16 B。21 条用于训练，6 条用于开发验证。单独的通行复核、工程场景和历史重复均不计入训练样本。
- **主要限制是有效证据很短。** 隐藏墙进入近壁带后仅余 1–3 个 20 Hz 时刻，8 条真 P 也触发卸载。新试训显示可学习信息，正式分类性能、早停、完整在线 RGB-D 和 Ubuntu Native 均未验证。
- [数据清单](v3/manifest.json) · [42 次任务](v3/runs.csv) · [时序](v3/timing.csv) · [配对信号](v3/paired_signals.csv) · [特征表](v3/features.json) · [八包下载校验表](v3/downloads.json) · [环境和原始总账](v3/environment.json)

## 1　冻结点、证据与范围

本节的 Windows 备份文件名以本机交付目录为准。GitHub 端下载入口统一在第 7 节。

Windows 本地原始工程分支 `codex/rigid-recovery-4070-v1` 停留在 `66b8d298ceb6a04a3114f8f26a7d990421ba2048`。父提交为 `0da402f4823f533993b39bc5ed6fb9380591906e`，树为 `86b029c8d14b92af714aa889d2c52292304f4aec`。本轮从这一点另开开发分支，保留原控制器、原权重和全部历史。`66b8d29-full.bundle` 可独立恢复完整提交历史。Windows 原交付目录的 `rigid-recovery.bundle` 和 `recovery.patch` 保留原始增量。`baseline.json` 核验了Windows 原交付目录的 SHA256SUMS、两个原始 ZIP 的 CRC、历史 31 次 Native 记录及本机 recovery 目录 3,414 个文件，含失败、中断、预检及诊断。Windows 全量记录继续位于 `work/ltc/outputs/recovery`，`native_evidence.zip` 仅为精选原始证据。原始工程报告及代表性视频沿用，不按样本生成视频。

本机 Windows 11、i9-13900HX、RTX 4070 Laptop 8188 MiB、驱动 616.87、Python 3.11、Isaac Sim 5.1、Isaac Lab 0.54.4、PhysX 107.3.26，完整包版本、硬件、解算器、运行时参考和资产哈希见 `baseline.json`。原始 ONNX SHA-256 为 `8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0`，G1 USD 主层为 `7e022955b8be18cd90dd2bbcd05f14d9ae2771ac6abb7dad089eab14efee6f5d`，碰撞库为 `03dfddb9dd026ef461130372fc1d59bc499deb7ada4314bdc2b793f8d0067fa8`。本机 baseline.json 核验了其余四层、URDF、绑定校验器及初始化原始数据。布帘组使用本机 11 秒弯臂静立实测末状态，`initial_aligned.json` 的 SHA-256 为 `24ec21ce0d4e64773ad68290f91be3f0341c94dbd01e62c7b515c20ea90bb4a3`。新数据保留站姿、+0.077 rad 对齐、质量倍率 1.00947937、零更新传输延迟及同一重置扰动种子 8501。该姿态与旧 Linux 精确重置文件的等价性未证实。此处“实测”指本机 Native 记录，尚无实体机器人标定。

物理步长 5 ms，控制周期 20 ms，TGS 32/8，隐式电机，主体表面 49×65、API 16，附件 overlap 10 mm，普通帘 rest/contact 约 1.0271/6.0271 mm。PVC 沿用各条独立网格及厚度一半加 5 mm 的接触配置。没有降低精度。继承原九条 V3 验证，新增一条空场用于校核实际 V3 响应。S4 匹配回归中，旧控制和 V3 的左手均达到 20.00 mm，首次手部净法向力均在 15.155 s 越过 0.1 N，撤回后最大平移由 276.62 降至 13.68 mm，另一 V3 重复为 15.24 mm。裸板原 12 s 静稳超时得到解决。以上证据仅覆盖受控初态和给定物理模型。

## 2　控制链与职责边界

源码均以 `scripts/round4070_g/` 为根。`sim5090_core_probe.CoreProbeSkills.standing_commands` 先用编码器和上一实际目标计算分臂 RMS，读取电机负载估计并形成静立偏置。`recovery_governor.reference` 在原 R4 分支前返回。`sim5090_ordinary_skills.path_reference` 沿离散关节路径作线性插值，`path_step` 搜索不超过每拍 0.01 rad 的共同可行进度增量，未执行部分不累积。名义进度步幅为 0.02/6.118867，路径调速以 0.05 m/s 为参考。`stationary_command` 在探索时保持行走和底盘命令为零，目标高度 0.77 m，身体平衡仍由 FALCON 完成。

记 `S(x)=u²(3−2u)`，`u=clip(x,0,1)`。每臂的 `e` 是 7 关节 RMS 相对静立值的变化，`z=e−FREE(progress)`，FREE 为历史空场按进度分箱的固定误差包络，0.75 后持平。`l` 为臂内峰值电机负载比。`v` 由里程计航向投影的合法手端 FK 速度得到。请求速度取未减速下一参考点的 FK 差分，按新旧各半滤成 `r`。上一拍 FALCON 输出的上身残差为 `δ=clip(0.25a,±0.12)`，`g=max|当前参考+δ−上一实际目标|`。逐臂计算如下。

```text
D = S((r−0.006)/0.014) S((0.8−v/max(0.01,r))/0.65)
C = D S((g−0.002)/0.008)
R = max(D S((z−0.001)/0.007), S((z−0.016)/0.018), S((l−0.45)/0.25), C)
G = clip(min((0.13−表面最大绝对前向速度)/0.07, (0.32−表面最大速率)/0.14), 0, 1)
Δp = (0.02/6.118867) G (1−0.93 max(R左,R右))
```

- **减速与双手协调**。双手共享最受限一侧决定的增量，`R≥0.40` 的连续时长逐臂计数。正常阻力可以减速而继续探索。
- **受限与卸载**。两臂 `C` 同时至少 0.20，任臂 `C>0.72`，任臂持续高风险至少 40 ms，或 `e>0.08`、`l>0.70`，均可锁存双手卸载。立即记录 cutoff 和 `BIMANUAL_UNLOAD`。走完路径或到 5.5 s 则记 `ADVANCE_BUDGET`。两者都结束本轮主动推进。
- **真实命令**。`sim5090_falcon_skills.NativeSkills.step` 的下身和腰为 `q_default + 0.25 clip(a,±100)`。上肢为 `q_prev + clip(q_ref+δ−q_prev,±0.01)`。`CoreProbeSkills.constrain_upper_targets` 在受限撤回前 80 ms 对反向参考量绝对值超过 1e−5 rad 的关节，抑制仍与撤回方向相反的目标增量，最后施加原关节上下限。`recovery_trace.capture_command` 记录最终值，`set_joint_position_target` 按 Isaac 顺序下发。保留原始 29 维动作、14 维截断残差、上身实际目标减参考和 29 维 q_cmd，禁止用名义参考代替执行目标。
- **撤回与静稳**。触发当拍沿同一路径反向，名义速率倍率为 `1+max S(z/0.016)`，保留相同关节限速。无固定压墙 HOLD。回到起点后要求陀螺模长≤0.15、臂关节峰速≤0.30、里程计速度≤0.05、手速≤0.10 持续 1 s，同时最近 51 个控制点的里程计 XY 各轴跨度≤7 mm，上限 12 s。
- **分类与保护**。当前 Native 记录无在线分类器，`core_trial_result` 标记 U。所有提前结束均保留控制原因、末个合法时刻和未被 20 Hz 读取的 200 Hz 尾部。没有模型提交、没有早停得分。电机限幅、姿态和物理安全保护独立运行。仿真特有的碰撞、侧墙、布料完整性守卫可中止不安全试验，不能提供部署分类或正常运动指令。未验证实体硬件急停。

### 与旧控制的具体差异

旧 R4 以单臂请求速度大于 0.012 m/s、实速低于 0.012 m/s 且误差增量大于 0.012 rad，或增量超过 0.03 rad 等条件累计 40 ms 后冻结该臂。另一臂还能推进，首臂事件后有 0.2 s 宽限。历史版本还能进入固定 HOLD，后期立即释放版省去该段。Linux 质量修复分支 `R2M_FREE_RESPONSE_ENVELOPE_V2` 用每臂常数 0.02378111 rad 加 0.012 rad 裕度、实速低于请求的四分之一以及通常 0.15 s 持续条件，另有 4 cm、0.15 s 站姿后退检测变体。`MEASURED_ANCHOR_RETURN_V1` 先向 `q+静立偏置−残差` 卸载，再按五次平滑曲线回起点，存档记录裸墙未改善。V3 在推进期间就检查目标滞后与 FK 失速，双手共同减速、单次切换并约束撤回开始的实际目标方向。Linux 的可核对范围限于本地版本化源码与归档，未重连服务器，也没有把这些不同历史分支当成同一次对照。

## 3　部署与数据接口核查

`recovery_wall_front_m` 仅用于静态场景构造和初始化时断言实际平面。控制和网络不读取障碍类别、墙距、节点、净法向力、原生接触、root 世界状态或通行真值。底盘姿态来自机身角速度与重力方向，末端来自关节 FK 和足式里程计。独立审计使用仿真真值，并与在线特征分开保存。摄像头只用于 A1-Passage 的可见平面目标。原 A2-Autonomous 未运行，控制器本轮仍是固定的无模型工程模式，未宣称在线 R2-M 闭环已启用。

每条轨迹按 `control_50hz.step=k` 对齐后续 `k+1…k+4` 的 200 Hz 实际目标。隐式电机 `applied_torque[n]` 在推进期可由 `clip(Kp(q_cmd[n]−q[n−1])−Kd qdot[n−1],±τmax)` 重建。这是命令侧负载代理，不能解释成接触力。核查覆盖关节重排、原动作、真实目标、每拍残差、撤回约束、名义计划和反馈时序。实现见 `v3_features.py`，逐条误差在 `timing.json`。

`sim5090_core_v4_dataset.causal_history` 与 `sim5090_core_v4_online.CausalFeatureStream` 双路径重算。241 维为 145 维关节位置、速度、目标、负载与误差，20 维双手参考进度与 FK、相对位移和速度，9 维 IMU、重力、二维里程计速度与踝 FK 高度，17 维底盘与上肢参考，42 维已知名义计划，另有 5 维阶段、2 维候选、1 维有效位。计划由当前进度和固定路径向前推 100/250/500 ms 独立重建，只表示未受限时的名义意图。原始动作在并行的 `executed_50hz.npz` 和原记录中，未扩张 241 维。未给数据额外叠加合成硬件噪声或传输延迟。

只从第一条 ADVANCE 起每 10 个物理步读取一次，首帧 14.005 s。仅纳入仍在推进时的反馈，阶段恒定、候选全零、有效位恒真。历史长度本身与标签相关，直接按各自末帧训练会泄漏。开发诊断严格采用同族同外层、同一时钟下都有数据的 P/B 成对前缀，等长无 padding，网络不读结束时间或未来保护事件。每个独立 episode 从全新隐状态开始。旧 R4、持续压墙、历史 Linux 变体以及原九条工程记录都不进入本次训练。旧模型可保留结构和通道语义，未证明能直接迁移其归一化、权重或决策阈值。

## 4　接触证据和九类场景

全部时间从仿真启动起算，14 s 起前伸。下表中进度为最后执行参考的左臂比例，双手共享增量。位移是从本次前伸起点计算的里程计系 FK 最大前移量，和世界系穿过布面多少是两个量。表中用首条标准工况，不把复测当新条件。

|工况与运行 ID|20 Hz 帧|进度|左 / 右前移 mm|停止前伸 s|实际结果|
|---|---:|---:|---:|---:|---|
|空场 empty|110|0.885|199.6 / 193.7|19.50|预算结束，恢复|
|S1 普通帘 s1_final_v3|110|0.870|194.6 / 191.6|19.50|预算结束，全身通过、停稳|
|S2 重帘 s2_final_v3|110|0.877|194.4 / 193.6|19.50|预算结束，全身通过、停稳|
|S3 裸板 bare_v3|11|0.085|22.7 / 26.4|14.54|双手卸载、恢复，复测 11 帧|
|S4 隐藏 2 cm s4_v3|24|0.189|57.1 / 58.8|15.18|卸载、恢复，复测 24 帧|
|S5 隐藏 4 cm s5_v3|32|0.251|77.0 / 78.9|15.56|卸载、恢复|
|S6 隐藏 6 cm s6_v3|38|0.303|96.9 / 96.4|15.90|卸载、恢复，复测 39 帧，两次后退并停稳|
|S7 PVC 六条代理 S7|110|0.882|199.2 / 193.6|19.50|预算结束，通过、停稳，10,284 步|
|S8 网状帘代理 S8|69|0.537|165.2 / 158.7|17.44|卸载后恢复，通过、停稳，9,580 步|
|S9 整轨代理 S9|87|0.680|184.2 / 177.0|18.32|卸载后恢复，通过、停稳，9,108 步|

原九条合计 44,992 步。裸板组保持原始非对称 `initial.json`，其余布帘对照和本轮新数据使用 `initial_aligned.json`。原重复 `paired_bare_v3 / paired_s4_v3 / repeat_s6_v3` 使用 8502。S7–S9 使用同一推进与撤回协议，探测期两手附近布面最大前移分别 66.3/76.1、130.8/115.4、150.4/135.5 mm，约束见各自 `interaction`。S9 在 0.28 m 整轨行程、2 N·s/m 黏性阻尼、1 N 阻力上限下，工程与开发探测横移跨度仅 0.00343 和 0.00340 mm。**中心通行不能证明滑轨机构已产生有意义的运动**。三种材料都是物理代理，未做实物材料辨识。

### 哪些信息来得及被网络看见

|原工况|手部刚体力首次超过 0.1 N|风险首次出现|反向|最后超阈|分离诊断|近壁带后帧数|
|---|---:|---:|---:|---:|---:|---:|
|裸板|14.500|14.52|14.54|14.600|14.730|无布|
|S4|15.155|15.16|15.18|15.205|15.370|2|
|S5|15.525|15.54|15.56|15.585|15.775|3|
|S6|15.880|15.88|15.90|15.930|16.045|1|

反向时仍可能有力，力的消失、几何分离和后续站稳也各有独立时间。原七条刚体记录含重复，主时钟只有 4 条在反向前采到超阈后的样本。用原记录把首帧从 5 ms 移到 15 / 30 ms 作敏感性分析，分别为 5 / 6 条。未改变实训时钟，事件与采样同拍也不能保证留有部署推理时间。

在 15.155 s，空场、S1、S2、S4 的两手前速依次为 53.1/53.0、53.2/51.9、53.8/50.3、24.1/15.8 mm/s。同刻左臂 effort 比约 0.1366、0.1369、0.1373、0.1396，残差峰值约 0.0603、0.0606、0.0607、0.0606 rad。整段 S2 峰值跟踪 RMS 为 0.0488/0.0515 rad，负载比 0.266/0.260，残差 0.0821/0.0894 rad，S4 分别为 0.0288/0.0289、0.150/0.139、0.0610/0.0579。重帘持续推进更久，单独按峰值大小分类会混淆材料阻力与刚性约束。

新 16 对同外层匹配的物理量在 14.40 s 前的配对采样差为零。以手局部包络附近布面进入板前 2 mm 带作独立诊断，之后只有 1、2、3 帧的分别为 2、8、6 条。10 条采到刚体力超阈后时刻，3 条超阈但采样错过，另 3 条未观测到手部直接超阈。`a_S4` 在 15.075 s 进入近壁带，最近仍在板前约 0.787 mm，15.155 s 左手速度为 −5.6 mm/s，对应 `a_S1` 为 53.6。重帘 `a_H5` 与 `a_S2` 在 15.555 s 分别为 2.0 与 54.7 mm/s。`b_S4` 最后时刻速度反而更快，`c_S4` 仅一个近壁时刻。可利用时序变化，但不能要求每条都出现单调减速或连续三帧证据。没有因此延长压墙。

### 物理真值如何独立得到

1. `v3_physics.barrier` 从保存的 `scene.usd` 单层读取静态碰撞盒、尺度、侧墙搭接和实际前表面。固定板封闭原开口且覆盖直立高度才据此给 B，适用范围是原开口直立通行。并未把每个 B 都撞行一遍。B 的监督资格还要求独立受力或近壁布面证据。
2. `v3_manifest.passage_proof` 在相同有效场景、实测初态和机器人资产下另起一次 A1-Passage。全身几何最小 x 超过 0.80 m、留在原宽度、无侧墙触点、无失败并停稳才给 P。没有通行证明则待定。独立复核复用相同控制体系，未声称由独立机器人策略产生。
3. 逐物理步把真实变形节点或面中心变换到手局部系，对原生凸手包围盒距离 ≤5 mm 判邻近。25 mm 邻域的节点相对起探前移 ≥10 mm 用于变形检查。27 条都通过双侧检查。两手中较弱的一侧在所有 P / B 中最少分别有 522 / 106 个邻近物理步，局部前移最低分别为 68.35 / 17.03 mm。没有发现正例系统性未充分交互。邻近度只是几何代理，不能由此反推出力或精确穿透。逐条凭据保存在 `proof / interaction`。

## 5　通行、里程计与视觉限制

以真实 RGB-D 观测建图时刻对齐坐标系，在离线世界系核对可见平面后方 3 m 的固定目标。原 S1 / S2 都通过原开口、无侧墙接触、停稳，最低净距 0.250 / 0.270 m。终点相对目标偏差分别为 (−0.081, −0.324) 和 (+0.346, −0.426) m，范数 0.334 / 0.549 m。终态航向 0.318 / 1.979 rad。两次均未达到 65 mm 位置诊断界限。原验收的制动启动、通行和静止条件与最终目标精度要分别报告。

原里程计终点估计减真值为 (+0.067,+0.280)、(−0.350,+0.387) m。`v3_passage.PassageOdometry` 以 IMU 角速率积分航向，用重力对齐双踝 FK，每足四个支撑球心。连续两拍相对最低点的高度差取最大值，按 `exp(−max(dz_prev,dz_now)/0.003)` 加权，累加前拍减当前拍的平面位移。原两条离线回放 RMS 从 0.185/0.299 降至 0.059/0.077 m。`sim5090_ordinary_feedback.py` 中的可选入口仅在 `core_probe_done` 后的中心 `normal_pass_tap` 启用，以 0.70 m 前向预瞄保留横向误差，沿用原速度反馈、航向及制动。`v3_navigation_audit.py` 仅离线读取真值。

|组别|世界系终点误差 m|最低净距 m|
|---|---|---|
|原 S7、S8、S9|0.531、0.355、0.458|0.265、0.275、0.256|
|新 a、b、c、d 普通帘复核|0.0595、0.2085、0.0658、0.1912|0.291、0.340、0.380、0.325|
|新 a、b、c、d 重帘复核|0.1911、0.1320、0.2074、0.1482|0.271、0.332、0.361、0.311|
|新 PVC、网状、整轨复核|0.205、0.157、0.077|0.311、0.315、0.325|

11 次新闭环复核全部通过并停稳，只有 `a_S1_ref` 满足 65 mm 诊断界限。配置不同，不能把差距解释为严格同配置对照。**完整连续在线 RGB-D 未获验证**。Windows 通行使用起步前机载 RGB-D、CPU DINO/SAM 及冻结地图，A1-Probe 关闭相机。未运行 A2-Autonomous。连续视觉、航向漂移和终点精度留给 5090。

## 6　数据划分、质量与试训

|本轮计数口径|完成 / 启动|物理步|进入监督|
|---|---:|---:|---:|
|空场与 S7–S9 工程补测|4 / 4|34,060|0|
|独立 A1-Probe|27 / 27|109,672|27|
|独立 A1-Passage 复核|11 / 11|102,516|0|
|合计|42 / 42|246,248|11 P、16 B|

42 条均完成恢复，待定 0、技术无效 0、真实任务失败 0，以工程通行与恢复口径计。终点精度未达标已另计。`manifest.json` 中非探测任务的 U 只是无监督职责。原运动修复总账另有 31 次，含 18 次完成、5 次筛查未过、3 次启动失败、2 次站立准备、2 次中止、1 次中断，均保留在 `environment.json` 的 `runs`。之前 CPU 审计重复追加 USD 搜索路径，超出 Windows 环境长度而出现临时 U。保留原故障清单于本机 `outputs/coupled_v3_analysis/audit_path_incident`。修正为幂等加载并重复读取 350 次后，从原文件重建最终清单。Native 未因此重跑。没有按卸载改签标签。

|物理家族|划分|宽 m|阻尼 / 静摩擦|褶幅 mm|普通 / 重面密度 kg/m²|帧数 S1、S2、S4、S5、S6、H5|
|---|---|---:|---|---:|---|---|
|v3dev_a|Train|1.36|0.049 / 0.47|1.5|0.232 / 0.335|110、64、24、32、39、32|
|v3dev_b|Train|1.44|0.057 / 0.51|3.0|0.247 / 0.357|110、92、24、32、39、32|
|v3dev_c|Train|1.51|0.053 / 0.45|2.3|0.268 / 0.378|110、65、23、31、39、31|
|v3dev_d|Validation|1.40|0.055 / 0.49|2.7|0.254 / 0.349|88、79、24、32、39、32|

每族 S1、S2 各一条 P，S4、S5、S6 为普通帘后 2、4、6 cm，H5 为重帘后 4 cm，四条均获 B。相同外层的几何、物理、悬挂及帘片配置逐项比较。同一初态种子下有 24 个不同物理配置，8 P、16 B。三个新家族 `v3dev_proxy_S7/S8/S9` 的 `p_S7/p_S8/p_S9` 各一条 P，110、69、78 帧，均入 Train。P 共 975 帧，B 共 505 帧。帧、配对和截取前缀均非独立样本。

全体 42 条校验中，实际命令、原动作到控制目标、负载重建及双编码器逐元素最大差均为 0，名义计划最大差 5.96×10⁻⁸。`v3_design.physical` 与 `physics_scene_builder.resolve_wall_gap` 保留闭区间 [0.02,0.06] m 的浮点输入。0.05、0.055 和 0.05632 m 只做了接口测试。未按墙距调整控制、停止或采样。未使用正式 Calibration、Test、Confirmation，未开始随机距离研究。

### R2-M 固定网络诊断

`v3_train.py` 直接调用 `sim5090_expa_r5_models.make_model('R2-M')`，195,457 个参数。每次独立初始化，CPU 单线程，种子 50900，AdamW，学习率 0.001，权重衰减 0.0001，梯度范数上限 1。每轮一次聚合 BCE 梯度更新，固定 30 轮。先用 `sim5090_predictive_memory.canonicalize` 作原有镜像变换，以 Train 监督前缀求总体均值和标准差，双臂共享统计量，标准差下限 0.0001。精确列序与最终统计见 [features.json](v3/features.json)，两次各自的均值、标准差、特征名和模型均在对应 `r2m_dev.pt`。

每个共同 20 Hz 时刻只使用当时已有前缀。B 在近壁带出现后且 P 局部前移已达 10 mm 才计算这对的损失。该选择使用独立物理诊断，仅用于离线监督和评分，不是在线触发器。全量 Train 有 27 对同外层时刻，另在 8 个已支持的时钟把三种只有 P 的代理与轮换的 Train B 等长配对，共 24 对跨材料辅助时刻。二者在 CSV 的 `comparison` 分列标识，跨材料行的 `family` 指 B，P 家族查 `passed` 的 ID。Validation 保留 d 的 9 对同外层时刻。没有末帧标签、padding 或不同阶段，相同前缀可在不同监督时刻重复使用，长轨迹的剩余部分仅逐帧推理。代理没有对应 B，仍有材料相关偏差风险。完整历史按各自结束时刻取最后一帧会泄漏，不能这样评估。

|独立历史|Train / Validation|Train BCE 初→末|Validation BCE 初→末|Validation 平均 P 分差|
|---|---|---|---|---:|
|[早期 12 条](v3/pilot12_diagnostics.json)|a 6 / d 6|0.6950 → 0.1599|0.6956 → 1.2663|+0.2846|
|[最终 27 条](v3/final_dev_diagnostics.json)|21（9 P、12 B）/ d 6（2 P、4 B）|0.6935 → 0.2435|0.6958 → 0.4211|+0.5088|

分差为同一时刻 `P分数(真P)−P分数(真B)`。早期试训过拟合，重帘对两侧均接近零，S5 平均分差 −0.035。最终 d 的 S4、S5、S6、H5 平均分差分别为 +0.558、+0.469、+0.490、+0.539，重帘对均值 0.561 / 0.021。两次数据量和训练配对构成都变了，不能归因于单一因素。逐例重置状态，逐帧与批前缀最大差分别 8.34×10⁻⁷、3.58×10⁻⁷。复查首例重放与截断前缀一致。未选阈值，没有计分类正确率或早停收益。d 已重复查看且只有一个家族。

[初次损失](v3/pilot12_loss.csv) · [初次配对](v3/pilot12_equal_time_pairs.csv) · [初次逐帧](v3/pilot12_scores.csv) · [最终损失](v3/final_dev_loss.csv) · [最终配对](v3/final_dev_equal_time_pairs.csv) · [最终逐帧](v3/final_dev_scores.csv)

## 7　源码分工和下载索引

下面的脚本都在 [scripts/round4070_g](../../scripts/round4070_g)。保留历史文件名中的 `5090`，它不表示本轮使用了该设备。

|层次|真实入口和文件|
|---|---|
|原始控制|`sim5090_falcon_skills.py --mode eval --task ordinary_skills` → `sim5090_core_probe.py` → `recovery_governor.py` → `sim5090_ordinary_skills.py` 与 `NativeSkills.step`。冻结点后未修改这些文件|
|原始配置|`recovery_prepare.py`、`recovery_launcher.prepare`、`sim5090_falcon_foundation_contact.py`、`physics_scene_builder.py` 和 `research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs`，含原九类场景使用的模板和墙距接口|
|采集和审计|`v3_design.py` 构造家族和代理，`v3_collect.py / v3_batch.py` 是本轮 Windows 采集，`v3_audit_progress.py` 是队列观察器。`v3_freeze.py / v3_clock.py / v3_features.py / v3_physics.py / v3_manifest.py` 负责版本、时序、数据和独立证明|
|仅探测后导航|`v3_passage.py`、`sim5090_ordinary_feedback.py` 受开关保护的小范围入口、`v3_navigation_audit.py`。A1-Probe 不读该反馈|
|学习与交接|`v3_train.py`、`v3_export.py`、`v3_handover.py`、`test_recovery_governor.py`、`test_v3_dev.py`。`recovery_video.py` 为记录回放，`recovery_replay.py` 为给定反馈的控制诊断|

**下载**　Git 保存代码、配置模板、测试、本文、清单、分数和 LFS 指针。[八个 ZIP 的仓库目录](../../handover/v3) 通过 Git LFS 下载。合计 **1,636,243,254 字节**。独立 HTTPS 克隆后已通过 `git lfs fsck`、逐包字节和 SHA-256 核对及解包。表中每个文件名链接到对应 GitHub 页面，右侧为精确哈希。

|包|字节|SHA-256|
|---|---:|---|
|[runtime.zip](../../handover/v3/runtime.zip)|13,315,708|`222aaa383b2b9a843e0ed19c5fabe14f04e96425a3a2d897e4ce514b12bf5b7f`|
|[histories.zip](../../handover/v3/histories.zip)|219,934,804|`0e093f00385757f8e6f4ddaeaeeacbf4f7de2af073ba11d5f89b72b8bdbe8bad`|
|[replay.zip](../../handover/v3/replay.zip)|281,101,628|`7cb4382cc407439c2d716d5883fa106264d3426a0586883150fef028294d99fd`|
|[geometry_a.zip](../../handover/v3/geometry_a.zip)|236,684,982|`c998c4ac71c240caa0e76b98633cf5833a6d91b2dd2cc8fd618cbf1a7f60b170`|
|[geometry_b.zip](../../handover/v3/geometry_b.zip)|252,751,434|`eae23b5a2b3ff75bd884f04303d44ab798ba7a8669913632d1fe5d31bf88200c`|
|[geometry_c.zip](../../handover/v3/geometry_c.zip)|235,138,420|`2f9ddae9ae8319299b78f7e07fd6dec57af4efceb6ffab346f0d28211323ece5`|
|[geometry_d.zip](../../handover/v3/geometry_d.zip)|224,697,673|`a426ddc72c02f7d0c86437c6ae34523424bc85c4869658532328eeac6907effe`|
|[geometry_p.zip](../../handover/v3/geometry_p.zip)|172,618,605|`8a0df393faff21453f2a0b10d8ddcd9831d0fae017a7ac4d4817ebc370631d24`|

- `runtime` 提供原始 FALCON ONNX、URDF、五层 G1 USD、Windows 碰撞证据与校验器、站姿源数据、初态、bank、criteria、原协议和路径。`histories` 提供 42 次任务的选定原始记录、27 条有效监督、两份模型和全部训练日志。只做离线训练先取这两包即可。
- `geometry_*` 保存覆盖主动探索的原始完整节点分块，未重新编码。索引只列覆盖区间，与完整仿真时间线不同。`replay` 另含原九条的本体和动作数据、轨迹、S4 完整几何回放、四段 MP4、可视网格、各通行轨迹与冻结 FALCON Torch 状态。未上传整个 outputs、Kit 软件、视觉模型、凭证或个人文件。
- [runtime 文件表](v3/runtime.files.json)、[histories 文件表](v3/histories.files.json)、[replay 文件表](v3/replay.files.json) 及同目录 `geometry_*.files.json` 给出包内相对路径、大小、传输哈希和 Windows 原始哈希。原始数据文件保留，路径型 JSON 作可移植重写。`original_sha256` 供回查原件，`sha256` 校验解包件。例，移除绝对路径后的 `initial_aligned.json` 为 `779de7505e204ec1161d6d4fda109099068da0fc9249cd88651c04f20aedb544`。源记录中的证明哈希与初次 checkpoint 仍指向 Windows 原件，映射用清单和 `windows_source_sha256`。文件名相同不代表可复用。
- FALCON 本机来源提交 `a967a6d8494f57777cf8d266a644ac8e45833301`，包内保留 MIT 许可。URDF SHA-256 `3a561056e659cdcaaadeee6e650c2cff7ad0a11f27a43c3909c98ccb31e06a1a`。运行时 `sim5090_falcon_skill_model.FalconSkillActor.warm_start` 从 ONNX 两分支加载，`--official-upper-residual` 令 `zero_upper=False`。原运行无需额外 Torch 检查点。为交接另导出同值 CPU state_dict，SHA-256 `0250f274076a3f9db932783b8d7e9a4464e1539eb995972f0f73a00edc2ce1c6`，32 输入对照最大绝对差 2.86×10⁻⁶，无优化器更新。
- 视觉条件另从 [IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) 和 [facebook/sam-vit-base](https://huggingface.co/facebook/sam-vit-base/tree/70c1a07f894ebb5b307fd9eaaee97b9dfc16068f) 的固定版本取得，或按 [vision.json](v3/vision.json) 逐文件核对并复用本机缓存。包括权重、分词、预处理和配置。只有 A1-Passage 需要，不能推断 5090 已经具备。Isaac 默认地面资源也需环境缓存或可访问。
- 归档外的 Windows 原始日志、全长几何、旧模型、早期失败与中断的全量文件留在本机。冻结前总账和哈希已入 Git，未将历史失败混入监督。`windows_calibration` 的 DLL、原目录和驱动标识仅为来源证据，不作为 Linux 可执行路径。

### 目录约定

解包后以仓库根为工作目录。`outputs/coupled_v3_dev/<id>/` 包含 `registration.json`、`scene.json`、`protocol.json`，后者的 `joint_reference_path` 为双手实际路径。`native/legal_proprio_200hz/index.json` 索引未改动的 NPZ，`native/control_50hz.npz` 含全程执行动作和目标。`outputs/coupled_v3_analysis/<id>/` 内 `native_probe_prefix.npz` 为 20 Hz 输入，`executed_50hz.npz` 为推进期动作，`timing.json / interaction.json / signals.npz` 为审计。`evidence/{pilot12,final_dev}/` 各自有 `r2m_dev.pt` 和日志。Windows 启动命令保存在每次注册的 `command` 数组，`ISAAC_ENV/` 代指原 Python 环境。`v3_handover.py` 在当前解释器下重建命令，不执行历史命令字符串。

## 8　Ubuntu 5090 接手顺序

先用已有的 Python 3.11 环境。Windows 原运行版本为 Python 3.11.15、PyTorch 2.7.0+cu128、torchvision 0.22.0+cu128、NumPy 1.26.0、SciPy 1.15.3、ONNX 1.22.0、Transformers 4.57.6 及第 1 节的仿真栈。完整包清单供对照，不能把 Windows wheel 清单直接在 Linux 安装。离线读取 USD 需能导入 `pxr.Sdf`。保留 Python 断言。

**第一步，下载到独立新目录，核对版本。**

```bash
set -euo pipefail
branch=codex/coupled-v3-r2m-handover
repo=https://github.com/ivywangming-gif/Lift-the-curtain.git
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch "$branch" "$repo" ltc-v3
cd ltc-v3
git lfs install --local
git rev-parse HEAD
test "$(git rev-parse HEAD)" = "$(git ls-remote origin "refs/heads/$branch" | cut -f1)"
git merge-base --is-ancestor 66b8d298ceb6a04a3114f8f26a7d990421ba2048 HEAD
git lfs pull --include='handover/v3/*.zip'
git lfs fsck
export PYTHONPATH="$PWD:$PWD/scripts/round4070_g${PYTHONPATH:+:$PYTHONPATH}"
s=scripts/round4070_g
python "$s/v3_handover.py" unpack all
```

下载受限时可以先用 `git lfs pull --include='handover/v3/runtime.zip,handover/v3/histories.zip'` 和 `python "$s/v3_handover.py" unpack`，暂缓全量 fsck、physics 和视频回放。脚本只添加新文件，对同路径不同内容拒绝覆盖。Windows 长目录检出须用短路径或为本次 clone 加 `-c core.longpaths=true`。本机首次独立克隆曾遇到这一问题，第二次独立克隆已成功。

**第二步，先复算，再讨论新实验。** 下列测试不会启动 Kit 或训练。

```bash
python -m unittest test_recovery_governor test_v3_dev
python "$s/v3_handover.py" verify
python "$s/v3_handover.py" checkpoints
python "$s/v3_handover.py" physics
python "$s/v3_handover.py" case a_S4
```

`verify` 在临时目录由 200 Hz 重建 27 条输入和实际动作。`checkpoints` 验证两次权重并逐帧重置回放，预期各 595 和 1,480 个分数。`physics` 加做节点交互、碰撞盒及通行复核，需要五个几何包。独立 Windows 下载副本已通过上述物理和模型检查与 14 项测试。最后一行为无仿真的单例命令预检，可换 `bare_v3`、`s4_v3`、`s5_v3`、`s6_v3`、`s1_final_v3`、`s2_final_v3`、`S7`、`S8`、`S9`。加相机的用例会先校验视觉依赖。

**第三步，核对目标主机的真实碰撞绑定。** 使用已经校准过的 Linux 项目副本作为 `HOST`，要求其 `outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json` 及来源文件仍在。Windows 库与 PhysX `_physx.cp311-win_amd64.pyd` 绑定，不能用其哈希替换 Linux 的 `.so`。目标机校准必须匹配五个 USD 层、形状、顺序、验证器和本机模块。`v3_handover.bind` 逐项比较，单独生成重定位库和 `host_bank.json`，bank 只变更 `native_library_sha256`。`audit_sim5090_cloth.bind_library` 仍在真正启动时检查 Native 清单。若不匹配，在所提供的 G1 USD 上完成本机校准后再继续，保留差异证据。不要放宽检查或重写 COUPLED_V3。

```bash
# HOST 由接手者设置为已有校准工程的绝对路径
python "$s/v3_handover.py" case a_S4 --host "${HOST:?set HOST to the calibrated Linux checkout}"
# 完成上一步核对后，才在目标机运行一个独立单例
python "$s/v3_handover.py" case a_S4 --host "$HOST" --execute
```

只指定 `--host` 会校验并分离存放校准文件，不启动物理。`--execute` 在全新 `outputs/v3_reproduction/<id>` 下调用 `sim5090_falcon_skills.py --mode eval --task ordinary_skills --ordinary-test reach`，通行则为 `workflow`。禁止覆盖旧目录。Linux 侧先看重置姿态、32/8、预训练输出、200/50/20 Hz 和匹配受限时序，随后才补视觉和导航验证。本轮未连接或运行 5090。Windows 的 `v3_batch.py` 和 `v3_collect.py` 使用原 Windows 路径，不能直接当 Linux 启动器。

**可选复现命令**　由后续研究者按需执行。写入新的目录，保留发布检查点。

```bash
python "$s/v3_train.py" reports/release/v3/manifest.json outputs/reproduction_final_dev
python "$s/v3_train.py" reports/release/v3/pilot_manifest.json outputs/reproduction_pilot12
python "$s/recovery_video.py" outputs/recovery/s4_v3/native outputs/replay_S4.mp4 S4_COUPLED_V3
```

回放另需原版本 trimesh、Numba、OpenCV 及 imageio-ffmpeg。无需再次启动 Native 来观看记录。首批试训的复现使用初始子清单，后加的代理分支在其中没有样本。

## 9　Windows 队列已收尾

串行运行，一次一个 Kit。27 个 Probe 的 worker 墙钟中位 280.86 s、板卡显存采样峰值 3,511 MiB。11 个独立通行复核中位 725.34 s、板卡峰值 5,364 MiB，worker 自报峰值 5,346 MiB。板卡读数每约 3 s 采样，不能解释为精确的进程分配峰值。42 个任务累计运行计时约 18,502 s，含启动和审计开销，非单次连续计时。资源保护与原解算器保留。未为每条数据生成视频。

Native 批处理与审计进程自然退出，均返回 0。最终清单无剩余任务。没有安排扩采、定时工作、训练重启或进一步控制修改。优先研究短因果窗口与跨家族稳健性，其次是完整在线视觉和导航。正式校准、连续距离插值研究及独立确认均留到后续。

2026-12-13 11:25:59 香港时间，系统检查 Python、Pythonw、Native、Kit、Isaac 实验进程共 0 个，RTX 4070 利用率 0%，显存 144 / 8,188 MiB。运行队列已结束。Windows 备份含原始完整 bundle、此次完整 Git bundle 和 patch。Git bundle 只能保存 LFS 指针，离线转移仍须同行携带八个 ZIP。
