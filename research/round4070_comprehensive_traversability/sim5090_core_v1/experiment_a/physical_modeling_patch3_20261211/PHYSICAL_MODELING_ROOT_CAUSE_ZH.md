# Experiment A 物理建模根因审计

日期：2026-12-11。基线提交：`3ad2092`。本轮为 Native 工程验证，未生成正式监督标签，未训练或校准 R2-M，未修改 FALCON、旧场景或旧试验。R2-M 旧在线结果仍为 `DEVELOPMENT_ONLINE_UNCALIBRATED`。

## 当前结论

1. 已修正隐藏墙几何审计中的方向错误，并实现连续浮点墙距及实际 USD collider 读回。旧 S4 的 `-22.537mm` 不能继续解释成实际穿透。
2. 已找到共享的**碰撞配置敏感性**：原布料未显式设置 `PhysxCollisionAPI` contact/rest offset，运行时自动值未由现有 tensor API 暴露。无 G1 的匹配场景也在激活阶段出现墙相关差异；显式设置具有厚度依据的 offset 后，初始差异明显减小。
3. G1 同时刻撤回配对中，原 S6 后移约 170.4mm；显式 offset 的 S6 后移约 3.48mm并完成回位。没有改变 FALCON、墙距或撤回时间。这支持先修正物理接触建模，不支持直接归咎于 FALCON。
4. 完整探索已经完成：无墙深度16.35/13.30cm，2/4/6cm墙分别约2.00/2.43、4.00/3.94、5.97/5.88cm。真实墙约束仍然存在，但充分加载后S4/S6仍分别出现约14.52/16.24cm身体平移，未通过原回位验收；S5回位通过但运动质量未通过。新的接触模型尚未完成物理定标，不能只用浅探测后的成功回位宣布修复完成。

## 真实几何与旧 S4 数值

世界法向为 +X，名义初始帘面 x=0.720m。隐藏墙厚 0.040m，前表面定义为 collider 世界边界的最小 X，不是墙中心。单位由 USD 读回为 1m/unit。

旧公式取 `min(nodes_x - wall_front)`，既方向相反，也取了远离墙的节点。S4 原记录节点 X 范围约 `[0.717463, 0.720511]m`、墙前表面 0.740m：

```
旧指标 = 0.717463 - 0.740 = -22.537mm
正确方向的最近表面净距 = 0.740 - 0.720511 = +19.489mm
```

因此该负值是错误定义的诊断量，不能证明几何穿透，也不能证明 contact/rest 有效范围没有重叠。新审计保留旧值并写入单独字段，未覆盖原证据。

S4 的 5.4277m/s 节点峰值确实存在，位于显式 step 3、t=0.015s；该时刻邻边伸长约 1.0636，attachment 漂移约 0.110mm。旧全程最大伸长约 1.1307、attachment 漂移约 0.130mm。修正公式不等于消除此速度峰值。还没有证据将其唯一归因于墙、机器人或求解器中的某一个因素。

G1 fixed-tip 是刚体上的固定参考点，不是最前端 cooked collision surface。原 S6 t=15.50s 时 fixed-tip 深度约 27/22mm；手掌、腕和前臂的原生 property-query 外包络到墙的正向净距下界约 21/27mm。后者是保守分离证据，不是精确三角网格接触距离。rubber-hand 的已认证库也只支持 conservative outer-envelope separation，不能假装取得精确 cooked hand 接触面。

## PhysX 实际参数与后端限制

后端：Isaac Sim 5.1 / PhysX 扩展 107.3.26+107.3.3；实际布料使用 surface-deformable beta 的 OmniPhysics surface simulation/collision mesh，不是 particle cloth。Particle Contact Offset、Particle System Rest Offset、Solid Rest Offset 对当前资产均为 **N/A**，不能拿粒子后端默认值补空白。

| 项目 | 当前读回/证据 | 限制 |
|---|---|---|
| 布料网格 | 25×33，825节点；匹配资产宽约1.3873m、高约1.99m | 边间距约54–62mm，与墙距同量级，尚未完成网格收敛 |
| 面密度/厚度 | 约225g/m²；2.0542mm | USD density×thickness，并非独立称量的原生总质量 |
| 拉伸/剪切/弯曲 | 523.5257 / 250 / 0.0202929 | 实际 authored material 值，不等于真实织物定标 |
| 速度阻尼/动态摩擦 | 0.0558036 / 0.3587355 | 静摩擦 authored 0.4484193，但当前 deformable 后端不支持静摩擦 |
| 原布料 contact/rest | API未显式应用；schema 读回 `None` | 不是0；自动运行时数值尚不可读 |
| 刚板 contact/rest | 0.005 / 0m，真实碰撞启用 | contact candidate 范围不等于静态阻挡距离 |
| 新工程候选布料 contact/rest | 0.00602710 / 0.00102710m | rest=半厚度，contact=rest+5mm；对有墙/无墙同样应用，未改变共享默认值 |
| 顶部 attachment | 25顶点、世界固定；auto overlap 0.010m | 自动过滤距离不可简单解读成接触厚度 |
| 时间步/求解器 | 0.005s；TGS；G1 position32/velocity8 | deformable authored Omni迭代8；PhysxBase schema默认16；尚未独立读回内部实际迭代，不能宣称布料确定使用8次 |
| restitution/CCD | 刚体默认 restitution 读回以原始参数表为准；scene CCD关闭 | 不以未暴露参数编造有效冲量或穿透修正量 |

原始 USD 属性、是否 authored、已应用 API、几何和 solver 文件路径及哈希见 `ACTUAL_GEOMETRY_AND_PARAMETER_READBACK.json`，最小场景逐项属性见输出目录中的 `NATIVE_PARAMETER_READBACK.json`。

官方资料说明 surface deformable 可配置独立 PhysX 扩展属性；schema默认值与实际是否应用必须区分。[Physx deformable schema](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/physx_deformable_schema.html)

当前后端不提供 deformable contact reports；静摩擦不受支持，USD也不能恢复全部内部接触历史。因此没有伪造布料—刚板接触力、冲量或精确接触起点；保存状态的视频仅作渲染回放，物理对照均从初始化开始运行。[官方物理限制](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/current_limitations.html)

## 无 G1 的原生配对证据

每次 Native 场景同时运行相同外层布料的无墙/有墙对照，顶部 attachment、重力、材料及初始生成参数相同。两个布料在 Y 方向分开，均有真实碰撞。探头是自由动态刚体，只赋初始速度，之后没有规定运动轨迹或施加虚构反作用力。

- 最初8次每次600个显式物理步，随后新增显式offset移动探头的5ms/2.5ms配对；最终数量、采样率及步数见 `MINIMAL_NATIVE_RUNS.csv`。最早试验的 summary 写601是报告 off-by-one，原CSV的step0…600可验证600次推进，旧文件未改。
- 后续 callback 检查发现 `reset()` 已执行2次内部物理推进；所以激活态与 authored rest state必须分开。后续每次总callback602、显式循环600，200Hz记录。
- 2cm墙、近场低速探头的原设置，在完成reset时墙侧节点速度已达约0.8855m/s，无墙约0.1271m/s；两侧 authored rest points 一致。差异先于正式探头运动采样，不能都解释成 G1 阻挡反馈。
- 远离布面的静止探头配对：原设置激活后墙/无墙节点差约1.971mm；显式offset后约2.44µm。两个条件不需要G1或接近中的探头即可出现差异，支持碰撞配置本身的影响。
- 原设置下，4cm墙的自由探头末速约−0.0858m/s，无墙约−0.0376m/s，提供真实动力学差异；它不等于力传感器，也不证明当前材料已经定标。
- 6cm墙、3秒低动量探头没有充分加载刚板，两侧末速近似一致。此弱激励结果不能被当作6cm墙已经可观测的证据。
- 显式offset、2cm墙、移动探头在5ms及2.5ms下分别完成600/1200步。无墙末速约−0.03742/−0.04046m/s，墙侧约−0.08325/−0.07766m/s。两种步长均保留墙约束动力学差异，墙侧末速差约0.00558m/s；这不是完整G1/网格收敛证明。
- 两步长的最小节点—墙面方向净距分别约−1.424/−0.026mm，说明离散接触的局部几何误差明显依赖步长。该节点极值不是精确连续三角面穿透证明；也不能据此忽略误差。定性反弹一致不等于数值收敛，仍需网格和接触求解验证。

详见 `MINIMAL_NATIVE_RUNS.csv`、`MINIMAL_NATIVE_MATCHED_RESPONSE.png` 和每次不可覆盖的 `scene.usd`、节点历史、CSV及日志。2cm实验数次有限重复分别新增了随机生成固定、rest/activation拆分、200Hz和属性读回，均有具体诊断目的。

## 修订边界与正式采集状态

显式offset只写入新工程资产 `ENGINEERING_EXPLICIT_SURFACE_OFFSETS_V1`，没有按P/B标签采用不同参数，没有移动S4墙体，没有缩小G1碰撞体，没有关闭PhysX接触。所有新历史为 `formal_eligible=false`。

连续 `wall_gap_m` 不取整，兼容旧 `initial_gap_m`；双键冲突、NaN、负值会明确报错。37mm实际运行读回37.000010mm。2.5/3.7/5.0/5.5cm的独立USD构建读回见 `WALL_GAP_BUILD_READBACK.json`，与随机墙距泛化测试区分。当前接口只声明已验证的 +X、米制场景，未声称验证任意旋转障碍法向。

本轮不能宣布整个 Experiment A 平台已最终稳定。正式采集、训练、Calibration、Test/Confirmation继续暂停。放行前最小技术缺口是：合理显式碰撞尺度下的墙约束重复性、必要的网格/时间步敏感性、S7–S9代理的任务级通行，以及A2材料视觉定位。不是新增行政审批要求。

S7/S8/S9已实际完成5576/5616/5460步，探测和原full_return指标均通过，但不是通行验证。S7在t=0.010s、settle阶段出现12.17m/s节点峰值；即使没有触发attachment/stretch硬保护，也仍需单独数值诊断。S8/S9原设置节点峰值约4.07/4.68m/s，真实材料有效性尚未定标。它们全部保留代理身份，不冒充真实PVC、蚊帐或成熟滑轨材料。

本轮共12条有物理步的G1工程运行、56,376显式物理步；另有1条零步G1启动失败。无机器人最小场景10次、6,600显式步。合计22次实际物理运行、62,976显式推进，**不是22条有效监督episode**；reset内部步及渲染启动另外记录，不混入正式数据。

逐场景状态见 `SCENE_READINESS_MATRIX.csv`；执行和数据接口见 `EXECUTION_AND_DATA_INTERFACE_AUDIT_ZH.md`；S6时序见 `S6_RETRACT_DYNAMICS_ROOT_CAUSE_ZH.md`。最终真实运行数量、显式步数、失败和worker状态以同目录 `ENGINEERING_RUN_ACCOUNTING.json`、`FINAL_CHECKPOINT.json` 为准。
