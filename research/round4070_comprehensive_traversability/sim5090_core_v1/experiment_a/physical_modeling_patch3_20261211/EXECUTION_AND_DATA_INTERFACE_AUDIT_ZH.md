# Experiment A 执行及数据接口审计

本轮A1工程记录与正式数据严格分开，所有新历史均 `formal_eligible=false`、不提供P/B标签；没有自动启动120→400采集、模型训练、Calibration、Test或Confirmation。保留旧56场景与冻结FALCON，R2-M结构及权重不变。

## 实际数据流

```
机载RGB-D -> 分割/深度/encoder FK自体排除 -> 可见平面地图
合法足步里程计 + IMU + 编码器 -> 站位/航向/导航反馈
当前q、dq、q_cmd、可计算电机代理、FK、IMU、动作历史
  -> CausalFeatureStream -> 版本化SensorStream -> R2-M
  -> BLOCKED/PASSABLE/预算fallback -> 停止/撤回/合法地图通行

Native root/cloth/碰撞对象/真实墙距 -> 独立记录、有效性、参考标签、事后评价
```

A1-Probe使用受控初始站位，完成探测/收手即结束，不依赖通行地图；A1-Passage仍须可见地图及合法里程计；A2另包含真实自主接近与停靠，不能因A1-Probe成功而宣称A2成功。旧S7–S9 smoke误继承`reference_pass`验收，因此账本记录`TASK_INCOMPLETE: passage`；其真实探测和full_return通过可独立使用，未篡改账本状态。新offset工程任务显式使用`core_role=probe`。

## 241维、时钟与重置

- 原生物理及合法原始采样200Hz，FALCON/动作更新50Hz，R2-M采样20Hz。重复保存控制命令不作为独立动作。
- 重新读取原S1/S6配对、原在线S6及新完整探索S1/S6，校验原始chunk SHA256；从200Hz重建的241维输入及时间戳与在线feature stream逐位一致。原三条短历史各31帧，新完整探索另含更长历史，准确帧数见JSON。
- 原在线S6保存的SensorStream适配后31×241也逐位一致；新建stream重放结果一致。修改额外privileged字段不改变模型输入。证据见 `ACTUAL_INPUT_INTERFACE_AUDIT.json`。
- `CausalFeatureStream`只接收ADVANCE/HOLD截至真实cutoff的历史；已执行/计划参考由当前状态构造，不读未来物理结果。`CoreV4OnlineRuntime`每个实例重新初始化hidden/history/origin，严格核对checkpoint、schema和源码哈希后eval。
- 实际训练入口 `sim5090_r2m_final.input_cohort()` 与在线R5 runtime均经过同一个SensorStream。未适配的241维导出虽同维，但不能混入同一正式训练数据。
- raw `effort`包含原生applied torque，供诊断；部署模型使用可计算PD effort proxy及版本化延迟/增益噪声，不冒充已经标定的真实电机力传感器。

## 实际控制旁路检查

| 路径 | 本轮实际检查 | 结论及边界 |
|---|---|---|
| FALCON observation | 关节、速度、重力、IMU角速度、上肢参考、动作及命令 | 无墙距、root位置、布料节点或标签输入 |
| CoreProbeSkills.commands/standing_commands | 受控初始站位，零base命令，有界参考/电机响应/HOLD/撤回 | 无隐藏墙距离读取；反馈可造成左右不同进度 |
| governor | encoder FK/里程计速度及tracking error/电机负载 | 不是由真实墙距驱动；新协议RETRACT不被前伸governor钉住 |
| RGB-D passage | `sim5090_ordinary_feedback`可见地图和合法里程计 | 原生侧墙碰撞只记录评价，不提供位置控制输入 |
| geometry外包络事件 | `_record_privileged_geometry_failure` | 新部署协议只append诊断，旧协议hard-stop语义保留 |
| 旧nearfield hand-speed检查 | 真实平面距离只写诊断 | 新部署协议不终止；原生关节速度/力矩限制仍有效 |
| 旧FoundationContact.commands/record | 历史程序含root真值分支 | Core的ready阶段覆写全部实际phase；Standing.record直接调FoundationSkills.record，跳过旧record分支 |
| 旧Standing.docking_commands | 历史safety-depth分支仍在源码 | 当前Core用自身phase routing，不走该分支；不宣称整个遗留代码库已清空真值 |
| root写入 | `NativeSkills.reset` | 只作初始化；没有靠回写root完成撤回或通行 |
| 原生有效性 | NaN/Inf、joint/effort、严重attachment/stretch及真实非物理穿透 | 仿真无效单独记录，不转成B标签；fall的root高度检查属于仿真有效性，不是部署传感器 |

输入重放及privileged-field mutation只证明已检验输入通道隔离，不足以单独证明所有继承状态机。上述路由检查提供当前A1/已有passage路径的额外源码依据；尚未声称对所有旧任务和所有异常分支做了完整动态非干扰证明。

## 参数、标签与兼容性

墙距、材料、碰撞offset、solver设置进入构建和独立审计，不进入模型。实际P必须来自独立统一通行证据；刚体封堵B可由独立几何及有效物理交互建立。一次控制失败、布料异常或cutoff不生成B；UNKNOWN仍UNKNOWN。

新显式offset资产与旧自动offset数据不自动兼容。导入正式cohort前必须核对实际配置/协议/hash、物理有效性、标签来源、完整cutoff、SensorStream版本及独立物理配置归属；当前新工程数据一律排除，未悄悄重置旧划分或标签。

收尾核查发现部分工程登记继承了父协议的`protocol_sha256`，而实际执行指向新不可变协议路径。旧登记不改写；`ENGINEERING_RUN_RESULTS.csv`并列保存登记哈希、实际路径文件哈希及是否一致，`RAW_EVIDENCE_HASHES.json`另保存run_config。新登记已改为对最终协议文件计算哈希。不能把错误的登记哈希当作实际运行源码或协议身份的证明。

## 资源、失败及恢复

独立工程组追加到现有版本账本，未重置旧Native计数。最小无机器人实验另有补充账本，明确与中央账本分列；不把这些运行当作免费或正式episode。原生显式步与reset内部步分开。

资源阈值保留GPU24576MiB、RSS36864MiB、可用RAM4096MiB、磁盘80GiB；单Kit采用coordinator、ordinary queue锁；新诊断渲染入口也取得相同锁。无任意总调用硬上限，无同ID反复重试。

本轮失败保留：空场错误kind导致零步None-cloth访问；已修正kind路由，未经复验的分支不声称成功。最小诊断早期有参数路径和StageLogger调用错误，后续修复后才重新登记新ID；误用`--run`及协议identity冲突发生在Kit启动之前。`SUPPLEMENTAL_ENGINEERING_LEDGER.json`和原始日志保留证据，不把准备失败计作物理验证。

代码可恢复入口：

```bash
cd /home/ivy/curtein/round4070-g-5090
/home/ivy/miniconda3/bin/conda run --no-capture-output -n falcon_isaaclab \
  python scripts/round4070_g/audit_sim5090_expa_physical_modeling_patch3.py
```

这是只读证据重算命令，不恢复物理队列。工程组完成后再次执行相同组不会重跑已完成ID；新物理敏感性实验须有新ID及实际变更记录。最终worker、GPU及任务状态见 `FINAL_CHECKPOINT.json`。本轮结束不自动启动正式研究队列。

续跑入口现复用已有工程登记并校验其manifest及任务身份，不再先重复追加预算再遇到不可变登记冲突。旧账本保持原样。启动失败另见`SUPPLEMENTAL_ENGINEERING_LEDGER.json`，渲染尝试另见`RENDER_EXECUTION_LEDGER.json`，二者都不计入有物理步的运行数量。

已对完成的`offsets_full`组实际调用续跑入口，同时令`queue.register/run_queue`一旦被调用便抛错。入口正常返回，中央checkpoint内容和原登记字节不变，Native累计仍1514，未启动物理任务。此检查验证已完成组的恢复行为，不增加物理验证数量。
