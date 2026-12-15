# Linux 旁路集成与最小物理复核

[唯一接口](R2M_90MM_DECISION_CONTRACT_V1.json) · [算法结论](R2M_90MM_FINAL_INNOVATION_RESULTS_ZH.md) · [200 Hz 入口](mm_native.py)

冻结算法摘要 `5de0b1f615e8fb334b925cef04e1ae83b17febaa17719d0bcf38a05e805cf881`。合同去除自身摘要字段后对规范 JSON 求 SHA256。模型、源码、FK、规则及版本在摘要范围内。文件本身的哈希另见清单。

- 唯一候选 C 为 `mm90/tuned.pt`，SHA256 `d169c297ee2d257c6f5da201af6cd68f81883601cc4c329927e724e907258524`。
- 原始基线 `training/r2m_dev.pt`，SHA256 `405040fb4a48f1c541671f89ef4341a5ea415e6a9f11eb55802813d0527e138d`。不要覆盖原模型或在线 V2。
- `mm90/aligned` 是 20 ms 速度差分的统一对照，`mm90` 顶层实验表为旧 5 ms 差分，`pilot` 与 `single_step` 为两版失败或中间结果。所有推理均为 20 Hz。训练的特征分布偏移必须在新历史上核查。

## 复现与检查

请使用单独目录和隔离的 Python 3.11 CPU 进程，避免把同名模块注入正在运行的 Kit。环境为 numpy 1.26.0、scipy 1.15.3、torch 2.7.0，画图需 matplotlib。Git 分支继承原始分卷，包含数据和权重。

```bash
git clone --single-branch -b codex/windows-r2m-final-90mm https://github.com/ivywangming-gif/Lift-the-curtain.git r2m90
cd r2m90
sha256sum -c R2M_90MM_SHA256SUMS
python -E mm_verify.py
# 首次离线复核才需要解包到新 data 目录
python -I r2m_cpu.py unpack
python -I r2m_cpu.py verify
```

完整复跑使用新目录，避免重写交付结果。`mm_check.py` 读取固定合同验证已冻结权重，不用重新训练的文件替换交付权重。

```bash
python -E mm_audit.py repeat90
python -E mm_train.py repeat90
python -E mm_eval.py repeat90
python -E mm_select.py repeat90
python -E mm_stress.py repeat90
python -E mm_noise.py repeat90
python -E mm_charts.py repeat90
python -E mm_aligned.py repeat90
python -E mm_depth.py repeat90
python -E mm_check.py
```

## Native 侧调用

1. 首先核对合同内的关节名称及顺序、手部固定点、FK 资产、姿态矩阵方向和 200 Hz 步号。每个独立 ADVANCE 新建实例。传入**探测前**获取的机器人估计平面点和单位法向，坐标均为与 own_pose 同一固定里程计系。法向从机器人指向帘后。运动估计与历史前向约定一致，不能把动态布面更新为新原点。
2. `error_bound_mm` 为本次可核查的综合误差上界，覆盖两手位置、平面、方向及变换。缺失、未标定或大于 15 mm 不得冒填上限。先采集标定旁路日志，记技术不可用。禁止把固定站姿的 38/43 mm 间隙或 341.895 mm 测试平面带入真实任务。
3. 90 mm 目标由 Linux 的上层探测请求给出，分开记录名义目标、实际参考深度、q_cmd 深度、当前 FK 深度。保留速度、负载、撤回、停稳与安全约束。无可用目标接口时先做只读观察，不把原长轨迹宣称为新控制协议。
4. 使用 AS-EXECUTED 的 200 Hz 输入，包含真实关节目标、effort、本体姿态、两手 FK、当前 upper_ref 和当时已知计划。完整键名见合同。第一帧为第一条 ADVANCE，不传未来帧、保护日程、状态机倒计时、轨迹长度、墙距、地图标签或仿真真值。每 10 步自动产生一次模型结果。

```python
import torch
from mm_native import Observer
torch.set_num_threads(1)
agent = Observer(visible_point_in_odom, forward_normal_in_odom, verified_error_mm)
for row in legal_advance_rows:
    out = agent.observe(row, protection=guard_is_active_now())
    if out is None:
        continue
    log_tick(out)
    if "label" in out:
        break
else:
    # 仅适用于已确认的有效安全终止。数据意外中断必须记技术失败。
    out = agent.finish(actual_terminal_step, actual_terminal_cause)
log_first_result(out)
```

`None` 或没有 label 表示内部继续。有效终局仅 PASSABLE 或 BLOCKED。`finish` 的合法原因有 GUARD、TARGET、BUDGET、SAFE_END。观察断帧、无效姿态、协议不符等抛出异常，整条记技术异常并丢弃实例。首帧前就被保护打断无有效历史。独立保护永远先处理，同步保护结束时调用 `finish(step,"GUARD")`，不能把回退算作主动控制。

当前 `authority=False`，请求仅写日志。将来独立闭环验证时，主动首判请求 STOP_ADVANCE_AND_RETRACT。下一可用控制 tick 前再次检查独立保护，超过 4 个物理步作废，绝不能在保护后补算。PASSABLE 也须先卸载、完成恢复，之后交原有任务流程。实测日志应含推理输入步、推理完成墙钟、首判、请求、控制接收与应用、双手停止前移、保护和真实撤回步号，分别记录左右手深度。只有及时应用和实际运动证据才支持主动早停结论。

## 最小补充实验建议

Windows 已在交接边界停止。本轮没有向 5090 启动任务。

- 先取得停靠后真实估计平面、法向、置信范围、采样时间、坐标变换与独立标定参考。验证误差预算和两手原点，特别检查右手、较深停靠及非零航向。独立几何只供离线核对。
- 建议最小诊断批为 2 个全新开发家族，每家族普通与重帘各含无墙及 20/40/60 mm 同外层匹配，共 16 条。两个家族选择不同的合法停靠偏差或材料参数，包含较晚发生阻挡的条件。不是统计验收规模。若已有合规新流先复用。禁止消费正式封存家族。
- 优先核查重帘 P、浅墙时序、60 mm 与标定偏差组合，检查到位后仍可能遇阻的误放风险。如果仍没有接近到位带的 B，明确风险未覆盖。不得增加控制力、改变保护或故意强行到位。
- 先旁路再独立验证闭环。无可信平面或窗口不足时，先报告原因。正式准确率、连续距离泛化和安全性依然需要独立设计与更多物理家族。
