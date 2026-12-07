# Experiment A R5：最终配对核查与 R2-M 工程选型（2026-12-07）

本报告读取 R5 append-only catalog、reference evidence、在线 trace、原始 result、200 Hz 合法遥测索引和 native visual readback。它保留技术失败，不把失败改成 B 标签；Test/Confirmation 尚未作为最终独立证据打开。

当前实际执行模型行：109；严格共同有效配对：53。共同配对按 split + physical_config_id 对齐，参考标签必须来自同一 reference evidence。

## 配对结果

- ALL: 配对 53；TCN balanced task success=0.875; R2-M=0.9461382113821137；R2-M−TCN=0.018867924528301886；R2-M family bootstrap CI=[-0.023255813953488413, 0.1875]
  P/B task success: TCN 1.0/0.75；R2-M 0.975609756097561/0.9166666666666666。False-pass: TCN 0.16666666666666666；R2-M 0.0。
- validation: 配对 20；TCN balanced task success=1.0; R2-M=1.0；R2-M−TCN=0.0；R2-M family bootstrap CI=[0.0, 0.0]
  P/B task success: TCN 1.0/1.0；R2-M 1.0/1.0。False-pass: TCN 0.0；R2-M 0.0。
- calibration: 配对 10；TCN balanced task success=0.75; R2-M=0.9375；R2-M−TCN=0.0；R2-M family bootstrap CI=[-0.1428571428571428, 0.5]
  P/B task success: TCN 1.0/0.5；R2-M 0.875/1.0。False-pass: TCN 0.5；R2-M 0.0。
- train: 配对 23；TCN balanced task success=0.8333333333333333; R2-M=0.9166666666666667；R2-M−TCN=0.043478260869565216；R2-M family bootstrap CI=[0.0, 0.2142857142857143]
  P/B task success: TCN 1.0/0.6666666666666666；R2-M 1.0/0.8333333333333334。False-pass: TCN 0.16666666666666666；R2-M 0.0。

## 失败归因

当前已执行模型行的归因计数：{'SUCCESS': 101, 'PHYSICS_INVALID': 2, 'RETRACT_FAILURE': 3, 'RGBD_APPROACH_FAILURE': 3}。具体行见 `EXPA_R5_FAILURE_ATTRIBUTION_2026-12-07.csv`；`ACTUAL_PENETRATION` 和 `SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP` 保持 PHYSICS_INVALID，未转成 B。

## Domain Randomization 实际证据

外层物理参数来自每个执行任务的 R5 design/scene config；视觉参数另由 r5_native_visual_readback.json 读取。报告将它们标为已执行 authored/readback 证据，无法把 simulation assumptions 解释成硬件噪声验证。具体字段见 `EXPA_R5_DR_AUDIT_2026-12-07.csv`。

## 当前选型状态

R2-M 已登记为当前工程主方法；该登记不等于最终独立验证通过。

## 尚未完成

- Test/Confirmation 尚未打开，因此没有最终独立确认、风险低于 5% 的认证或论文级最终方法结论。
- 需要在 R2-M-only 扩展后，用新的独立物理配置完成重新校准、Test 和 Confirmation；原 TCN/R2-M checkpoint 与历史保持不变。
