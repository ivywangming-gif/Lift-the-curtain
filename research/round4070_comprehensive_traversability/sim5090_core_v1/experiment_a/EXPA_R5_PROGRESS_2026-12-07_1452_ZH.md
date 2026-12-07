截至 **2026-12-07 14:53:51 HKT**，Experiment A R5 **尚未结束**，后台仍在执行。

当前 coordinator 为 `538797`，worker 为 `1440131`，任务为 `expa_r5_validation_S9_Causal_TCN_93f6a81f17bdeadfc317`，S9 Validation 的 Causal-TCN；最新心跳已有 **8400** 个原生物理步。该任务已从0步继续推进，当前不是零步熔断。

本轮累计已处置 **184 项任务、2,164,064 个原生物理步**：完成 156 项，任务未完成 19 项，物理保护停止 9 项。

独立参考共有 **81 条**：44 P、20 B、17 U。U 没有被转成监督标签。

两模型在线运行按实际已执行分母统计如下：

| 方法 | 已执行有效运行 | P任务成功率 | B任务成功率 | 平衡任务成功率 | False-pass | 主动正确B比例 |
|---|---:|---:|---:|---:|---:|---:|
| Causal-TCN | 53 | 0.974 | 0.643 | 0.809 | 0.143 | 0.714 |
| R2-M | 50 | 0.974 | 0.917 | 0.945 | 0.000 | 1.000 |

这只是 Train/Validation/Calibration 的开发性进度：Causal-TCN实际有效运行 53 条，R2-M 50 条；共同完成的物理配置为 50 个，其中 Validation 17 个、Calibration 10 个。Test 和 Confirmation 尚未打开，尚未生成 `METHOD_SELECTION.json` 或 `FINAL_SELECTION.json`，因此没有最终主方法。

当前局部熔断包括2/4/6cm墙的保护或回位问题、PVC的视觉/路段问题、部分网状/视觉对齐问题。局部熔断不停止其他场景，但这些分支尚未修复前，九类场景的共同最终比较无法完成。

Isaac 日志仍有环境网格和机器人视觉USD引用警告，但当前worker持续产生物理步，没有证据表明发生全局资源停止。

最新视频仍在 [VIDEO_INDEX.md](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/VIDEO_INDEX.md)；视频主要是独立参考回放，不能当作两模型在线对照视频。
