**Experiment A R4：实际视频索引（2026-12-06）**

| 视频 | 内容 | 时长/帧数 | 证据含义 |
| --- | --- | --- | --- |
| [05_r4_latest_pvc_actual_success.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/videos/05_r4_latest_pvc_actual_success.mp4) | PVC 实际完整通行 | 64.1 s / 641 帧 | 独立参考 P；无通行性模型，不是 A2 提前 P。 |
| [06_r4_tcn_wall6_actual_early_stop.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/videos/06_r4_tcn_wall6_actual_early_stop.mp4) | 6 cm 墙：TCN 提前 B、停止和撤回 | 11.4 s / 114 帧 | A1；1.40 s 决定，t=24.955 s 实测停止。 |
| [07_r4_tcn_free_actual_pass.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/videos/07_r4_tcn_free_actual_pass.mp4) | 自由帘：TCN 预算末端 P 和实际通行 | 41.3 s / 413 帧 | A1；5.675 s 决定，不是提前放行。 |
| [08_r4_barewall_return_actual_U.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/videos/08_r4_barewall_return_actual_U.mp4) | 裸墙：实际回位不通过 | 12.4 s / 124 帧 | 真实 U/失败证据，不算有效 B 参考。 |
| [09_r4_wall2_actual_protection_failure.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/videos/09_r4_wall2_actual_protection_failure.mp4) | 2 cm 墙：实际保护终止 | 4.9 s / 49 帧 | 真实物理失败，不算成功识别 B。 |

五条均为 1920×1080、原始10 Hz采样；完整解码通过。真实已记录机器人/布料状态回放，不是新的物理重跑。RGB-D子窗按保存帧自身时间标注，可能与当前回放主画面时间不同。05为无模型参考；06/07为A1真实在线trace；08/09为真实失败。没有A2提前PASS视频。

详见同目录 EXPA_R4_DETAILED_REPORT_2026-12-06_ZH.md 与 JSON 快照。
