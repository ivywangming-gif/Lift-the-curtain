# Experiment A R4 真实视频

均已校验 SHA256，并用 ffprobe 完整解码计帧；1920×1080，原始 10 fps，无补帧。机器人与柔性体取自同一次实际物理运行的保存状态。离线渲染不计作新的物理实验或新的控制结果。机载 RGB-D 小窗保留真实采集时刻，可能为较早的诊断帧。

|视频|真实内容|时长 / 解码帧数|结果|
|---|---|---:|---|
|[05 PVC 最新独立成功](../../../../outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/videos/05_r4_latest_pvc_actual_success.mp4)|受控初始站位，探测、撤回、原生 PVC 条片动态与全身直接通行；NO TRAVERSABILITY MODEL|64.1 s / 641|独立 P 参考；三个原生视角无黑帧|
|[06 冻结 Causal-TCN，6 cm 墙](../../../../outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/videos/06_r4_tcn_wall6_actual_early_stop.mp4)|实际在线概率、checkpoint、1.40 s 提前 B、停止及撤回|11.4 s / 114|COMPLETED；无黑帧；开发证据|
|[07 冻结 Causal-TCN，普通帘](../../../../outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/videos/07_r4_tcn_free_actual_pass.mp4)|5.675 s 预算末端 P、撤回及直接通行|41.3 s / 413|COMPLETED；无黑帧；不是提前 P|

每个 MP4 旁的同名 JSON 保存帧检验、视频哈希、原始来源及 QA 截图。06/07 的预测只从各自 `online_decision_trace.json` 读取，按视频时刻选择此前最近的一次合法在线更新。没有分别重跑同一控制轨迹伪造不同算法动作。

05 属参数化 PVC 代理，没有真实材料标定声明；保留原始初始化节点速度提示及结构保护证据。06 的成功 B 及撤回不证明双手已直接接触 6 cm 刚板，机制限制详见 `EXPA_R4_CONTINUATION_RESULTS_ZH.md`。

裸墙 U、2 cm 保护失败、新模型其余共同面板和 A2 首次提前 P 的视频按实际结果继续补齐；当前没有虚构这些未完成影片。后台 `render_requested_evidence` 只在单 Kit 空闲边界渲染。
