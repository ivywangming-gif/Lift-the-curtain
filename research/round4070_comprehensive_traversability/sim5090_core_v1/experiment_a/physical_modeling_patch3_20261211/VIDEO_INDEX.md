# Native 物理证据视频

新视频从同一episode保存的机器人及布料实际状态重放，10Hz真实时间采样、无插帧、无重新随机仿真。
固定侧视显示全身与双足，俯视观察两手；RGB-D小窗保留其实际时间戳，不冒充当前帧。
原在线视频仍为 DEVELOPMENT_ONLINE_UNCALIBRATED；无模型工程视频不能解释为模型判断。

碰撞诊断旧视频使用已保存原生几何及其保守包络；rubber-hand外包络不是精确cooked面，不作为新增部署观测。

- [S6_EXPLICIT_OFFSETS_FULL_PROBE_14_22s.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/PHYSICAL_MODELING_INFRA_PATCH3_20261211/videos/S6_EXPLICIT_OFFSETS_FULL_PROBE_14_22s.mp4)：1920×1080，81帧，8.100000s；完整解码通过。
- [S6_EXPLICIT_OFFSETS_FULL_PROBE_14_22s_V2.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/PHYSICAL_MODELING_INFRA_PATCH3_20261211/videos/S6_EXPLICIT_OFFSETS_FULL_PROBE_14_22s_V2.mp4)：1920×1080，81帧，8.100000s；完整解码通过。
- [S6_EXPLICIT_OFFSETS_FULL_PROBE_14_22s_V3.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/PHYSICAL_MODELING_INFRA_PATCH3_20261211/videos/S6_EXPLICIT_OFFSETS_FULL_PROBE_14_22s_V3.mp4)：1920×1080，81帧，8.100000s；完整解码通过。
- [S6_NATIVE_FIXED_DYNAMICS_14_19s.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/PHYSICAL_MODELING_INFRA_PATCH3_20261211/videos/S6_NATIVE_FIXED_DYNAMICS_14_19s.mp4)：1920×1080，51帧，5.100000s；完整解码通过。
- [S6_NATIVE_FIXED_DYNAMICS_14_19s_V3.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/PHYSICAL_MODELING_INFRA_PATCH3_20261211/videos/S6_NATIVE_FIXED_DYNAMICS_14_19s_V3.mp4)：1920×1080，51帧，5.100000s；完整解码通过。
- [S6_NATIVE_FIXED_DYNAMICS_14_19s_V4.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/PHYSICAL_MODELING_INFRA_PATCH3_20261211/videos/S6_NATIVE_FIXED_DYNAMICS_14_19s_V4.mp4)：1920×1080，51帧，5.100000s；完整解码通过。
- [S1_R2M_PATCH2_PASSAGE.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/R2M_DEPLOYMENT_CONSISTENT_PATCH2_20261210/videos/S1_R2M_PATCH2_PASSAGE.mp4)：1920×1080，515帧，51.500000s；完整解码通过。
- [S2_R2M_PATCH2_PASSAGE.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/R2M_DEPLOYMENT_CONSISTENT_PATCH2_20261210/videos/S2_R2M_PATCH2_PASSAGE.mp4)：1920×1080，490帧，49.000000s；完整解码通过。
- [HIDDEN_WALL6_ACTUAL_GEOMETRY_1080p.mp4](/home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/GEOMETRY_AUDIT_V2/HIDDEN_WALL6_ACTUAL_GEOMETRY_1080p.mp4)：1920×1080，90帧，9.000000s；完整解码通过。

旧在线S6首次重放的手部近景被侧墙遮挡，保留文件但不将其当作合格近景；该视频V2构建诊断失败，V3为修复后可用的近景版本。
新完整探索S6的首版协议文字显示错误，V2改为实际新工程协议及真实full_return/motion_quality结果。最后清理重复视角标题，生成旧在线S6的V4和新完整探索S6的V3，优先查看这两个版本。标题修订逐帧保持时序，没有额外Kit或物理启动；原版均保留。
不同episode各自独立展示，不拼接为一次成功。旧S1/S2通行仅证明旧物理版本的工程能力，不替代新offset版本复验。
