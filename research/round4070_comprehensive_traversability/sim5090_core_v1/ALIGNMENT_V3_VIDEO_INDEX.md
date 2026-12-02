# 双手对齐修复：实际同步视频

全部1920×1080、原始10Hz时采样；暂停状态重放同一episode的机器人和真实布料节点。没有补帧或重新随机仿真。

修复前：[原wall6视频](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/07_repaired_wall6_probe_actual.mp4)。

|场景|真实视频|时长(s)|解码帧|黑帧|
|---|---|---:|---:|---:|
|BI_B_WALL_NOWALL|[ordinary_core_align_v3_BI_B_WALL_NOWALL_rgbd_r6_s7364](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/09_aligned_ordinary_cloth_actual.mp4)|55.1|551|0|
|BI_B_WALL_06CM|[ordinary_core_align_v3_BI_B_WALL_06CM_rgbd_r6_s7364](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/10_aligned_wall6_actual.mp4)|49.9|499|0|
|BI_C_THREE_MISSING_BOTTOM_LEFT|[ordinary_core_align_v3_BI_C_THREE_MISSING_BOTTOM_LEFT_rgbd_r6_s7364](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/videos/11_aligned_asymmetric_actual.mp4)|55.1|551|0|

主视角为全身侧面随行；辅助视角为双手/航向俯视和斜前方接触近景，并保留真实机载RGB-D。标注为NO TRAVERSABILITY MODEL。
首次布料接触无精确原生callback，视频不将越过名义平面或AABB近邻当作精确接触时刻。诊断相机不参与控制。
