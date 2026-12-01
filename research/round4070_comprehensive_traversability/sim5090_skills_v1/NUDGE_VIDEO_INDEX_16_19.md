# 单手轻拨四条真实视频16–19
状态时间：2026-12-01T14:19:13.827504+00:00。保留旧12–15。真实同episode机器人与布料同步记录，10Hz保持10fps，不补帧，不拼接其他episode。视频显示NO TRAVERSABILITY MODEL及事后真实结果。

- [已验证：16_knee_rgbd_right_single_hand_nudge_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/16_knee_rgbd_right_single_hand_nudge_multiview_audited.mp4) — `ordinary_v42_knee_rgbd_right_nudge_s7362`，765帧，76.5秒，1920×1080/10fps。
- [已验证：17_knee_rgbd_left_single_hand_nudge_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/17_knee_rgbd_left_single_hand_nudge_multiview_audited.mp4) — `ordinary_v42_knee_rgbd_left_nudge_s7362`，676帧，67.6秒，1920×1080/10fps。
- [已验证：18_long_rgbd_single_hand_nudge_diagnostic_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/18_long_rgbd_single_hand_nudge_diagnostic_multiview_audited.mp4) — `ordinary_v42_long_rgbd_right_nudge_s7362`，522帧，52.2秒，1920×1080/10fps。
- [已验证：19_narrow120_rgbd_single_hand_nudge_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/19_narrow120_rgbd_single_hand_nudge_multiview_audited.mp4) — `ordinary_v42_knee_w120_rgbd_right_nudge_s7362`，687帧，68.7秒，1920×1080/10fps。

来源是保存USD、实际39部件状态、真实布料节点历史及机载RGB-D。相机为暂停Native Kit重新渲染，非新的随机物理试验；布料轨迹没有重建或生成。操作目标只在实际规划之后显示，全部是保存控制目标。
视频16/17/19均为全身越过但末尾布料未完全脱离的诊断记录；17还存在没有主动横移的限制。18明确显示布料速度保护失败。审计版视频底部有对应结果条，原始渲染文件和旧12–15保持不变。

