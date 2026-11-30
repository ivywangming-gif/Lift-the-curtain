# 本轮站立探测实际视频

[打开1080p多视角MP4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/05_standing_repair_hiddenwalls_multiview.mp4)

59.2秒，1920×1080，真实10Hz，592帧逐帧解码通过，黑帧0。SHA256：`4284ccc03ad5f00db08efd89f67c2dbb9f11c3d261a75b555cef97759b0b15b1`。

代表视频05/8。8个不同的真实episode片段，主画面侧面全身，辅助斜前全身与手部近景。布料与机器人取自同一物理时间戳；无插帧、无新增随机仿真、无通行模型。POST-RUN OUTCOME是事后结果，不能理解成机器人当时的判断。

|合集区间(s)|实际episode|原始时间(s)|解释|
|---|---|---|---|
|0.0–5.1|standing_v64_E1_native_tip_empty|12.00–17.00|Aligned initial native tips; original FALCON, actual empty calibration|
|5.1–18.8|standing_v67_nowall_bounded|20.00–33.60|New bounded ordinary curtain; inspect actual result and motion|
|18.8–21.5|standing_v65_wall02|14.00–16.60|2cm wall; actual protected/truncated matched history, not BLOCKED supervision|
|21.5–25.6|standing_v65_wall04|14.00–18.00|4cm wall; actual protected/truncated matched history, not BLOCKED supervision|
|25.6–31.0|standing_v65_wall06|14.00–19.30|6cm wall; actual protected/truncated matched history, not BLOCKED supervision|
|31.0–37.7|standing_v65_wall08|14.00–20.60|8cm wall; actual protected/truncated matched history, not BLOCKED supervision|
|37.7–41.1|standing_v70_wall02_bias|14.00–17.30|2cm wall corrected retreat test; compare actual result|
|41.1–59.2|standing_v69_rgbd_brake_margin|14.00–32.00|Live onboard RGBD approach and brake; truth only in offline evaluation|

普通帘幕和隐藏墙部分含保护前的截断数据，不是安全撤回或BLOCKED监督证明。RGB-D片段展示真实接近与制动过程，停稳/前伸后仍有间隙，未认证轻触。各段不是连续的同一条端到端运行。

[逐段哈希和解码证据](STANDING_REPAIR_VIDEO_INDEX.json)；[完整物理结果](STANDING_REPAIR_RESULTS_ZH.md)。
