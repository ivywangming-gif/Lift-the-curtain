# RGB-D单手轻拨与真实宽度：结果及限制
更新时间：2026-12-01T14:43:02.800001+00:00。本报告依据原始结果和独立离线审核生成，研究尚未整体完成。
本阶段真实运行18条、170809物理步；全身越过10条，程序通行验收9条，保守完整脱离验收2条。初值seed不冒充独立物理配置。

1. **简单IK：** 左右空场均已实际执行前伸约8–10cm、镜像横拨约10–13cm并返回。实体帘幕已出现真实形变；当前必须分别审核手部运动、布料侧移、全身越过与最终脱离，不能用前者替代后者。
2. **PPO：** 本阶段实际新增0次更新。原FALCON已能执行任务空间参考，尚不能凭这些单初值试验证明必须PPO。先比较已登记的更充分但有界工作空间参考与帘后2.2m PointGoal；若仍持续缠绕/脱离失败，应针对真实接触技能训练，而不是追加空场手速pilot。
3. **镜像：** 左右空场及1.40m膝高帘均有真实运行，不是代码镜像检查。但V42左侧目标落在6.5cm到位容差内，实际没有横移命令，不能称为主动视觉靠左。已针对侧移收紧任务到位容差并新增实际命令/位移验收；未提高或删除物理保护。每侧单初值不构成可靠成功率。
4. **视觉宽度及站位：** 使用实际RGB-D、编码器FK、IMU及足部里程计；候选为视觉合法区间中部偏侧，不贴墙。V41将共面墙前板误当帘幕，已用同障碍中心/宽度/法向一致性与投影SAM提示修复。1.20/1.40/1.55m逐条结果见表，不能泛化为全部宽度均可靠。
5. **流畅性收益：** 目前不宣称轻拨优于直接通行。同初值无拨帘对照保留，真实接触近邻时长、倾斜、墙距、越过及脱离指标分别报告。V40的静止轻拨没有实际碰到布料，不作为开帘成功；V42右拨布料最大约3cm且主要沿前向，横向不足1cm，左侧最大约13cm主要沿前向。
6. **保护问题：** 原生关节/力矩/穿透/稳定/资源及布料阈值不变。长帘V42在52.285s的底部节点929真实速度5.05412m/s触发；邻边1.16462倍、顶部漂移0.07956mm未触发。连续5ms位置差分5.05444m/s支持该瞬态并非仅速度读数异常；不能由此独断物理回弹还是数值原因。此前三条近初始化失败均原样保留，新增预启动真实录制包络检查已能在无Kit阶段拒绝旧重叠初值；使用实际空场稳定状态的新初值单独复验。
7. **全身通行：** 见逐条表。全部部件最小X越过帘面10cm、原宽度内并持续0.5s只证明越过；技术保护失败或仍贴布不能算完成可靠技能。`complete_skill_with_release`另要求末0.5s全部越过且与5cm膨胀原生包络分离。还要求拨动阶段有实际布料响应和几何交互，不能把空挥后直接通行算成轻拨技能。5cm分离是保守几何脱离指标，不是假造Native contact callback。
8. **服务：** 以下状态来自真实checkpoint和systemd查询。空闲监督服务不计作物理训练。本阶段不恢复通行监督采集、不训练R1–R3/M0–M6、不更新ONNX。

## 真实逐条结果

| 真实episode | 宽度m | 物理秒 | 全身越过 | 程序验收 | 通行及脱离 | 完整轻拨技能 | 墙距下界cm | 停止原因 |
|---|---:|---:|---|---|---|---|---:|---|
|ordinary_v40_empty_left_s7362|1.4|45.500|否|未通过/不适用|未证实|未证实|34.12|程序完成|
|ordinary_v40_empty_right_s7362|1.4|43.300|否|未通过/不适用|未证实|未证实|33.49|程序完成|
|ordinary_v40_knee_control_right_direct_s7362|1.4|14.020|否|未通过/不适用|未证实|未证实|33.49|NO_VALID_CONTROLLED_START_RGBD_MAP|
|ordinary_v40_knee_control_right_nudge_s7362|1.4|57.360|是|通过|通过|未证实|25.75|程序完成|
|ordinary_v41_knee_control_right_direct_s7362|1.4|53.620|是|通过|通过|未证实|16.12|程序完成|
|ordinary_v41_knee_rgbd_right_nudge_s7362|1.4|49.275|否|未通过/不适用|未证实|未证实|-45.90|SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP|
|ordinary_v42_knee_control_left_nudge_s7362|1.4|0.005|否|未通过/不适用|未证实|未证实|—|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|
|ordinary_v42_knee_control_right_direct_s7362|1.4|0.005|否|未通过/不适用|未证实|未证实|—|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|
|ordinary_v42_knee_control_right_nudge_s7362|1.4|0.005|否|未通过/不适用|未证实|未证实|—|OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN|
|ordinary_v42_knee_rgbd_left_nudge_s7362|1.4|67.620|是|通过|未证实|未证实|28.93|程序完成|
|ordinary_v42_knee_rgbd_right_nudge_s7362|1.4|76.560|是|通过|未证实|未证实|21.04|程序完成|
|ordinary_v42_knee_w120_rgbd_right_nudge_s7362|1.2|68.720|是|通过|未证实|未证实|10.05|程序完成|
|ordinary_v42_long_rgbd_right_nudge_s7362|1.4|52.285|是|未通过/不适用|未证实|未证实|23.32|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v43_knee_control_right_settled_nudge_s7362|1.4|56.820|是|通过|通过|通过|19.60|程序完成|
|ordinary_v43_knee_rgbd_right_direct_s7362|1.4|66.760|是|通过|通过|未证实|30.26|程序完成|
|ordinary_v43_knee_w155_rgbd_right_nudge_s7362|1.55|18.670|否|未通过/不适用|未证实|未证实|—|JOINT_VELOCITY|
|ordinary_v44_knee_rgbd_right_direct_release_s7363|1.4|90.500|是|通过|通过|未证实|21.53|程序完成|
|ordinary_v44_knee_rgbd_right_nudge_release_s7363|1.4|93.020|是|通过|通过|通过|14.57|程序完成|

## 数据与物理证据

详表：`NUDGE_SKILL_ACTUAL_RESULTS.json`，含真实手端位移、倾斜、墙接触、200Hz节点保护峰值、触发节点及原始哈希、独立接触/脱离审核路径。全部原始trial保持不变。
材料密度250kg/m³、厚度2mm即500g/m²；宽度仅构建时改变真实网格、顶部固定跨度及可碰撞侧墙位置，总质量随面积变化；两侧与下摆自由，未运行时缩放rest shape。真实布料节点不进入控制器。
200Hz近邻诊断保存的是节点到原生碰撞局部AABB距离；离线10Hz三角面到5cm膨胀几何用于保守接触/脱离辅助，均不是精确接触力事件。布料保护用原生5ms速度而非10Hz差分。

## 视频

- [已验证：16_knee_rgbd_right_single_hand_nudge_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/16_knee_rgbd_right_single_hand_nudge_multiview_audited.mp4) — `ordinary_v42_knee_rgbd_right_nudge_s7362`，765帧，76.5秒，1920×1080/10fps。
- [已验证：17_knee_rgbd_left_single_hand_nudge_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/17_knee_rgbd_left_single_hand_nudge_multiview_audited.mp4) — `ordinary_v42_knee_rgbd_left_nudge_s7362`，676帧，67.6秒，1920×1080/10fps。
- [已验证：18_long_rgbd_single_hand_nudge_diagnostic_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/18_long_rgbd_single_hand_nudge_diagnostic_multiview_audited.mp4) — `ordinary_v42_long_rgbd_right_nudge_s7362`，522帧，52.2秒，1920×1080/10fps。
- [已验证：19_narrow120_rgbd_single_hand_nudge_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/19_narrow120_rgbd_single_hand_nudge_multiview_audited.mp4) — `ordinary_v42_knee_w120_rgbd_right_nudge_s7362`，687帧，68.7秒，1920×1080/10fps。

## 实际队列与恢复
物理状态：`RUNNING`；当前：`ordinary_v44_long_rgbd_right_nudge_release_s7363`；剩余：`['ordinary_v44_long_rgbd_right_nudge_release_s7363', 'ordinary_v44_knee_w155_rgbd_right_nudge_release_s7363', 'ordinary_v45_knee_rgbd_left_active_nudge_release_s7363', 'ordinary_v45_knee_rgbd_right_active_nudge_release_s7363']`。
滚动物理服务：`active`；四视频服务：`inactive`。
滚动恢复：`systemctl --user start sim5090-ordinary-rolling.service`。只继续已登记未处置ID，不重放旧任务。
视频恢复：`systemctl --user start sim5090-nudge-videos.service`。已验证视频按SHA跳过。
报告刷新：`OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_nudge.py`。
冻结原ONNX、旧56场景、原数据、失败证据与预算事件保留。所有预算追加登记，未重置旧账本。未push。

## 同条件实际直接通行对照

以下每组仅1对，不构成统计优势。接触时长为5cm膨胀原生包络几何近邻时长，不是接触力回调。完整配置差异及初始状态数值差保存在JSON；不能仅因seed相同宣称PhysX确定性。

- `controlled_far`：同物理几何=True，同初值文件=True；轻拨/直接末尾完整脱离=True/True，几何近邻时长=15.600000000000001/13.0s，倾斜峰值=0.1285/0.1311。
- `rgbd_original_reference`：同物理几何=True，同初值文件=True；轻拨/直接末尾完整脱离=False/True，几何近邻时长=50.0/34.9s，倾斜峰值=0.1473/0.1398。
- `rgbd_larger_reference`：同物理几何=True，同初值文件=True；轻拨/直接末尾完整脱离=True/True，几何近邻时长=34.800000000000004/31.5s，倾斜峰值=0.1355/0.1926。

## 实际轻拨证据的强弱

通过完整轻拨程序和脱离审核，不等于已经形成足够横向开口；仍须看真实布料侧移及对照收益。
- `ordinary_v43_knee_control_right_settled_nudge_s7362`：拨动阶段最大节点侧向位移1.35cm，前向5.51cm；不能以手端横移代替真实开口。
- `ordinary_v44_knee_rgbd_right_nudge_release_s7363`：拨动阶段最大节点侧向位移0.92cm，前向5.44cm；不能以手端横移代替真实开口。
- `ordinary_v42_knee_control_left_nudge_s7362`：速度触发前最后一次节点到身体AABB距离≤5cm发生于0.005s；触发时最近距离0.000m，末300ms最小0.000m。该近邻指标支持释放后自由布料运动解释，但不是原生接触回调，尚不足区分真实回弹与数值振荡。
- `ordinary_v42_knee_control_right_direct_s7362`：速度触发前最后一次节点到身体AABB距离≤5cm发生于0.005s；触发时最近距离0.000m，末300ms最小0.000m。该近邻指标支持释放后自由布料运动解释，但不是原生接触回调，尚不足区分真实回弹与数值振荡。
- `ordinary_v42_knee_control_right_nudge_s7362`：速度触发前最后一次节点到身体AABB距离≤5cm发生于0.005s；触发时最近距离0.000m，末300ms最小0.000m。该近邻指标支持释放后自由布料运动解释，但不是原生接触回调，尚不足区分真实回弹与数值振荡。
- `ordinary_v42_long_rgbd_right_nudge_s7362`：速度触发前最后一次节点到身体AABB距离≤5cm发生于51.745000000000005s；触发时最近距离0.653m，末300ms最小0.168m。该近邻指标支持释放后自由布料运动解释，但不是原生接触回调，尚不足区分真实回弹与数值振荡。
- `ordinary_v43_knee_w155_rgbd_right_nudge_s7362`：18.670s，left_ankle_roll_joint原生37.4308rad/s，合同限值37.0rad/s；5ms位置差分-3.5721rad/s。保留保护停止；两种读数不同不足以独断求解器错误或严重失稳。
