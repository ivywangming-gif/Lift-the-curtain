# 普通帘幕技能视频索引

[打开代表视频06](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/06_ordinary_curtain_original_falcon_return.mp4)（1920×1080，10 fps，36.1秒，361个实际时间戳帧）。当前代表视频共6/8，不另为每次诊断生成MP4。

来源为单个真实episode `ordinary_v3_long_probe_s7300`，原始机器人和布料状态同时间戳记录。Native Kit暂停回放保存的机器人及布料节点，未重新执行随机物理；未时间插帧。已解码核验完整帧数、时长、零黑帧，并人工检查全身和手部视野。

展示范围为受控初始站位后的双手前伸、布料形变及完整返回。视频标注原始FALCON、NO TRAVERSABILITY MODEL、PARTIAL WORKFLOW。它不包含自主RGB-D停靠、靠侧或全身通行，不把不同episode拼接成完整成功。

此视频episode左右最大初始帘平面后深度为8.39/10.26cm，左侧未达到本轮约10cm探测验收。之后 `ordinary_v5_long_bent_governed_s7320` 已实际达到9.95/11.77cm并完整返回，但不是此MP4来源；两者不得混用。原长帘与腰部短帘亦不混用。

MP4 SHA256：`b5f70ad693fcb8c3d68b14f71e3430ce70ce782f818faf9aeeeaed02eba5dc61`。

[视频原始证据](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/06_ordinary_curtain_original_falcon_return.json)；[本轮实际结果](ORDINARY_CURTAIN_SKILLS_RESULTS_ZH.md)。原视频05及全部旧失败记录保留。
