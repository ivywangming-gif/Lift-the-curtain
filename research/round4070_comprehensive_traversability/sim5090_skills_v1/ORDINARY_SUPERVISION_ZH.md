# 普通帘幕基础技能持续监督

负责人2026-12-01要求持续组织监督。当前独立服务已实际运行：

- 执行：`sim5090-ordinary-skills-night.service`，显式V10队列。
- 监督：`sim5090-ordinary-supervision.service`，每30秒检查执行器/worker PID、心跳、真实物理步和已完成结果SHA256，并保存事件记录。进程/哈希异常明确列为待处理，不能用心跳替代物理进展。
- [实时监督状态](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ORDINARY_SUPERVISION_STATUS_ZH.md)、[机器状态](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ORDINARY_SUPERVISION_STATUS.json)、[事件记录](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_supervision_events.jsonl)。状态随运行更新，本文为实现和预算说明。

V9已结束25次真实物理调用。普通布料探测有三次验收记录（原长帘两次、短帘一次；初值重复不算独立物理配置），仍有初值失败；RGB-D有效停靠/靠侧/全身通过均未验证成功。已知普通帘幕不转换为正式通行监督标签。

V7空场也在推进起步约0.1秒触发手部表面总速度保护。V8长帘推进同样触发；其中最新事件左手表面总速0.503m/s，X速0.098m/s，主要是横向运动。另一个站立探测失败初值右手表面X速0.202m/s、总速0.331m/s，包含手腕旋转和身体俯仰。两者分开处理，不能把共同失败归因于布料缠绕或直接宣称需要PPO。

V10新增4项有界复验：两初值的全手部表面速度参考调节；更弯肘保护姿态下的空场推进；仅在空场及探测通过后测试普通长帘推进。全表面估计只用固定机器人模型、编码器FK、IMU和合法里程计，原生速度及场景真值仅作独立保护/评价。估计可能低估瞬态，不能替代原物理保护。离线旧失败回放见ORDINARY_SURFACE_ESTIMATE_AUDIT.json，不声称反事实闭环已经成功。

四项新任务登记时：25已用物理＋4待运行＋1已有渲染＝30≤32，不增加调用额度；仍有2次未分配能力。原15:02香港时间窗口、旧账本、旧56份修改和全部失败证据保留。PPO本轮仍0，剩余54更新没有自动启动。

监督服务不会自动追加任务、预算、代码或PPO。单任务技术失败由执行器记录并隔离，合法独立任务继续。队列结束会自动刷新实际报告，明确研究仍未完成。真实问题由本轮诊断和新版本修复后复验，不能无限重跑同一失败配置。

```bash
systemctl --user status sim5090-ordinary-skills-night.service sim5090-ordinary-supervision.service --no-pager
```

[实际结果报告](ORDINARY_CURTAIN_SKILLS_RESULTS_ZH.md)；[视频索引](ORDINARY_CURTAIN_VIDEO_INDEX.md)。最多8条视频，当前6条；不为每次诊断额外生成MP4。

## V10实际复验（12月1日12:39）

- 初值7340：11200步，左右深度9.89/11.87cm、完整返回，无保护事件。但调节器scale始终1.0，不能据此宣称调节器有收益。
- 初值7341：21.97秒在右手表面X速度0.20056m/s时触发原保护；旧V8该初值在22.71秒触发0.20227m/s。新版本最后合法估计仅约0.0785m/s、scale约0.736，仍低估瞬态。站立接触的鲁棒性未解决，不继续原样重复这一失败分支。
- 新版弯肘空场起步继续独立验证；只有空场安全执行和长帘探测对应验收成立，才执行已登记的长帘起步任务。尚不能宣称PPO必要或通行成功。

逐项真实数值见ORDINARY_SUPERVISED_FAILURE_ANALYSIS.json；实时运行状态见上方监督链接。技术失败保留原始200Hz反馈，不转换为BLOCKED或监督标签。
