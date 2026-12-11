# Experiment A 定向收敛视频索引

本目录的视频均由已保存的 Native 状态和布料状态渲染，没有重新执行 PhysX、没有时间插值、没有通行性模型控制。视频用于工程诊断，不能替代原始遥测。

| 视频 | 来源与内容 | 校验 |
|---|---|---|
| [S4_MATCHED_A_R1.mp4](videos/S4_MATCHED_A_R1.mp4) | A_S4：2 cm 帘幕加隐藏刚板；包含 settle、extend、retract、final_settle 四个阶段；来源为真实完成的 Native episode | 1920×1080，10 fps，185 帧，18.5 s，0 黑帧；SHA256 `44791e368f560a5d141938a4e4ba82d23955e3fa8a56f1907aeaae01563957ba` |
| [关闭审计多视角合集](../infrastructure_closure_20261211/videos/02_CLOSURE_MULTIVIEW_EVIDENCE.mp4) | S6、S3、S4 粗/细网格和 S7 的历史真实运行片段 | 1920×1080，707 帧，70.7 s，0 黑帧；SHA256 `dfcf85f80a740eae490527e86a206b8a63eacd0ae3ff69eea979efb464436aee` |
| [S6 显式 Offset 探测](../infrastructure_closure_20261211/videos/01_S6_explicit_offsets_coarse_full_probe.mp4) | 6 cm 隐藏墙的历史显式 Offset 探测、保持和撤回 | 1920×1080，89 帧，8.9 s，0 黑帧；SHA256 `6b8776e18740b975e0bcd4c8576c11c15684fba927711216a28aef3be37fc3c5` |

新 A/B/C 对照的 B、C 运行没有重复渲染 MP4；它们的完整原始轨迹在 `S4_MATCHED_ABC_RESULTS.csv` 及 CSV 中的 `trace` 路径。统一曲线见 [S4_MATCHED_ABC_RECOVERY.png](FIGURES/S4_MATCHED_ABC_RECOVERY.png)，50 Hz 派生时间轴见 [S4_MATCHED_ABC_TIMELINE.csv](S4_MATCHED_ABC_TIMELINE.csv)。

`S4_MATCHED_A_R1.json` 已验证：`temporal_interpolation=false`、`actual_physics_reexecuted=false`、`black_frames=0`、`no_traversability_model=true`。
