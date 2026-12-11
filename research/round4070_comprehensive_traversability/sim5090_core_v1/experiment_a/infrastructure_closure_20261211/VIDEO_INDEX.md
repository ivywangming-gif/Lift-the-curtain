# Experiment A 工程关闭视频索引

视频由已保存的 Native 状态与布料状态渲染，没有重新运行 PhysX、没有时间插值，也没有通行性模型控制。合集按独立 episode 拼接；各段之间不是连续任务。全部视频为 1920×1080、10fps，并完成完整解码与黑帧检查。

| 视频 | 实际内容 | 结果 | 文件校验 |
|---|---|---|---|
| [S6 显式 Offset 全程探测](videos/01_S6_explicit_offsets_coarse_full_probe.mp4) | PATCH3 的 6cm 隐藏墙、25×33 网格；前伸、HOLD、撤回及完成 | 89 帧，8.9秒，0黑帧 | SHA256 `6b8776e18740b975e0bcd4c8576c11c15684fba927711216a28aef3be37fc3c5` |
| [关闭审计多视角合集](videos/02_CLOSURE_MULTIVIEW_EVIDENCE.mp4) | 五个独立 Native episode：S6 精细网格/API16；S3 裸墙立即释放12秒稳定观察；S4 2cm粗网格立即释放；S4 2cm精细网格/API16；S7 PVC代理全身通过 | 707帧，70.7秒，0黑帧；片段间不连续 | SHA256 `dfcf85f80a740eae490527e86a206b8a63eacd0ae3ff69eea979efb464436aee` |

合集片段索引：

| 片段 | 实验及结果 | 时长 | 单段 SHA256 |
|---|---|---:|---|
| [00](videos/02_CLOSURE_MULTIVIEW_EVIDENCE_segments/00.mp4) | S6，49×65、PhysX position iterations 16；新恢复指标通过 | 5.9秒 | `9699a7a2cfb213374033f03b879e8a826e12163c9d98c704897009d30e1e451a` |
| [01](videos/02_CLOSURE_MULTIVIEW_EVIDENCE_segments/01.mp4) | S3 裸墙；立即释放、最长12秒观察后稳定完成 | 10.6秒 | `04ac31b1125a654380132193fe5a8e9f04d65ca94c1c2b8de0e988c4105b6da8` |
| [02](videos/02_CLOSURE_MULTIVIEW_EVIDENCE_segments/02.mp4) | S4 2cm墙，粗网格；新恢复指标通过，但移动代价较大 | 5.0秒 | `4aa25d403f39481d413e1d864698aaf88958ca87cba0d0928bb871501e775814` |
| [03](videos/02_CLOSURE_MULTIVIEW_EVIDENCE_segments/03.mp4) | S4 2cm墙，精细网格/API16；新最终静稳指标未通过 | 4.4秒 | `0417d30f77eca31ce5762146befc3f6545aba7f52068763f2b58a020a2b1469d` |
| [04](videos/02_CLOSURE_MULTIVIEW_EVIDENCE_segments/04.mp4) | S7 PVC条片代理；一次全身通过episode，包含3条同episode穿越记录 | 44.8秒 | `990a3775d02ec1fd5652af4263180f4e6bdfded05f9d726d20e8f66d5cae952c` |

视频源运行路径、状态文件哈希、每视角 QA 帧、源物理结果以及无时间插值声明见相邻 JSON：`01_S6_explicit_offsets_coarse_full_probe.json`、`02_CLOSURE_MULTIVIEW_EVIDENCE.json` 和 `02_CLOSURE_MULTIVIEW_EVIDENCE_segments/00.json` 至 `04.json`。原始200Hz遥测和完整恢复时间轴见忽略的 outputs 数据目录及 `RETRACT_TIMELINE.csv`。

![S6 多视角视频 QA 帧](videos/02_CLOSURE_MULTIVIEW_EVIDENCE_segments/00_qa_0026.jpg)

![S7 PVC 通过视频 QA 帧](videos/02_CLOSURE_MULTIVIEW_EVIDENCE_segments/04_qa_0106.jpg)
