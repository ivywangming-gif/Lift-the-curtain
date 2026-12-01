# 普通帘幕执行器：本轮真实结果
更新时间：2026-12-01T09:20:50.058847+00:00。研究尚未完成；实际通过与探测分别验收。

本表和五个视频均采用冻结原始 FALCON，无通行性判断模型、无正式监督标签。V33之后另开一个有界上肢残差训练验证，未替换原执行器，实际状态见下方。旧56场景、R1–R3/M0–M6和失败记录未改写。

## 实际运行

| Episode | 状态/停止原因 | 左/右探测深度cm | 完整回位 | 全身通过 |
|---|---|---|---|---|
| ordinary_v28_long_timed005_s7341 | COMPLETED | [9.74, 11.63] | True | False |
| ordinary_v28_short_timed005_s7341 | COMPLETED | [10.03, 11.31] | True | False |
| ordinary_v28_short_direct_pass_s7360 | HAND_SURFACE_NEARFIELD_SPEED_LIMIT | [] | False | False |
| ordinary_v28_long_direct_pass_s7360 | HAND_SURFACE_NEARFIELD_SPEED_LIMIT | [] | False | False |
| ordinary_v28_rgbd_right_then_short_pass_s7356 | JOINT_VELOCITY | [] | False | False |
| ordinary_v28_rgbd_long_timed005_s7351 | COMPLETED | [7.45, 9.84] | True | False |
| ordinary_v28_rgbd_short_timed005_s7351 | COMPLETED | [5.93, 10.2] | True | False |
| ordinary_v30_rgbd_long_plus02_s7351 | VISION_REACQUISITION_LIMIT_NO_BLIND_FORWARD | [] | False | False |
| ordinary_v30_rgbd_short_plus02_s7351 | COMPLETED | [8.57, 13.86] | True | False |
| ordinary_v30_empty_protective_gait_s7361 | HAND_SURFACE_NEARFIELD_SPEED_LIMIT | [] | False | False |
| ordinary_v30_short_protective_pass_s7361 | DEPENDENCY_NOT_ACCEPTED | [] | False | False |
| ordinary_v30_long_protective_pass_s7361 | DEPENDENCY_NOT_ACCEPTED | [] | False | False |
| ordinary_v30_rgbd_right_short_guarded_pass_s7356 | DEPENDENCY_NOT_ACCEPTED | [] | False | False |
| ordinary_v32_rgbd_long_fresh_plus02_s7351 | COMPLETED | [8.98, 12.19] | True | False |
| ordinary_v32_rgbd_short_fresh_plus02_s7351 | COMPLETED | [4.29, 13.33] | True | False |
| ordinary_v33_empty_far_start_s7362 | HAND_SURFACE_NEARFIELD_SPEED_LIMIT | [] | False | False |
| ordinary_v33_short_far_start_pass_s7362 | DEPENDENCY_NOT_ACCEPTED | [] | False | False |
| ordinary_v33_long_far_start_pass_s7362 | DEPENDENCY_NOT_ACCEPTED | [] | False | False |
| ordinary_v33_rgbd_right_short_guarded_pass_s7356 | DEPENDENCY_NOT_ACCEPTED | [] | False | False |

## 对负责人11项问题的回答

1. **自主停靠的工作空间**：新版V32长帘完成RGB-D接近、停稳、8.98/12.19cm探测及完整收回，无物理保护。V30短帘8.57/13.86cm并完整收回。但V32短帘复验只有4.29/13.33cm，虽然完整收回仍未通过双手探测门禁。因此已证明部分自主停靠可恢复接近受控站位的工作空间，尚未证明稳健重复。V22未完成参考，不能据此认定工作空间下降。
2. **靠近是否改善**：视觉身体目标0.39→0.37m即向前2cm后，短帘实际完整探测由5.93/10.20cm变为8.57/13.86cm，并完成收手；这是单初值证据，不能宣称所有条件均改善。首个长帘+2cm运行因视觉重获取次数耗尽而终止，不能据此评价长帘深度。V32保持目标和路径、增加一次真实传感器重采集并保存视觉时效拒绝原因，结果见表。未执行+4cm，不宣称改善。受控初始化的10Hz保守非手部间隙下界约15.2cm、膝盖约19.5cm，不是制动过程认证。
3. **V22截断原因**：72.715s右手表面速度0.202824m/s触发原绝对X保护，参考alpha约0.347、最后governor为0；惯性、Actor残差与全身运动仍存在。相同alpha0.347时受控/自主tracking RMS为0.0554/0.0892rad，Actor RMS为0.500/0.982，不能把两条不同动力状态的终点直接比较。前42s后退包含初始参考切换后的平衡漂移、原地步态及重复视觉朝向调整；原命令并无主动负X后退。本轮取消接近前重复定向步骤，保留失视觉制动。
4. **速度来源和阶段**：0.20m/s X及0.50m/s总速是本项目近场门禁，掌心版本可追溯07e63d4，原生表面版本ebdbe79；不是硬件末端认证值。实际电机速度读回另见native_motor_limit_readback.json，当前原生求解器速度设置为合同的0.9倍。FALCON官方0.2m/s属于下肢非零采样命令边界，不能套用手臂。V2历史试验对相对身体X绝对值限速；V3采用一致root_link_state_w，仅在明确行走阶段对额外向前分量应用0.20，允许向后让位。绝对总速0.50及关节、力矩、碰撞、布料、稳定性保护保留；静止探测仍用旧绝对限制。这是版本化的软件仿真验证，不能外推真实机器人安全。
5. **参考速度**：0.05m/s沿同一空间路径名义单程6.61s，长/短帘实际前伸约6.60s，均完整返回。它是已经验证可用的候选，不是尚未测试的0.03/0.08m/s之间的统计最优。当前路径计量中的0.12m姿态权重不是13.88cm原生手部完整半径的保守上界；真实表面运动仍单独检查，不能把参考速度当实际表面速度认证。
6. **长短帘探测**：新版受控长帘9.74/11.63cm、短帘10.03/11.31cm，均通过探测及完整收手门禁。每种本轮只有一个初值复验，不能夸大为所有配置稳定。自主长帘8.98/12.19cm；短帘8.57/13.86cm后复验4.29/13.33cm。短帘两次探测前yaw约2.78°/8.49°，左手初始间隙14.35→18.67cm，身体前后位置相近；这支持朝向/姿态重复性影响左侧可用空间，尚未单因素证明原因。短帘真实裁短为1.25m，下摆0.77m、顶部2.02m，宽1.2m不变；面密度0.5kg/m²不变，名义总质量1.2→0.75kg，保留材料、附件和碰撞。受控初始化不冒充自主接近。
7. **直接通过**：新版短/长帘均在27.375s触发相同右手表面保护，没有全身通过。两者相同失败且指端仍未越过帘面，不支持归因为长帘阻力或缠腿。故障时root角速度约[-0.117,1.047,0.645]rad/s；右手相对身体X分量约0.441m/s，绝对手速约0.249m/s。正常步态与当前保护姿态/朝向修正仍有冲突，需要匹配空场与姿态转换验证，不能继续原样刷通行次数。
8. **RGB-D靠右后通行**：已有V25两次短距离右向校正成功并保持原证据。新版V28实际执行8个右向修正命令、视觉误差约2.46cm后停稳，随后进入保护手姿切换；43.72s右踝滚转速度38.54rad/s超过原37rad/s门禁，停止于normal_pass_prepare，尚未向前通过。不是初始化伪装横移，也不是全流程成功。
9. **PPO必要性**：探测已有成功证据，不追加探测PPO。V33在正确root-link测量、正常0.22m/s及现有胸前参考下仍因表面总速0.506/0.565m/s停止；额外向前分量小，主要是侧向运动叠加。已登记一个不同目标的16更新上肢残差验证：冻结原下肢Actor、使用实际总表面速度及额外前向运动代价、保持0.22m/s和原门禁，不训练0.16m/s、不引入新架构。单环境避开旧并行提前结束子步的时间对齐疑点。先做三个原策略对照，再训练，再用相同/独立初值及0.97质量条件独立评价。实际训练与改善以如下真实结果为准，未因reward或checkpoint数量晋升。既往V1/V3、192及V2checkpoint28不恢复。
10. **五个视频**：见下方真实文件和证据。07采用V32长帘、08采用通过探测及回位门禁的V30短帘，均是真实RGB-D接近/收回。V32短帘未通过仍保留在数据表，不用它替换成功复验。09/10/11采用对应实际执行episode，失败完整保留，不用其他episode补成成功。源状态/布料同步10Hz，输出1920×1080/10fps，不插帧；本体原始200Hz。07最初由v5实际渲染并完成校验，v6收紧08的选源条件并复用既有五次渲染预算，不重复收费或重渲染07。
11. **当前队列**：见服务/待执行表。有限批次结束不是研究完成；只读监督不替代真实worker。所有新任务按原账本追加，固定32调用和旧视频8条限制不适用于本轮明确授权。

## 视频和可复现证据

- [07_long_curtain_probe_return_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/07_long_curtain_probe_return_multiview.mp4) — `ordinary_v32_rgbd_long_fresh_plus02_s7351`：已验证，563帧，56.3s，黑帧0；停止原因：无技术停止
- [08_short_curtain_probe_return_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/08_short_curtain_probe_return_multiview.mp4) — `ordinary_v30_rgbd_short_plus02_s7351`：已验证，560帧，56.0s，黑帧0；停止原因：无技术停止
- [09_short_curtain_direct_traversal_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/09_short_curtain_direct_traversal_multiview.mp4) — `ordinary_v28_short_direct_pass_s7360`：已验证，273帧，27.3s，黑帧0；停止原因：HAND_SURFACE_NEARFIELD_SPEED_LIMIT
- [10_long_curtain_direct_traversal_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/10_long_curtain_direct_traversal_multiview.mp4) — `ordinary_v28_long_direct_pass_s7360`：已验证，273帧，27.3s，黑帧0；停止原因：HAND_SURFACE_NEARFIELD_SPEED_LIMIT
- [11_rgbd_right_reposition_traversal_multiview.mp4](/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/11_rgbd_right_reposition_traversal_multiview.mp4) — `ordinary_v28_rgbd_right_then_short_pass_s7356`：已验证，437帧，43.7s，黑帧0；停止原因：JOINT_VELOCITY

V30修订说明：固定原始空间路径及0.05m/s参考，仅改变2cm视觉目标。独立通行使用已有40cm胸前参考并先验空场。保护V3使用一致的root_link_state_w，允许手臂向后柔顺让位；0.20m/s限制额外向前分量，0.50m/s仍限制绝对表面总速，站立原绝对保护和原生关节/力矩/碰撞/稳定性保护继续保留。V28的混合CoM/原点分解仅为旧守门逻辑的近似诊断，不作精确物理贡献认证。

V30空场保护姿态在normal_pass_tap、身体前进命令发出前触发表面保护，因此其三个依赖通行任务未启动、不计物理调用。已实现V33：将受控起点离帘面由0.65m改为1.10m，使原地步态转换发生在近场区域外；速度、关节、碰撞和表面保护不变。视频完成后按同一账本追加空场验证，只有空场实际通过才启动长/短帘和靠右通行。未运行任务不算结果，不能假设后台会自动修复未实现代码。

V33已实际进入normal_pass_advance，在27.605s因绝对表面总速保护停止；左/右峰值0.506/0.565m/s。根状态侧向速度约-0.180m/s，故障见证手部速度主要朝负Y；没有布料，不能归因于帘幕阻力或缠腿。依赖的三个任务未启动。后续训练是独立的单环境空场能力验证，不宣称已经解决接触式全身通过。

## 有界上肢残差验证的真实状态

任务：`gait_v4_upper_norm_pilot16_s7364`；worker：`2517013`；状态：`RUNNING_REAL_GAIT_TRAINING`；实际训练更新：11；实际训练transition：2816。尚未替换冻结原FALCON。

| 实际任务 | 状态 | 已完成训练更新 |
|---|---|---|
| gait_v4_original_matched_s7362 | TECHNICAL_STOP | 0 |
| gait_v4_original_unseen_seed_s7365 | TECHNICAL_STOP | 0 |
| gait_v4_original_unseen_mass_s7366 | TECHNICAL_STOP | 0 |
| gait_v4_upper_norm_pilot16_s7364 | RUNNING | 11 |
| gait_v4_pilot16_matched_s7362 | NOT_YET_RUN | 0 |
| gait_v4_pilot16_unseen_seed_s7365 | NOT_YET_RUN | 0 |
| gait_v4_pilot16_unseen_mass_s7366 | NOT_YET_RUN | 0 |

普通帘幕队列当前worker任务：`None`；当前物理步：0。该有限批次已处置；实际训练worker及独立评价队列见上节。
普通帘幕队列待执行：`[]`。

```json
{
  "sim5090-ordinary-rolling.service": {
    "MainPID": "2506139",
    "ActiveState": "active",
    "SubState": "running"
  },
  "sim5090-ordinary-video-delivery.service": {
    "MainPID": "0",
    "ActiveState": "inactive",
    "SubState": "dead"
  },
  "sim5090-ordinary-supervision.service": {
    "MainPID": "2300085",
    "ActiveState": "active",
    "SubState": "running"
  },
  "sim5090-normal-gait-training.service": {
    "MainPID": "2513044",
    "ActiveState": "active",
    "SubState": "running"
  }
}
```

200Hz同前缀/同参考进度审计：[CONTROLLED_VS_RGBD_V22_PREFIX_AUDIT.json](CONTROLLED_VS_RGBD_V22_PREFIX_AUDIT.json)。
新运行逐阶段速度、故障样本及源SHA：[ORDINARY_V28_ACTUAL_EVIDENCE.json](ORDINARY_V28_ACTUAL_EVIDENCE.json)。
实际队列续跑：`systemctl --user start sim5090-ordinary-rolling.service`。视频恢复：`systemctl --user start sim5090-ordinary-video-delivery.service`（已校验文件跳过，未验证文件保留，不覆盖）。视频服务在真实物理批次边界串行渲染，结束后登记已实现的V33并恢复物理服务。
独立训练/评价服务：`systemctl --user status sim5090-normal-gait-training.service`；未启动时执行`systemctl --user start sim5090-normal-gait-training.service`。真实训练断点保存在`outputs/round4070_comprehensive_traversability/sim5090_skills_v1/normal_gait_queue/gait_v4_upper_norm_pilot16_s7364/latest.json`。若中断，原run不会自动覆盖；使用其真实checkpoint、剩余更新与新任务ID登记续训，恢复模型/优化器/RNG，物理场景从新episode初始化，不声称恢复PhysX中间状态。

官方依据：[FALCON命令采样](https://github.com/LeCAR-Lab/FALCON/blob/main/humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma.py)，[MoveIt时间参数化](https://moveit.picknik.ai/humble/doc/examples/time_parameterization/time_parameterization_tutorial.html)，[Ruckig](https://docs.ruckig.com/)，[Modern Robotics移动操作运动学](https://modernrobotics.northwestern.edu/nu-gm-book-resource/13-5-mobile-manipulation/)。本实现沿现有路径进行平滑时间参数化，没有安装Ruckig或复制其他控制架构。

原始FALCON ONNX SHA256：`8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0`。未push。
