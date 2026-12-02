# 斜前方接触、连续侧拨及保持姿态：实际结果
更新时间UTC：2026-12-01T19:25:22.172517+00:00。实际28条、300605步；当前FINITE_QUEUE_ENDED / None。
原始FALCON、弯肘初姿、500g/m²材料与真实侧墙、物理保护保持不变。旧25条及原56场景保留。

评价将手端运动、真实布料侧移、固定身体通道的覆盖变化、全身越过、最终脱离及脱离后布料异常分别记录。通道采用原生布料三角面在YZ平面的ALL-X并集，2cm分辨率及一格膨胀，单纯前推不能获得开口奖励。该指标只用于评价，不给部署控制器。

|实际episode|动作|侧移cm|前推cm|拨动期通道净空改善|全身越过|程序无保护完成|停止原因|
|---|---|---:|---:|---:|---|---|---|
|ordinary_v47_knee_control_left_diagonal_s7370|diagonal / PPO_ckpt=None|2.10|5.85|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v47_knee_control_right_diagonal_s7370|diagonal / PPO_ckpt=None|3.81|15.08|0.000|False|False|SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP|
|ordinary_v47_knee_control_right_direct_s7370|direct / PPO_ckpt=None|0.00|0.00|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v47_knee_control_right_old_s7370|old / PPO_ckpt=None|4.35|13.24|0.000|True|True|None|
|ordinary_v47_knee_w155_control_left_diagonal_s7370|diagonal / PPO_ckpt=None|2.30|5.94|0.000|True|True|None|
|ordinary_v47_knee_w155_control_right_diagonal_s7370|diagonal / PPO_ckpt=None|2.77|12.95|0.000|True|True|None|
|ordinary_v48_ppo_b01_train_left_w140_s7385|diagonal / PPO_ckpt=0|2.37|5.67|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v48_ppo_b01_train_left_w155_s7387|diagonal / PPO_ckpt=0|2.15|6.62|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v48_ppo_b01_train_right_w140_s7384|diagonal / PPO_ckpt=0|4.20|13.94|0.000|False|False|SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP|
|ordinary_v48_ppo_b01_train_right_w155_s7386|diagonal / PPO_ckpt=0|2.92|11.86|0.000|False|True|None|
|ordinary_v48_ppo_b02_train_left_w140_s7389|diagonal / PPO_ckpt=1|2.46|5.04|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v48_ppo_b02_train_right_w140_s7388|diagonal / PPO_ckpt=1|4.98|15.76|0.000|False|False|SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP|
|ordinary_v49_ppo_b02_train_left_w140_s7389|diagonal / PPO_ckpt=1|2.50|5.06|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v49_ppo_b02_train_left_w155_s7391|diagonal / PPO_ckpt=1|2.19|6.30|0.000|True|True|None|
|ordinary_v49_ppo_b02_train_right_w140_s7388|diagonal / PPO_ckpt=1|4.28|14.74|0.000|False|False|SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP|
|ordinary_v49_ppo_b02_train_right_w155_s7390|diagonal / PPO_ckpt=1|2.81|12.48|0.000|False|True|None|
|ordinary_v49_ppo_b03_train_left_w140_s7393|diagonal / PPO_ckpt=2|2.18|6.14|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v49_ppo_b03_train_left_w155_s7395|diagonal / PPO_ckpt=2|2.40|5.44|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v49_ppo_b03_train_right_w140_s7392|diagonal / PPO_ckpt=2|2.50|9.67|0.000|False|True|None|
|ordinary_v49_ppo_b03_train_right_w155_s7394|diagonal / PPO_ckpt=2|3.17|13.59|0.000|False|False|SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP|
|ordinary_v49_ppo_b04_train_left_w140_s7397|diagonal / PPO_ckpt=3|2.14|6.27|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v49_ppo_b04_train_left_w155_s7399|diagonal / PPO_ckpt=3|2.25|6.38|0.000|True|True|None|
|ordinary_v49_ppo_b04_train_right_w140_s7396|diagonal / PPO_ckpt=3|3.76|13.93|0.000|False|False|SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP|
|ordinary_v49_ppo_b04_train_right_w155_s7398|diagonal / PPO_ckpt=3|2.98|13.65|0.000|False|False|SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP|
|ordinary_v49_ppo_b05_eval_base_left_w145_s7401|diagonal / PPO_ckpt=None|2.48|5.81|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v49_ppo_b05_eval_base_right_w145_s7400|diagonal / PPO_ckpt=None|2.84|11.64|0.000|False|False|SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP|
|ordinary_v49_ppo_b05_eval_left_w145_s7401|diagonal / PPO_ckpt=4|2.51|5.81|0.000|True|False|CLOTH_ATTACHMENT_STRETCH_OR_SPEED|
|ordinary_v49_ppo_b05_eval_right_w145_s7400|diagonal / PPO_ckpt=4|2.90|12.31|0.000|False|False|SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP|

剩余已登记任务：[]
任务参考PPO真实状态：BOUNDED_TRAINING_AND_EVALUATION_ENDED；已保存更新4，完整接触轨迹级transition数16。不是原FALCON PPO优化器恢复，底层ONNX冻结；四次小批更新属于可行性试验，不代表技能已学会。
恢复物理队列：`systemctl --user start sim5090-ordinary-rolling.service`（V48未启动任务已隔离，仅执行新登记ID）。恢复任务参考训练：`OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/train_sim5090_diagonal_residual.py --resume`。后台runner只执行已实现任务，不会自动编写技能或把结束队列当作研究完成。
原生碰撞体与真实布料三角面逐个保存帧进行5mm穿透审核；10Hz离散清除不等于连续时间保证。训练不奖励已确认穿透或保守包络下未能验证的通过。
本表程序完成不能替代独立脱离审核；局部布料侧移不能替代通道开口；未形成开口时不会宣称有效拨帘。
