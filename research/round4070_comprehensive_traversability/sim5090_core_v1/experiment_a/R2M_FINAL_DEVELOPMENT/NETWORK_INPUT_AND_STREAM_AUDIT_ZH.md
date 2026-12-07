R2-M 实际结构及部署输入审计

本轮保持既有网络，195,457参数，241通道，20Hz，最多127帧。共享左右臂GRU 109→64，Body-Action GRU 153→64，L/R/Body拼接192→128→ReLU。StageMemory为2头因果注意力，条件为49维当前已知100/250/500ms动作计划、阶段及保留的候选指令；当前没有响应预测或R3。共享臂输入109维=45臂+61动作+dt/valid/side，身体输入153维=90身体+61动作+dt/valid；dt固定0.05s，stream有效mask为1，side为−1/+1，不是未来长度信号。通道镜像符号逐项保存在JSON中。名义90s缓存受本协议6.3s历史上限约束。分类为128→1 sigmoid，损失是合法固定因果前缀及末帧BCE。

输入逐通道名称、组别和实际Isaac关节顺序保存在NETWORK_INPUT_AND_STREAM_AUDIT.json。q用rad，qdot用rad/s；q_cmd为实际下发PD目标，tracking=q_cmd−q。FK来自编码器及固定URDF；手部世界位移由足部/IMU里程计构造，绝非native根位置。IMU角速度是机体系rad/s，gravity为机体系单位重力；高度是踝FK估计，不是真值骨盆高度。动作和当前已知计划可用，RGB-D、布料节点、障碍内部状态和停止原因不进入分类。

本轮特征版本将effort定义为clip(Kp*(q_cmd−q)−Kd*qdot,±电机限幅)命令代理，加声明的估计误差；原始PhysX applied_torque仍完整保留用于审计。不能把它称为外部接触力或真机测得的关节力矩。Unitree官方MotorState具有q/dq/tau_est，但tau_est与PhysX applied_torque的等价性未经硬件标定，因此本轮避免直接混同：https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/idl/hg/MotorState_.hpp 。真实部署仍需DDS关节映射、时间同步及驱动器参数验收。

新版输入真实施加固定偏置、0.10s时间常数的AR误差及0–10ms观测延迟。原始200Hz记录不变，q与同测量时间的q_cmd成对使用，FK从扰动后的q重算。范围均为仿真假设。真实记录逐帧复算与导出逐位相同，230个通道实际改变。缺失、非有限、时间跳步或超过50ms过期输入抛出技术故障，不能生成PASSABLE。

本次五初始化均验证流式/离线一致、未来扰动不改变前缀、episode重置及padding前缀不泄漏。Train 49条参与梯度；Validation 32条只评价和早停；重新计算的Train-only归一化与五份checkpoint逐位相同。没有用Test/Confirmation调参。独立模型计算延迟并不等于整个Kit控制周期，后者以真实在线trace报告。
