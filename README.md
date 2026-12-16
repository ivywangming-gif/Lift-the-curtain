# Continuous DR 开发数据 08

仅供 `DEVELOPMENT_ONLY`。整家族划分，同一家族内所有材质、墙距、通行参考与探测都不可跨用途拆分。禁止并入独立 Calibration、Test 或 Confirmation。没有冻结的新候选、H 控制或正式测试结果。Candidate C 与旧 V2 只作旁路，实际控制为 G 和原有保护。

运行 `python verify.py` 校验清单、标签来源、实际时钟和因果对齐。需要 Python 3.10+ 与 NumPy。`index.json` 的 `episodes` 只收录完整且独立核验的探测，`attempts` 包括参考和失败。注册文件列出全部预分配任务，未完成的条目没有观测或标签。ZIP 内保存原始生产路径时只按末级文件名查找，绝对路径不是依赖。

## 流与预处理

1. `legal/index.json` 和 `legal/chunk_*.npz` 是连续的 200 Hz 本体流。按 index 顺序读取，步 t 从 1 开始，物理时间 t/200 秒。只在 `phase == ADVANCE` 使用有效前缀。`q_cmd` 按 `joint_names` 排列，代表刚刚作用于本步的关节目标。`upper_ref` 按 `actions.npz` 内 `arm_names` 排列。仅使用到当步的记录，不将片段长度、文件名、末帧标记、候选路线或下一个命令作为特征。
2. 如果有 `observed.npz`，按相同步号替换 ADVANCE 内同名字段后再重建模型流。它是实际观测噪声支路。原始本体与保护未受此支路污染。不要叠加第二次噪声。用连续的 q、qdot、effort、gravity、imu_ang_vel、fk 以及原始合法里程计，不得使用仿真真值。
3. `actions.npz` 对齐 ADVANCE 每一物理步。`applied_update_step = 4 * floor((t-1)/4)`，50 Hz 参考保持四步。`upper_rate_rad_s` 是当前和上一已执行参考之差除以 0.02，`progress_delta` 同理取差。`arm_cmd` 是实际关节目标，`tracking_error_rad` 使用当时的测量 q。`depth_mm` 为 A2 冻结平面、合法姿态补偿和实测 FK 投影。前伸起点的一拍保持与整个执行器链路持续延迟应分开解释。
4. `features.npz` 包含旧 Candidate C 的 241 维在线特征、20 Hz 采样步 `steps` 和 200 Hz `[step,L,R]` 深度。用 `steps` 索引动作，保留每条的采样相位。速度由不加倾角补偿的里程计系 FK 在 t 与 max(t-4,起步) 的差除以 0.020。倾角补偿只用于空间资格。`contract.json` 为原始旁路合同。新研究可显式另建动作支路，不覆盖本版特征。`plane.json` 仅含冻结时可见的平面估计和时戳。
5. **禁止将 `offline/`、文件或家族身份、参数、标签、模型后验、接触、未来事件和真值用于模型输入**。`offline/` 内保留参数、保护、真实响应和时间线。G 的撤回写入在 cutoff 控制边界，第一受影响步为 cutoff+1。旁路决策、假设调度、保护接管和实际主动停止必须分开计数。`audit.json` 的 G 是原有空间基准判据。C 输出均无控制权。

## 独立标签

P 要求同一物理配置及初态的独立参考直接全身穿越原开口并稳定停止，`offline/witness/` 提供原始证据。B 要求保存的 USD 固定碰撞体完整封闭开口，且以初始网格逐点复核斜墙局部间隙。`offline/verified.json` 含实际间隙范围、两手事件、首次 85 mm 资格对应的真实深度和停止位置。B 侧出现物理证据与 B 标签是不同问题。无独立证明或运行失败的历史不进入监督包。没有手动修补标签。
