# 双手信息互补性审计

400 条 cohort 中左右通行标签不相同的 episode 共 58 条；按 split：{'train': 11, 'validation': 21, 'test': 6, 'calibration': 20}。这些是同一条同步双手 probe 后的左右分支验证结果，不是独立单手 episode 拼接。原始标签来源 SHA 验证状态：`PASS`。

## 局部响应与全身通行结果

左右 FK 进展、速度及 tracking-error 通道允许呈现局部差异；但冻结 E1 的 effort deviation 由同一组 29 个全身关节 effort 与 EMPTY reference 计算，因此左右行共享 effort 信号。局部阻力不对称不能直接推出哪一侧的全身后续通行成立。标签来自 explicit-state-restored 的左右后续分支结果，不由手部推力或锚点名称赋值。

## 测试集左右位置选择

- M0: test asymmetric episodes=6, chosen-side covered=6, correct among covered=4, accuracy=0.6666666666666666
- M1: test asymmetric episodes=6, chosen-side covered=0, correct among covered=0, accuracy=None
- M2: test asymmetric episodes=6, chosen-side covered=0, correct among covered=0, accuracy=None
- M3: test asymmetric episodes=6, chosen-side covered=0, correct among covered=0, accuracy=None
- M4: test asymmetric episodes=6, chosen-side covered=0, correct among covered=0, accuracy=None
- M5: test asymmetric episodes=6, chosen-side covered=0, correct among covered=0, accuracy=None
- M6: test asymmetric episodes=6, chosen-side covered=0, correct among covered=0, accuracy=None

学习模型选择评估严格复用保存预测的左/右概率 argmax，并仅在被选侧预测 PASSABLE 时计为 covered；未覆盖不当作正确。当前测试集仅 6 条不对称配置结果，且均来自刚板家族，不能据此宣称双手融合优于单手。逐条左右 FK、tracking、effort、概率、判定与选择列在 `ASYMMETRIC_TRIAL_ANALYSIS.csv`。

下一轮最少确认条件应包含不同场景家族的左右不对称配置、镜像成对的通过/阻塞分支、同一配置多 seed，以及训练/校准之外新物理配置。至少覆盖帘幕后隐藏墙、偏置固定点和可执行侧通道；冻结比较后才采集，现有 400 条不作最终盲测。
