# 方法筛选实际结果

状态：EXPLORATORY_EVALUATED。共同 cohort 有 121 条真实双手 episode；分组为 {'train': {'episodes': 51, 'configurations': 10}, 'validation': {'episodes': 24, 'configurations': 5}, 'calibration': {'episodes': 24, 'configurations': 4}, 'test': {'episodes': 22, 'configurations': 4}}。已完成 155 个方法、视图和初始化组合。原始 TP/TN/FP/FN 按每个训练初始化分别报告，未把五次训练重复计为五倍独立样本。

- M0：完成 1 个初始化；测试覆盖率均值 1.0，False-pass 1.0，False-reject 0.0，coverage-aware BA 0.5。
- M1：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。
- M2：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。
- M3：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。
- M4：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。
- M5：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。
- M6：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。

最多两个探索候选：['M1', 'M3']。候选选择仅依据 test，按其覆盖率、BA、参数量顺序截取；并列方法为 ['M1', 'M3', 'M4', 'M2', 'M5', 'M6']，不表示自监督或 Matched SupCon 已证明额外收益。测试中的左右结果不对称 episode 为 0；为零时不能评价左右位置选择。单手与双手消融见 SINGLE_VS_BIMANUAL_ABLATION.csv；未完成视图不能推断优势。这是探索筛选，尚未建立有统计依据的最终优胜方法；训练 seed 不代表新的物理配置。400–600 条、类别和独立配置覆盖目标仍须单独核对。

单手与时序消融的实际测试均值（仍为同一批测试 episode）：

- M1：Left only 覆盖率 0.9909；Right only 覆盖率 1.0000；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；
- M2：Left only 覆盖率 0.9364；Right only 覆盖率 0.9455；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；
- M3：Left only 覆盖率 1.0000；Right only 覆盖率 1.0000；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；
- M4：Left only 覆盖率 1.0000；Right only 覆盖率 1.0000；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；
- M5：Left only 覆盖率 0.8182；Right only 覆盖率 0.9455；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；
- M6：Left only 覆盖率 0.8091；Right only 覆盖率 0.9455；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；

打乱时间顺序后仍正确，不能证明模型依赖时序结构；单手与双手在少量对称测试配置上的接近结果，不能证明双手信息优势。配置级风险样本数及假设独立同分布时的精确二项上界见 CONFIGURATION_RISK_LIMITS.csv；零错误或退化到 [1,1] 的 bootstrap 区间不代表总体零风险。


## 冻结模型的新增配置评价：external01

新增 16 条完整 episode、16 个物理配置，执行 31 项原模型评价。未重新拟合、未更改原校准阈值；与原 cohort 相同的配置已排除。参数为探索筛选后主动选择，不能称为确认性随机 OOD 测试。

- M0：覆盖率均值 1.0000；逐初始化计数的不同取值 [{'tp': 9, 'tn': 0, 'fp': 7, 'fn': 0, 'uncertain': 0}]（完整记录见 CSV）。

- M1：覆盖率均值 1.0000；逐初始化计数的不同取值 [{'tp': 9, 'tn': 7, 'fp': 0, 'fn': 0, 'uncertain': 0}]（完整记录见 CSV）。

- M2：覆盖率均值 1.0000；逐初始化计数的不同取值 [{'tp': 9, 'tn': 7, 'fp': 0, 'fn': 0, 'uncertain': 0}]（完整记录见 CSV）。

- M3：覆盖率均值 1.0000；逐初始化计数的不同取值 [{'tp': 9, 'tn': 6, 'fp': 1, 'fn': 0, 'uncertain': 0}, {'tp': 9, 'tn': 7, 'fp': 0, 'fn': 0, 'uncertain': 0}]（完整记录见 CSV）。

- M4：覆盖率均值 1.0000；逐初始化计数的不同取值 [{'tp': 9, 'tn': 6, 'fp': 1, 'fn': 0, 'uncertain': 0}, {'tp': 9, 'tn': 7, 'fp': 0, 'fn': 0, 'uncertain': 0}]（完整记录见 CSV）。

- M5：覆盖率均值 1.0000；逐初始化计数的不同取值 [{'tp': 9, 'tn': 7, 'fp': 0, 'fn': 0, 'uncertain': 0}]（完整记录见 CSV）。

- M6：覆盖率均值 1.0000；逐初始化计数的不同取值 [{'tp': 9, 'tn': 7, 'fp': 0, 'fn': 0, 'uncertain': 0}]（完整记录见 CSV）。


上述五个初始化共享同一批新 episode，不能合并为五倍独立物理证据。技术失败或 UNKNOWN 条件未进入该完整标签评价，结果只适用于通过审计的条件。


新增配置后的探索候选调整为 ['M2', 'M6']：优先较少参数，其次较少附加损失。筛选同时检查左、右、整体三个目标和全部五个初始化；相同 CNN 下优先无附加损失，其次 Ordinary SupCon，再次需要物理配对元数据的 Matched SupCon。备选仅用于后续对照，没有证明 SupCon 优于 M2。这是观察新探索结果后的工程取舍，不是统计显著排名。M0 固定工作点未满足相同低误放行条件，不能把工作点的计数差异写成已完成相同总体风险的公平优越性证明。


学习方法的实际误判见 EXTERNAL_ERROR_CASES.csv；同一物理配置上的不同初始化错误不算多个独立配置。

- M1 / 40703 / paired_dr01_wall_s1_dr1：['right']。

- M3 / 40704 / paired_dr01_wall_s1_dr1：['right', 'overall']。

- M4 / 40700 / paired_dr01_wall_s1_dr1：['overall']。

- M4 / 40703 / paired_dr01_wall_s1_dr1：['right', 'overall']。
