# 方法筛选实际结果

状态：EXPLORATORY_EVALUATED。共同 cohort 有 121 条真实双手 episode；分组为 {'train': {'episodes': 51, 'configurations': 10}, 'validation': {'episodes': 24, 'configurations': 5}, 'calibration': {'episodes': 24, 'configurations': 4}, 'test': {'episodes': 22, 'configurations': 4}}。已完成 155 个方法、视图和初始化组合。原始 TP/TN/FP/FN 按每个训练初始化分别报告，未把五次训练重复计为五倍独立样本。

- M0：完成 1 个初始化；测试覆盖率均值 1.0，False-pass 1.0，False-reject 0.0，coverage-aware BA 0.5。
- M1：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。
- M2：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。
- M3：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。
- M4：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。
- M5：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。
- M6：完成 5 个初始化；测试覆盖率均值 1.0，False-pass 0.0，False-reject 0.0，coverage-aware BA 1.0。

最多两个探索候选：['M1', 'M3']。主视图指标并列的方法为 ['M1', 'M3', 'M4', 'M2', 'M5', 'M6']；候选列表按预设覆盖率、BA、参数量顺序截取，不表示自监督或 Matched SupCon 已证明额外收益。测试中的左右结果不对称 episode 为 0；为零时不能评价左右位置选择。单手与双手消融见 SINGLE_VS_BIMANUAL_ABLATION.csv；未完成视图不能推断优势。这是探索筛选，尚未建立有统计依据的最终优胜方法；训练 seed 不代表新的物理配置。400–600 条、类别和独立配置覆盖目标仍须单独核对。

单手与时序消融的实际测试均值（仍为同一批测试 episode）：

- M1：Left only 覆盖率 0.9909；Right only 覆盖率 1.0000；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；
- M2：Left only 覆盖率 0.9364；Right only 覆盖率 0.9455；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；
- M3：Left only 覆盖率 1.0000；Right only 覆盖率 1.0000；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；
- M4：Left only 覆盖率 1.0000；Right only 覆盖率 1.0000；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；
- M5：Left only 覆盖率 0.8182；Right only 覆盖率 0.9455；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；
- M6：Left only 覆盖率 0.8091；Right only 覆盖率 0.9455；Left+Right 覆盖率 1.0000；Left+Right+Body 覆盖率 1.0000；Time-order permutation 覆盖率 1.0000；

打乱时间顺序后仍正确，不能证明模型依赖时序结构；单手与双手在少量对称测试配置上的接近结果，不能证明双手信息优势。配置级风险样本数及假设独立同分布时的精确二项上界见 CONFIGURATION_RISK_LIMITS.csv；零错误或退化到 [1,1] 的 bootstrap 区间不代表总体零风险。
