# 方法筛选实际结果

状态：EXPLORATORY_EVALUATED。共同 cohort 有 400 条真实双手 episode；分组为 {'train': {'episodes': 115, 'configurations': 33}, 'validation': {'episodes': 62, 'configurations': 13}, 'calibration': {'episodes': 48, 'configurations': 10}, 'test': {'episodes': 175, 'configurations': 18}}。已完成 155 个方法、视图和初始化组合。原始 TP/TN/FP/FN 按每个训练初始化分别报告，未把五次训练重复计为五倍独立样本。

- M0：完成 1 个初始化；测试覆盖率均值 1.0，False-pass 1.0，False-reject 0.0，coverage-aware BA 0.5。
- M1：完成 5 个初始化；测试覆盖率均值 0.9714285714285713，False-pass 0.0，False-reject 0.014634146341463414，coverage-aware BA 0.9621951219512195。
- M2：完成 5 个初始化；测试覆盖率均值 0.9737142857142856，False-pass 0.0，False-reject 0.024390243902439025，coverage-aware BA 0.9597560975609755。
- M3：完成 5 个初始化；测试覆盖率均值 0.9714285714285713，False-pass 0.0，False-reject 0.014634146341463414，coverage-aware BA 0.9621951219512195。
- M4：完成 5 个初始化；测试覆盖率均值 0.9714285714285713，False-pass 0.0，False-reject 0.014634146341463414，coverage-aware BA 0.9621951219512195。
- M5：完成 5 个初始化；测试覆盖率均值 0.9714285714285713，False-pass 0.0，False-reject 0.00975609756097561，coverage-aware BA 0.9646341463414633。
- M6：完成 5 个初始化；测试覆盖率均值 0.9771428571428571，False-pass 0.0，False-reject 0.024390243902439025，coverage-aware BA 0.9634146341463413。

最多两个探索候选：['M1', 'M3']。候选选择仅依据 validation，按其覆盖率、BA、参数量顺序截取；并列方法为 ['M1', 'M3', 'M4']，不表示自监督或 Matched SupCon 已证明额外收益。测试中的左右结果不对称 episode 为 6；为零时不能评价左右位置选择。单手与双手消融见 SINGLE_VS_BIMANUAL_ABLATION.csv；未完成视图不能推断优势。这是探索筛选，尚未建立有统计依据的最终优胜方法；训练 seed 不代表新的物理配置。400–600 条、类别和独立配置覆盖目标仍须单独核对。

单手与时序消融的实际测试均值（仍为同一批测试 episode）：

- M1：Left only 覆盖率 0.9714；Right only 覆盖率 0.9760；Left+Right 覆盖率 0.9714；Left+Right+Body 覆盖率 0.9714；Time-order permutation 覆盖率 0.9829；
- M2：Left only 覆盖率 0.9886；Right only 覆盖率 0.9829；Left+Right 覆盖率 0.9886；Left+Right+Body 覆盖率 0.9737；Time-order permutation 覆盖率 0.9703；
- M3：Left only 覆盖率 0.9714；Right only 覆盖率 0.9703；Left+Right 覆盖率 0.9714；Left+Right+Body 覆盖率 0.9714；Time-order permutation 覆盖率 0.9714；
- M4：Left only 覆盖率 0.9714；Right only 覆盖率 0.9657；Left+Right 覆盖率 0.9714；Left+Right+Body 覆盖率 0.9714；Time-order permutation 覆盖率 0.9714；
- M5：Left only 覆盖率 0.9886；Right only 覆盖率 0.9829；Left+Right 覆盖率 0.9829；Left+Right+Body 覆盖率 0.9714；Time-order permutation 覆盖率 0.9771；
- M6：Left only 覆盖率 0.9943；Right only 覆盖率 0.9817；Left+Right 覆盖率 0.9943；Left+Right+Body 覆盖率 0.9771；Time-order permutation 覆盖率 0.9714；

打乱时间顺序后仍正确，不能证明模型依赖时序结构；单手与双手在少量对称测试配置上的接近结果，不能证明双手信息优势。配置级风险样本数及假设独立同分布时的精确二项上界见 CONFIGURATION_RISK_LIMITS.csv；零错误或退化到 [1,1] 的 bootstrap 区间不代表总体零风险。
