Core V4 冻结模型首次Validation结果

当前为1个外层物理家族、P/B各1/1个物理配置、3条历史。P的配对reference/probe是同一配置，不能算两个独立配置。55个冻结checkpoint只做CPU推理；未重训、未重估归一化、未调阈值，未读取Test/Calibration/Confirmation历史。

| 方法 | 初始化 | 末次TP/TN/FP/FN（每初始化） | 平均末次log-loss |
|---|---:|---|---:|
| MLP-S | 5 | 2/1/0/0 | 0.040765 |
| MLP-H | 5 | 2/1/0/0 | 0.000041 |
| Causal-TCN | 5 | 2/1/0/0 | 0.008235 |
| R1 | 5 | 2/1/0/0 | 0.011064 |
| R2-M | 5 | 2/1/0/0 | 0.000531 |
| R2-P | 5 | 2/1/0/0 | 0.009730 |
| R2 | 5 | 2/1/0/0 | 0.000526 |
| R1_LEFT_ONLY | 5 | 2/1/0/0 | 0.009033 |
| R1_RIGHT_ONLY | 5 | 2/1/0/0 | 0.010830 |
| R1_BOTH_CONCAT | 5 | 2/1/0/0 | 0.030949 |
| R1_BOTH_NO_BODY | 5 | 2/1/0/0 | 0.007415 |

所有方法末次判断均正确，包括单帧MLP和单手消融。因此当前证据不能证明完整时序、选择性记忆、响应预测或双手融合有独立收益。不能据此给出最终方法排名。

部分B早期前缀概率大于0.5；这是一条B历史上的多个时间点，不是多个独立错误试验。阈值0.5只作诊断，全部输出仍为UNCERTIFIED。尚不具备5%风险认证或在线提前放行条件。

单手消融仍保留共同身体和双侧已执行/计划动作；图中阴影仅为五初始化范围，不是配置级置信区间。独立配置不足，CI未估计。

冻结If–else及历史规则分别保存候选判断及CONTINUE/UNCERTIFIED语义，不把规则候选覆盖率当成认证导航覆盖率：

- E1，窗口0.0s：{'labeled_histories': 3, 'candidate_covered': 3, 'candidate_coverage': 1.0, 'candidate_confusion_on_covered_only': {'TP': 2, 'TN': 0, 'FP': 1, 'FN': 0}, 'certified_coverage': 0.0}。

- E2，窗口0.1s：{'labeled_histories': 3, 'candidate_covered': 3, 'candidate_coverage': 1.0, 'candidate_confusion_on_covered_only': {'TP': 2, 'TN': 0, 'FP': 1, 'FN': 0}, 'certified_coverage': 0.0}。

- E2，窗口0.3s：{'labeled_histories': 3, 'candidate_covered': 3, 'candidate_coverage': 1.0, 'candidate_confusion_on_covered_only': {'TP': 2, 'TN': 0, 'FP': 1, 'FN': 0}, 'certified_coverage': 0.0}。

- E2，窗口0.5s：{'labeled_histories': 3, 'candidate_covered': 3, 'candidate_coverage': 1.0, 'candidate_confusion_on_covered_only': {'TP': 2, 'TN': 0, 'FP': 1, 'FN': 0}, 'certified_coverage': 0.0}。

原始冻结评估：`/home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/frozen_validation/8bb7c7edabe57a7ae11dd7f8e765dff7fd6419aa17b97efa88173d14596264ca_da36d3ffb3de1a653610533cd9ef30267547fb9ac160c6a6b9f0e1d92c134bd7/results.json`。

[保存的概率曲线](CORE_V4_FIGURES/VALIDATION_PREFIX_PROBABILITIES.png)；[逐方法数据](CORE_V4_FROZEN_VALIDATION_METHODS.csv)。
