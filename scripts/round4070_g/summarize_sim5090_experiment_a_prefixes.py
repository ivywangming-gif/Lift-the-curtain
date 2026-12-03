"""Describe actual common-history predictions with explicit class/config support."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_sim5090_experiment_a import R,csvout


def main():
    source=R/'SHARED_HISTORY_FROZEN_PREFIX_PREDICTIONS.csv'
    if not source.exists():return
    rows=list(csv.DictReader(source.open()));groups=defaultdict(list)
    for row in rows:
        point='FULL_AVAILABLE'if row['is_full_available_history']=='True'else row['prefix_s']
        groups[(row['method'],point)].append(row)
    summaries=[]
    for(method,point),rr in groups.items():
        labelled=[r for r in rr if r['label']in('0','1')]
        nP=sum(r['label']=='1'for r in labelled);nB=sum(r['label']=='0'for r in labelled)
        tp=sum(r['label']=='1'and r['diagnostic_prediction_0p5']=='1'for r in labelled)
        tn=sum(r['label']=='0'and r['diagnostic_prediction_0p5']=='0'for r in labelled)
        summaries.append(dict(method=method,prefix=point,checkpoint_evaluations=len(rr),
            unique_episodes=len({r['episode_id']for r in rr}),independent_configs=len({r['physical_config_id']for r in rr}),
            independent_families=len({r['physical_family']for r in rr}),training_seeds=len({r['seed']for r in rr}),
            P_configs=len({r['physical_config_id']for r in rr if r['label']=='1'}),
            B_configs=len({r['physical_config_id']for r in rr if r['label']=='0'}),
            diagnostic_accuracy=(tp+tn)/len(labelled)if labelled else None,
            diagnostic_P_recall=tp/nP if nP else None,diagnostic_B_recall=tn/nB if nB else None,
            balanced_accuracy=(tp/nP+tn/nB)/2 if nP and nB else None,
            threshold=.5,threshold_is_not_online_stop_rule=True,physical_robot_control=False,
            scope='OFFLINE_DEVELOPMENT_PROTOCOL_TRANSFER_NO_CALIBRATION_TEST_CONFIRMATION',
            ci95=None,ci_status='DESCRIPTIVE_ONLY_INSUFFICIENT_INDEPENDENT_P_B_FAMILIES'))
    csvout(R/'SHARED_HISTORY_PREFIX_METRICS.csv',summaries)
    figures=R/'FIGURES';figures.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,5))
    for method in sorted({r['method']for r in summaries}):
        rr=sorted((r for r in summaries if r['method']==method and r['prefix']!='FULL_AVAILABLE'),key=lambda r:float(r['prefix']))
        ax.plot([float(r['prefix'])for r in rr],[r['diagnostic_accuracy']for r in rr],label=method,marker='.',alpha=.8)
    counts={r['physical_config_id']:r['label']for r in rows}
    ax.set(title=f"Shared real histories: {sum(v=='1'for v in counts.values())} P / {sum(v=='0'for v in counts.values())} B configs; descriptive protocol transfer only",
           xlabel='Available legal probe history (s)',ylabel='Diagnostic accuracy at p=0.5 (no online control)',ylim=(-.03,1.03))
    ax.grid(alpha=.25);ax.legend(ncol=3,fontsize=7);fig.tight_layout();fig.savefig(figures/'SHARED_HISTORY_ACCURACY_TIME.png',dpi=160);plt.close(fig)
    nP=sum(v=='1'for v in counts.values());nB=sum(v=='0'for v in counts.values())
    (R/'SHARED_HISTORY_PREFIX_RESULTS_ZH.md').write_text(
        f'# 共同真实历史前缀结果\n\n当前独立物理配置 P={nP}、B={nB}。使用冻结 checkpoint、原 Train 归一化和严格截断前缀；没有重新训练或打开 Test/Confirmation/Calibration。\n\n'
        'CSV 的 checkpoint evaluations 包含五个模型初始化，不能视为独立物理试验。0.5 阈值仅用于离线分类诊断，不是提前放行策略。各时间点均提供实际可评价 episode 和配置数，不补造截断后的历史。\n\n'
        '包含的在线B历史仅限独立参考标签已建立、实际回位通过的记录。其长度由当时R2早停产生，明确标为model_conditioned_history_length；所有冻结模型共享同一截断前缀，不补造最大预算数据，不进入新训练cohort。\n\n'
        '当前支持不足以比较正式误放行风险、双手增益、记忆增益或预测辅助损失增益，也不足以筛选正式胜者。真实在线停止、撤回与通过结果应读取 ONLINE_TRIALS.csv。\n')


if __name__=='__main__':main()
