"""Actual committed-decision curves; incomplete/U trials stay visible."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_sim5090_core_v4_experiment_a import A,read,write,sha
from report_sim5090_experiment_a import R


def main():
    rows=[r for r in read(A/'RESULTS.json')['rows'] if r['comparison_eligible']
          and r['role']=='online' and r['actual_native_launched'] and r['status']!='RUNNING']
    if not rows:return
    methods=sorted({r['method']for r in rows})
    deadlines=list(csv.DictReader((R/'CORRECT_DECISION_BY_DEADLINE.csv').open()))
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for m in methods:
        dd=[r for r in deadlines if r['method']==m and r['evidence_only']=='False']
        for ax,label in zip(axes[:2],['P','B']):
            rr=[r for r in dd if r[label] not in ('','None')]
            if rr:ax.step([float(r['deadline_s'])for r in rr],[float(r[label])for r in rr],label=m,where='post')
            ax.set(xlabel='Deadline after probe start (s)',ylabel='Committed correct / all valid references',
                   title=f'True {label}: correct decision by deadline',xlim=(0,7),ylim=(-.03,1.03))
            ax.grid(alpha=.25)
            if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    categories=['EARLY_EVIDENCE','FULL_BUDGET_EVIDENCE','BUDGET_FALLBACK','SAFETY_OVERRIDE','NO_DECISION']
    for j,category in enumerate(categories):
        counts=[]
        for m in methods:
            rr=[r for r in rows if r['method']==m]
            counts.append(sum((not r.get('decision') and r.get('decision_source')!='SAFETY_OVERRIDE')
                             if category=='NO_DECISION' else str(r.get('decision_source','')).startswith(category)
                             for r in rr))
        x=np.arange(len(methods))+(j-2)*.15
        axes[2].bar(x,counts,width=.15,label=category)
    axes[2].set(xticks=np.arange(len(methods)),xticklabels=methods,ylabel='Actual completed runs (including U)',
                title='Source of actual decision / failure')
    axes[2].legend(fontsize=6)
    fig.suptitle('A1 DEVELOPMENT / UNCALIBRATED; unequal/incomplete panels are not a method ranking',fontsize=10)
    fig.tight_layout();p=R/'FIGURES/ONLINE_COMMITTED_DECISIONS_AND_FAILURES.png'
    fig.savefig(p,dpi=160);plt.close(fig)
    write(R/'ONLINE_SUMMARY_FIGURE_EVIDENCE.json',dict(figure=str(p),sha256=sha(p),
        sources={str(s):sha(s)for s in [A/'RESULTS.json',R/'CORRECT_DECISION_BY_DEADLINE.csv']},
        methods=methods,actual_completed_online_runs=len(rows),
        formal_Pareto_ranking=False,reason='Shared multi-method independent panel not yet complete'))


if __name__=='__main__':main()
