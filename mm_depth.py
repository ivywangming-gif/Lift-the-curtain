"""Additional diagnostics on the historical physical trajectory only."""
from mm_eval import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def diagnostic(out):
    rows=[];stops=[]
    a=out/'aligned'
    gap=np.array(read(out/'audit.json')['fixture_gap_mm'])
    predictions=csvread(a/'episodes.csv')
    for k,v in TIMES.items():
        if v['split']=='online':continue
        _,z=raw(k)
        p=z['own_pose']
        pos=np.einsum('nij,nhj->nhi',p[:,:3,:3],z['fk'])+p[:,None,:3,3]
        d=(pos[:,:,0]-pos[0,:,0])*1000-gap
        t=z['step']
        # Retrospective motion reversal: first 20 ms nonpositive displacement
        # in both hands on/after cutoff. Not the time a counterfactual command stops.
        idx=first_idx((t[4:]>=v['cutoff'])&(d[4:]<=d[:-4]).all(1))
        rec=dict(id=k,old_cutoff=v['cutoff'],old_reason=v['end'],proxy_end_limit=int(t[-1]),reversal=None)
        if idx is not None:
            j=idx+4;rec.update(reversal=int(t[j]),lag_ms=int(t[j]-v['cutoff'])*5)
            pair(rec,'estimated_depth_mm',d[j])
        pair(rec,'max_extra_after_cutoff_mm',d[t>=v['cutoff']].max(0)-d[t==v['cutoff']][0])
        stops.append(rec)
        for r in predictions:
            if r['id']!=k:continue
            tick=int(r['decision_step'])
            j=first_idx(t==tick)
            info=dict(id=k,method=r['method'],split=v['split'],scene=v['scene'],label=v['label'],reason=r['reason'],
                observed=float(d[:j+1].min(1).max()),decision_step=tick,decision_ms=int(r['decision_ms']),
                correct=int(r['correct']=='True'),admissible=int(r['post_strict']=='True' or (r['label']=='P' and r['sched_correct']=='True')))
            pair(info,'at_first_mm',d[j])
            rows.append(info)
    table(a/'depth_first.csv',rows);table(a/'old_motion.csv',stops)
    pts=csvread(a/'frontier.csv')
    fig,panels=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    colors=dict(A='#667489',B='#ba6428',C='#087567')
    for q in pts:
        x=float(q['avg_max_depth_mm']);y=float(q['accuracy']);m=q['method']
        panels[0].scatter(x,y,color=colors[m],alpha=.95 if q['variant']=='locked' else .4)
        if q['variant']=='locked':panels[0].annotate(m,(x,y),xytext=(-13,1),textcoords='offset points')
    panels[0].set(title='Accuracy vs. depth at last input',xlabel='Mean deeper tip (mm)',ylabel='Binary accuracy',ylim=(.65,1.03),xlim=(-40,65))
    curves=[]
    for m in 'ABC':
        subset=[r for r in rows if r['method']==m and r['split']=='validation']
        u=np.arange(-45,101)
        yy=[]
        for mm in u:
            covered=[r for r in subset if r['observed']<=mm]
            n=sum(r['correct'] for r in covered);h=sum(r['admissible'] for r in covered)
            curves.append(dict(method=m,mm=int(mm),decided=len(covered),correct=n,total=len(subset),
                selective_accuracy=n/len(covered) if covered else None,in_time=h))
            yy.append(h/len(subset))
        panels[1].step(u,yy,where='post',label=m,color=colors[m],ls={'A':':','B':'--','C':'-'}[m])
    panels[1].axvspan(85,90,color='#9daebb',alpha=.25)
    panels[1].set(title='Supported and schedulable / 26',xlabel='Peak of bilateral minimum to first decision (mm)',ylim=(-.04,1.02))
    panels[1].legend(frameon=False)
    for ax in panels:ax.grid(alpha=.18)
    fig.suptitle('Validation   |   Fixed stance, estimated depth   |   Negative depth is in front of the plane')
    fig.savefig(a/'depth.png',dpi=165)
    table(a/'depth_curve.csv',curves)
    print('old reversal',sum(r['reversal'] is not None for r in stops),np.percentile([r['lag_ms'] for r in stops if r['reversal'] is not None],[0,50,95,100]))
if __name__=='__main__':diagnostic(OUT)
