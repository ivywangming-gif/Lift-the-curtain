"""Diagnostic Pareto frontier, correctly decided fractions, paired dynamics."""
from mm_eval import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run(out,xx=None,scores=None):
    if xx is None:xx=streams(out)
    if scores is None:scores=[read('study/streams/R2M20.json'),read(out/'tuned_scores.json')]
    gap=np.array(read(out/'audit.json')['fixture_gap_mm'])
    ids=[k for k in xx if TIMES[k]['split']=='validation']
    points=[];curves=[];boot=[]
    colors=dict(A='#667489',B='#ba6428',C='#087567')
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
    for m in 'ABC':
        configs=[('locked',RULE if m=='A' else read(out/'locked.json'))]
        if m!='A':
            configs+=[('pilot',RULE)]
            configs.extend(('dev'+str(i),v['rule']) for i,v in enumerate(read(out/'calibration.json')) if v['model']==m)
        for opt,rule in configs:
            rows=[replay(k,xx[k],scores[int(m=='C')][k],m,gap,rule=rule) for k in ids]
            points.append(dict(method=m,variant=opt,**stats(rows)))
            if opt!='locked':continue
            f=groups(rows,['family'])
            idx=np.random.default_rng(50900).integers(0,len(f),(5000,len(f)))
            def n(q):return np.array([r[q] for r in f])[idx].sum(1)
            for q,top,bot in [('accuracy',n('PP')+n('BB'),n('N')),('P_recall',n('PP'),n('P')),('post_B',n('post_B'),n('B'))]:
                a=bot>0
                boot.append(dict(model=m,metric=q,low=float(np.quantile(top[a]/bot[a],.025)),high=float(np.quantile(top[a]/bot[a],.975))))
            for ax,key,grid in [(axes[1],'ms',range(0,3001,50)),(axes[2],'mm',range(-45,101))]:
                pressure=[]
                for r in rows:
                    k=r['id'];j=(r['last_input']-r['start'])//10
                    d=xx[k][:j+1,TIP]*1000-gap
                    pressure.append(r['decision_ms'] if key=='ms' else d.min(1).max())
                ys=[]
                for v in grid:
                    h=[r for r,z in zip(rows,pressure) if z<=v]
                    good=sum(r['correct'] for r in h)
                    curves.append(dict(method=m,axis=key,threshold=v,total=len(rows),decided=len(h),correct=good,
                        correct_fraction=good/len(rows),conditional_accuracy=good/len(h) if h else None,
                        balanced_fraction=.5*(sum(r['correct'] and r['label']=='P' for r in h)/8+sum(r['correct'] and r['label']=='B' for r in h)/18)))
                    ys.append(good/len(rows))
                ax.step(grid,ys,label=m,color=colors[m],where='post',lw=2,linestyle={'A':':','B':'--','C':'-'}[m])
    ax=axes[0]
    for r in points:
        t,y=r['avg_decision_ms'],r['accuracy']
        r['front']=not any(a['avg_decision_ms']<=t and a['accuracy']>=y and (a['avg_decision_ms']<t or a['accuracy']>y) for a in points)
        ax.scatter(t,y,color=colors[r['method']],s=48 if r['variant']=='locked' else 18,alpha=1 if r['variant']=='locked' else .42)
        if r['variant']=='locked':ax.annotate(r['method'],(t,y),xytext=(5,-3),textcoords='offset points')
    pts=sorted(set((r['avg_decision_ms'],r['accuracy']) for r in points if r['front']))
    ax.plot(*zip(*pts),color='#32425c',lw=1,ls='--')
    ax.set(title='Accuracy vs. mean decision time',xlabel='All episodes (ms)',ylabel='Binary accuracy',ylim=(.68,1.01))
    axes[1].set(title='Correct by time',xlabel='Elapsed time (ms)',ylabel='Correct / 26',ylim=(-.02,1.02))
    axes[2].set(title='Correct by explored depth',xlabel='Peak of bilateral minimum (mm)',ylabel='Correct / 26',ylim=(-.02,1.02))
    axes[2].axvspan(85,90,color='#9daebb',alpha=.25);axes[2].legend(loc='upper left',frameon=False)
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('Fixed-stance reconstruction    |    Validation: 6 families, 26 episodes    |    Not Native execution')
    fig.savefig(out/'frontier.png',dpi=165)
    table(out/'frontier.csv',points);table(out/'curves.csv',curves);table(out/'uncertainty.csv',boot)
    # All comparisons on natural matched histories. No model or feature removal.
    contrast=[]
    for k,r in TIMES.items():
        h=r['matched']
        if not h:continue
        for i,z in enumerate(xx[k]):
            t=r['start']+10*i
            if i>=len(xx[h]):break
            d=z-xx[h][i]
            assert (d[-8:]==0).all()
            a=dict(id=k,matched=h,split=r['split'],family=r['family'],step=t,after_ms=(t-round(200*r['physical_s']))*5,
                   sched=4*((t+4)//4)<r['cutoff'],base_gap=scores[0][h][i]-scores[0][k][i],
                   tuned_gap=scores[1][h][i]-scores[1][k][i],ref_diff=float(abs(d[[145,155]]).max()))
            for side,indices in [('L',[11,15,19,21,23,25,27]),('R',[12,16,20,22,24,26,28])]:
                for key,offset in [('q',0),('qdot',29),('qcmd',58),('effort',87),('tracking',116)]:
                    a[key+side]=float(abs(d[np.array(indices)+offset]).max())
            pair(a,'vx',d[VEL])
            contrast.append(a)
    table(out/'matched_response.csv',contrast)
    for m in 'ABC':
        print(m,[r for r in points if r['variant']=='locked' and r['method']==m][0]['front'])
if __name__=='__main__':run(Path(sys.argv[1]))
