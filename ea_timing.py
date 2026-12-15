"""Unconditional time curves, workload, score dynamics and sensitivity to command delay."""
from ea_train import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def export(out):
    e=csvread(out/'episodes.csv')
    groups=defaultdict(list)
    for r in e:groups[r['model'],r['rule'],r['split']].append(r)
    stats=[];timing=[];curves=[]
    for (m,q,part),rows in groups.items():
        def strict(r):
            return r['label']=='B' and r['executable']=='B' and r['end']=='BIMANUAL_UNLOAD'
        ident=dict(model=m,rule=q,split=part)
        for y in ('P','B'):
            sample=[r for r in rows if r['label']==y]
            ok=[r for r in sample if r['first']==y]
            hit=[r for r in sample if r['executable']==y]
            values=dict(**ident,label=y,N=len(sample),first=len(ok),executable=len(hit),
                opportunity=sum(bool(r['opportunity_step']) for r in sample),
                reachable=sum(bool(r['opportunity_step']) and not r['first_before_opp']=='True' for r in sample),
                wrong=sum(r['first'] not in [y,'U'] for r in sample),U=sum(r['first']=='U' for r in sample))
            for name,sub,key in [('any',sample,'decision_elapsed_ms'),('correct',ok,'decision_elapsed_ms'),
                                ('physical',ok,'evidence_to_first_ms'),('lead',hit,'guard_lead_ms')]:
                vals=[int(r[key]) for r in sub if r[key]]
                values[name+'_ms']=','.join(map(str,sorted(vals)))
                values[name+'_quantiles']=np.percentile(vals,[0,25,50,75,100]).tolist() if vals else None
            stats.append(values)
            for ms in range(0,5550,50):
                def by(r):return bool(r['decision_elapsed_ms']) and int(r['decision_elapsed_ms'])<=ms
                curves.append(dict(**ident,label=y,ms=ms,total=len(sample),decided=sum(map(by,sample)),
                    correct=sum(map(by,ok)),executable=sum(map(by,hit)),
                    after_evidence=sum(by(r) and r['pre_evidence']=='False' for r in hit) if part!='online' else None))
        b=[r for r in rows if r['label']=='B']
        for compute_ms in (5,10):
            for effect_ms in (0,5,20,40):
                def budget(r):
                    if not strict(r) or (compute_ms==10 and not r['scheduled_10ms_compute']):return 0
                    return max(0,int(r['guard_lead_ms'])-effect_ms)
                hits=[r for r in b if budget(r)]
                valid=[r for r in hits if r['pre_evidence']=='False']
                timing.append(dict(**ident,compute_ms=compute_ms,extra_effect_ms=effect_ms,B=len(b),
                    strict=len(hits),post=len(valid) if part!='online' else None,
                    all_B_mean_ms=sum(map(budget,b))/len(b),
                    post_all_B_mean_ms=sum(map(budget,valid))/len(b) if part!='online' else None))
    table(out/'timing.csv',stats);table(out/'latency.csv',timing);table(out/'cumulative.csv',curves)
    dyn=[]
    for mode,f in [('old','study/streams/R2M20.json'),('prefix','study/prefix/Prefix20.json'),
                   ('warm',out/'warm_scores.json'),('fresh',out/'fresh_scores.json')]:
        for k,s in read(f).items():
            r=TIMES[k]
            falls=[s[i-3]-s[i] for i in range(20,len(s)) if s[i-3]>.97]
            dyn.append(dict(model=mode,id=k,label=r['label'],part=split(r),scene=r['scene'],max_eligible_drop=max(falls,default=None),
                min_after_gate=min(s[20:]),final=s[-1],last5_min=min(s[-5:]),
                first_low=next((i+1 for i in range(20,len(s)) if s[i]<.15),None)))
    table(out/'dynamics.csv',dyn)
    fig,axs=plt.subplots(1,3,figsize=(12,3.9),layout='constrained')
    for m,q,color,desc in [('old','V2','#586474','V2'),('fresh','A','#b96a20','Fresh + A'),('old','EA3','#047b77','EA-V3.2')]:
        for ax,y,field,xlim in zip(axs[:2],['P','B'],['executable','after_evidence'],[(2.6,4.8),(.85,2.2)]):
            pts=[r for r in curves if r['split']=='validation' and r['label']==y and r['model']==m and r['rule']==q]
            ax.step([r['ms']/1000 for r in pts],[r[field]/r['total'] for r in pts],where='post',color=color,label=desc,
                    lw=2 if q!='EA3' else 2.5,ls='--' if q=='EA3' else '-')
            ax.set(xlim=xlim,xlabel='Seconds since first input')
        b=[r for r in groups[m,q,'validation'] if r['label']=='B']
        xx=np.arange(0,105,5)
        axs[2].step(xx,[sum(r['executable']=='B' and r['pre_evidence']=='False' and int(r['guard_lead_ms'])>t for r in b)/len(b)
                     for t in xx],where='post',color=color,lw=2,ls='--' if q=='EA3' else '-')
    axs[2].set(xlabel='Additional effect delay (ms)')
    for ax,title in zip(axs,['Correct P in time / 8','Post-evidence B in time / 18','B with remaining margin / 18']):
        ax.set(ylim=(-.04,1.04),title=title);ax.grid(alpha=.18)
    axs[0].legend(loc='upper left',frameon=False)
    fig.suptitle('Development replay   |   First commits only   |   Misses stay in the denominator')
    fig.savefig(out/'timing.png',dpi=180)
    for a in stats:
        if a['split']=='validation' and a['rule'] in ('EA3','V2') and a['model']=='old':print(a)
    for a in timing:
        if a['split']=='validation' and a['rule']=='EA3':print(a)
    for a in dyn:
        if a['part']=='online' and a['label']=='B':print(a['model'],a['id'],a['max_eligible_drop'],a['last5_min'])

if __name__=='__main__':export(Path(sys.argv[1]))
