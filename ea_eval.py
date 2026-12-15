"""Counterfactual first commits, never substitute later predictions. No actuation."""
from ea_train import *
from win_decisions import apply,metrics,uncertainty,summarize
from win_decisions import rules,decide

def replay(k,v,x,n,p,rule):
    step=[v['start']+10*i for i in range(len(p))]
    assert len(step)==len(x)
    if isinstance(rule,str):
        c=decide(rules(20)[rule],step,p,True)
        opp=step[94] if len(p)>=95 else None
    else:
        gate=Gate(n,rule)
        for t,s,a in zip(step,p,x):gate.tick(t,s,a)
        c=gate.commit or {}
        opp=gate.opportunity
    d=apply(v,c)
    t=d['decision_step']
    phy=round(v['physical_s']*200) if v['physical_s'] else None
    # One physics tick allowed for compute, absolute scheduler phase at multiples of four.
    if t:
        assert 4*((t+4)//4)==d['scheduled_step'] and d['scheduled_step']-t<=4
    return dict(**v,**d,part=split(v),hz=20,opportunity_step=opp,frames=len(step),last20=step[-1],
        evidence_to_first_ms=(t-phy)*5 if t and phy else None,wait_ms=(d['scheduled_step']-t)*5 if t else None,
        first_before_opp=bool(t and (not opp or t<opp)),
        scheduled_10ms_compute=4*((t+5)//4) if t and 4*((t+5)//4)-t<=4 else None,
        native_observed_delay_ms=(v['applied_step']-v['actual_step'])*5 if v['actual_step'] else None)

def evaluate(out,data,n):
    pset={'old':read('study/streams/R2M20.json'),'prefix':read('study/prefix/Prefix20.json')}
    for m in ['warm','fresh']:pset[m]=read(out/(m+'_scores.json'))
    def batch(m,rule,spec,only=None):
        return [dict(model=m,rule=rule,**replay(k,r,data[k],n,pset[m][k],spec)) for k,r in TIMES.items() if not only or split(r)==only]
    rows=batch('old','V1','V1')+batch('old','V2','V2')+batch('prefix','V2','V2')
    grid=[];choices={}
    for m in ['old','warm','fresh']:
        rows+=batch(m,'A',A)
        if m!='old':rows+=batch(m,'V2','V2')
        scores=[]
        for i,s in enumerate(GRID):
            h=metrics(batch(m,'grid',s,'rule'))
            loss=(h['FP'],h['FR'],-h['PC_applied_window']-h['B_strict'],-h['B_post_evidence'],-h['lead_mean_with_misses_ms'],i)
            scores.append(loss)
            grid.append(dict(model=m,index=i,**s,**h))
        i=min(scores)[-1]
        choices[m]=dict(index=i,rule=GRID[i])
        rows+=batch(m,'C',GRID[i])
    table(out/'grid.csv',grid);write(out/'choices.json',choices)
    table(out/'episodes.csv',rows)
    table(out/'uncertainty.csv',uncertainty(rows))
    for name,keys in [('summary',['split']),('partition',['part']),('families',['split','family']),('scenes',['split','scene'])]:
        stats=summarize(rows,['model','rule']+keys)
        table(out/(name+'.csv'),stats)
        if name=='summary':
            for s in stats:
                if s['split']!='train':print(*(s[a] for a in ['model','rule','split','PC','BC','FP','FR','U','B_strict','B_post_evidence','lead_median_ms']))
    print('rule selection',[(m,r['index']) for m,r in choices.items()])
    return rows,pset

if __name__=='__main__':
    data,_,n,_=inputs(audit())
    evaluate(Path(sys.argv[1]),{k:x.numpy() for k,x in data.items()},n)
