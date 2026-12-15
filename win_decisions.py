"""Score first commits, next control ticks and strict headroom. No trajectory selection."""
from win_models import *
from win_policy import Candidate
from collections import defaultdict
from itertools import groupby
from statistics import median

def rules(hz):
    base=V2['policy']
    # No interpolation at 50 Hz. Take the available sample at least 150 ms old.
    shared=dict(base,hz=hz,lag_frames=(150*hz+999)//1000,first_block_frame=1+hz,
                first_pass_frame=1+hz*9//2,consecutive_pass_frames=1+hz//5,
                support=1+(hz+19)//20)
    return dict(V1=dict(shared,mode='absolute'),V2=dict(shared,mode='drop'),
        V3=dict(shared,mode='combined',fall_cap=.90,strong_below=.05),
        Persistent=dict(shared,mode='persistent'))

def decide(s,steps,p,validate=False):
    d=Candidate(s)
    for t,y in zip(steps,p):
        if d.tick(t,y):break
    if validate and s['hz']==20 and s['mode'] in ('drop','absolute'):
        old=DropDecision(s) if s['mode']=='drop' else Decision(s)
        for t,y in zip(steps,p):
            if old.tick(t,y):break
        for k in ('decision','step','frame'):
            assert (old.commit or {}).get(k)==(d.commit or {}).get(k)
    return d.commit or {}

def fixed(steps,p):
    run=0
    for i,(t,v) in enumerate(zip(steps,p)):
        run=run+1 if v==0 else 0
        if run>=3:return dict(step=t,decision='BLOCKED',reason='E2_HOLD_3')
        if t-steps[0]>=1100 and v==1:return dict(step=t,decision='PASSABLE',reason='BUDGET_ADMISSIBLE')
    return {}

def apply(r,decision):
    t=decision.get('step')
    y=decision.get('decision','UNDECIDED')[0]
    tick=4*((t+3)//4) if t is not None else None
    lead=(r['cutoff']-tick)*5 if tick else None
    # A P-censored online trace has no observed later governor event.
    guard=r['end']=='BIMANUAL_UNLOAD'
    ok=bool(tick and (lead>0 if guard else lead>=0))
    return dict(first=y,decision_step=t,decision_elapsed_ms=(t-r['start'])*5 if t else None,
        scheduled_step=tick,margin_ms=lead,guard_lead_ms=lead if guard else None,
        executable=y if ok else 'U',reason=decision.get('reason'),first_score=decision.get('score_P'),
        before_contact=t*.005<r['contact_s']-1e-7 if t and r['contact_s'] is not None else None,
        pre_evidence=t*.005<r['physical_s']-1e-7 if t and r['physical_s'] is not None else None)

def frac(n,d):return n/d if d else None
def med(x):return median(x) if x else None
def metrics(rows):
    p=sum(r['label']=='P' for r in rows);b=len(rows)-p
    def n(y,z):return sum(r['label']==y and r['first']==z for r in rows)
    pc=n('P','P');bc=n('B','B');fp=n('B','P');fr=n('P','B')
    count=pc+bc+fp+fr
    exec_b=[r for r in rows if r['label']=='B' and r['executable']=='B' and r['guard_lead_ms'] is not None]
    return dict(N=len(rows),P=p,B=b,PC=pc,BC=bc,FP=fp,FR=fr,U=len(rows)-count,
        P_recall=frac(pc,p),B_recall=frac(bc,b),false_pass_rate=frac(fp,b),false_reject_rate=frac(fr,p),
        coverage=count/len(rows),all_correct=(pc+bc)/len(rows),selective_risk=frac(fp+fr,count),
        PC_applied_window=sum(r['label']=='P' and r['executable']=='P' for r in rows),
        B_strict=len(exec_b),B_strict_rate=frac(len(exec_b),b),
        B_extra_tick=sum(r['guard_lead_ms']>20 for r in exec_b),
        B_post_evidence=sum(r.get('pre_evidence')==False for r in exec_b),
        B_post_delta=sum(r.get('delta'+str(r['hz'])) is not None and r['decision_step']>=r['delta'+str(r['hz'])] for r in exec_b),
        P_precontact=sum(r['first']=='P' and r['before_contact']==True for r in rows),
        P_median_ms=med([r['decision_elapsed_ms'] for r in rows if r['first']==r['label']=='P']),
        B_median_ms=med([r['decision_elapsed_ms'] for r in rows if r['first']==r['label']=='B']),
        lead_median_ms=med([r['guard_lead_ms'] for r in exec_b]),
        lead_mean_with_misses_ms=frac(sum(r['guard_lead_ms'] for r in exec_b),b))

def summarize(rows,keys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,key),**metrics(vals)) for key,vals in groups.items()]

def uncertainty(rows):
    # Resample whole Validation families only.
    result=[]
    for model,rule in sorted({(r['model'],r['rule']) for r in rows}):
        sample=[r for r in rows if r['model']==model and r['rule']==rule and r['split']=='validation']
        by=summarize(sample,['family']);assert len(by)==6
        idx=np.random.default_rng(50900).integers(0,6,(5000,6))
        def total(col):return np.array([r[col] for r in by])[idx].sum(1)
        for metric,num,den in [('B_strict','B_strict','B'),('P_correct','PC','P'),('false_reject','FR','P'),('false_pass','FP','B'),('undecided','U','N')]:
            x=total(num);y=total(den);ok=y>0
            low,high=np.quantile(x[ok]/y[ok],[.025,.975])
            result.append(dict(model=model,rule=rule,metric=metric,low=low,high=high,valid=int(ok.sum())))
    return result

def run(root):
    stream=root/'streams';dest=root/'final';dest.mkdir(exist_ok=True)
    info=read(stream/'times.json');scores=read(stream/'identity.json')
    if (root/'prefix/Prefix20.json').exists():scores['Prefix20']=read(root/'prefix/identity.json')
    write(dest/'policies.json',dict(checkpoint_sha256=V1['checkpoint_sha256'],status='offline_only_no_authority',
        V2_registration=V2['registered_file_sha256'],at20=rules(20),at50_analog=rules(50)))
    cases=[];sweep=[];details=[];drops=[]
    for model in scores:
        signals=read((root/'prefix' if model=='Prefix20' else stream)/(model+'.json'))
        hz=int(model[-2:]);specs=rules(hz)
        for k,p in signals.items():
            r=info[k];steps=list(range(r['start'],r['last200']+1,200//hz))
            assert len(steps)==len(p)
            old=r['matched'];lag=specs['V2']['lag_frames']
            drop=[(p[i-lag]-v if i>=lag else None) for i,v in enumerate(p)]
            gap=[q-y for q,y in zip(signals[old],p)] if old else []
            def earliest(arr):return next((steps[i] for i,v in enumerate(arr) if v is not None and v>=.05),None)
            report=dict(r,model=model,hz=hz,frames=len(p),last_step=steps[-1],
                   first_drop05_step=earliest(drop),first_pair_gap05_step=earliest(gap),
                   max_pair_gap=max(gap,default=None),eligible_min=min(p[hz:],default=None),
                   max_drop=max(drop[hz:],default=None),
                   gated_drop=max((drop[i] for i in range(hz,len(p)) if p[i-lag]>.97),default=None))
            if model!='E220':
                report['first_qualified_drop']=next((steps[i] for i in range(hz,len(p)) if p[i-lag]>.97 and drop[i]>.08),None)
                report['first_qualified_low']=next((steps[i] for i in range(hz,len(p)) if p[i]<.15),None)
                report['first_drop05_after_gate']=next((steps[i] for i in range(hz,len(p)) if drop[i]>=.05),None)
                report['first_after_gate_pair_gap05']=next((steps[i] for i in range(hz,len(gap)) if gap[i]>=.05),None)
            if model=='E220':
                selected={'E2':fixed(steps,p)}
            else:
                selected={name:decide(s,steps,p,True) for name,s in specs.items()}
                if model=='R2M20' and r['split']=='online':
                    assert selected['V1'].get('step')==r['actual_step']
                for i,t in enumerate(steps):
                    details.append(dict(id=k,model=model,step=t,score_P=p[i],drop=drop[i],pair_gap=gap[i] if i<len(gap) else None))
            for name,d in selected.items():
                a=apply(r,d)
                if model=='E220':
                    record={key:v for key,v in report.items() if key not in ('first_drop05_step','first_pair_gap05_step','max_pair_gap','eligible_min','max_drop','gated_drop')}
                else:record=report
                if r['label']=='P':diagnosis='P'
                elif a['first']=='P':diagnosis='FALSE_PASS'
                elif a['first']=='B':
                    if a['pre_evidence']:diagnosis='EARLY_BEFORE_PROXY'
                    elif a['executable']=='U':diagnosis='E_SAME_TICK'
                    else:diagnosis='WINDOW'
                elif record.get('first_qualified_drop') or record.get('first_after_gate_pair_gap05'):diagnosis='D_SCORE_NO_COMMIT'
                elif not r['matched']:diagnosis='UNKNOWN_NO_MATCH'
                elif r['delta200'] is None:diagnosis='A_OR_BELOW_PROXY'
                elif r['delta'+str(hz)] is None:diagnosis='B_UNSAMPLED'
                elif model=='E220':diagnosis='FIXED_NO_VOTE'
                else:diagnosis='C_WEAK_SCORE'
                cases.append(dict(record,rule=name,diagnosis=diagnosis,**a))
            if model in ('R2M20','R2M50'):
                for limit in [.02,.04,.06,.08,.10,.12,.16,.20,.25,.35,.45]:
                    d=decide(dict(specs['V2'],drop_above=limit),steps,p)
                    sweep.append(dict(r,model=model,hz=hz,limit=limit,**apply(r,d)))
                for low in [.01,.03,.05,.10,.15,.25,.40,.55,.70,.85]:
                    d=decide(dict(specs['V1'],block_below=low),steps,p)
                    drops.append(dict(r,model=model,hz=hz,limit=low,**apply(r,d)))
    table(dest/'episodes.csv',cases);table(dest/'trajectory.csv',details)
    for name,extra in [('summary',[]),('family',['family']),('scene',['scene'])]:
        table(dest/(name+'.csv'),summarize(cases,['split','model','rule']+extra))
    table(dest/'bootstrap.csv',uncertainty(cases))
    for name,records in [('risk_drop',sweep),('risk_absolute',drops)]:
        table(dest/(name+'.csv'),summarize(records,['split','model','limit']))
    delays=[]
    for split in ['validation','online','train']:
        for model in ['R2M20','R2M50']:
            for rule in specs:
                b=[r for r in cases if r['label']=='B' and (r['split'],r['model'],r['rule'])==(split,model,rule)]
                for lag_ms in range(0,121,5):
                    success=sum(r['first']=='B' and ((r['decision_step']+lag_ms//5+3)//4)*4<r['cutoff'] for r in b)
                    def still_fresh(r):
                        if r['first']!='B':return False
                        k=r['decision_step'];a=((k+lag_ms//5+3)//4)*4
                        return a<r['cutoff'] and a-k<=4
                    delays.append(dict(split=split,model=model,rule=rule,delay_ms=lag_ms,correct=success,
                                       fresh=sum(still_fresh(r) for r in b),B=len(b)))
    table(dest/'delay.csv',delays)
    print(len(cases),'first-event cases',len(details),'scores')
if __name__=='__main__':run(Path(sys.argv[1]))
