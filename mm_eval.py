"""Offline replay. The policy never sees a future end or geometry. A2 has no reliable plane snapshot."""
from mm_audit import *
from mm_policy import Binary,RULE
from statistics import median

def streams(out):
    x={}
    for k,v in TIMES.items():
        if v['split']=='online':continue
        with np.load(D/'episodes'/k/'20hz.npz') as f:x[k]=f['observations']
    for k,r in TIMES.items():
        if r['split']!='online':continue
        _,cp=load('R2M20',existing['R2M20'])
        f=api.rebuild(D/'online'/k/'200hz',read('online/'+k+'/protocol.json'),cp,ArmKinematics(ROOT/'source/g1.urdf'),r['cutoff'])[10]
        x[k]=np.stack([a for _,_,a in f])
    return x

def replay(k,x,s,method,gap,cmd=None,rule=RULE,depth_bias=(0.,0.),compute=5,effect=0):
    r=TIMES[k];online=r['split']=='online'
    b=Binary(rule,baseline=method=='A')
    assert len(x)==len(s)
    for i,a in enumerate(x):
        t=r['start']+10*i
        d=None if online else a[TIP]*1000-gap+depth_bias
        if b.tick(t,s[i],a,d):break
    guard=r['end']=='BIMANUAL_UNLOAD'
    if not b.first and not online:b.end(r['cutoff'],'GUARD' if guard else 'BUDGET')
    f=b.first or dict(step=None,label=None,reason='MISSING_PLANE',active=False)
    t=f['step'];y=f['label'][0] if f['label'] else None
    active=f['active']
    a=4*((t+(compute+4)//5+3)//4) if active else None
    stale=a is not None and a-t>4
    lag=(r['cutoff']-a)*5-effect if a is not None else None
    sched=bool(active and not stale and (lag>0 if guard else lag>=0))
    phy=round(200*r['physical_s']) if r['physical_s'] else None
    post=t>=phy if phy and t else None
    strict=bool(sched and guard and y==r['label']=='B')
    row=dict(method=method,id=k,split=r['split'],part=split(r),family=r['family'],scene=r['scene'],label=r['label'],
        prediction=f['label'],reason=f['reason'],active=active,network_signal_step=b.signal,positive_support_step=b.support,
        ready_step=b.reached,decision_step=t,last_input=b.last,score=float(s[i]),start=r['start'],
        decision_ms=(t-r['start'])*5 if t else None,physical_step=phy,after_ms=(t-phy)*5 if t and phy else None,
        ready_to_P_ms=(t-b.reached)*5 if y=='P' else None,scheduled_step=a,stale=stale,cutoff=r['cutoff'],
        margin_ms=lag if guard else None,applied_step=None,stopped_step=None,correct=(y==r['label']) if y else None,
        sched_correct=bool(sched and y==r['label']),strict=strict,post_strict=bool(strict and post) if phy else None,
        paired_strict=bool(strict and post and r.get('delta20') and t>=r['delta20']) if r.get('matched') else None,
        evidence_before_guard=bool(active and post and y==r['label']=='B') if phy else None,**b.diag)
    if not online:
        pair(row,'last_observed_depth_mm',d)
        if active or t==b.last:pair(row,'decision_depth_mm',d)
        if cmd is not None:
            pair(row,'reference_mm',cmd[i,:2]-gap)
            pair(row,'qcmd_mm',cmd[i,2:]-gap)
    return row

def stats(rows):
    P=[r for r in rows if r['label']=='P'];B=[r for r in rows if r['label']=='B']
    assert all(r['prediction'] in ('PASSABLE','BLOCKED') for r in rows)
    pc=sum(r['correct'] for r in P);bc=sum(r['correct'] for r in B)
    def div(n,d):return n/d if d else None
    def med(x):return median(x) if x else None
    def times(a,key):return med([r[key] for r in a if r['correct'] and r[key] is not None])
    hits=[r for r in B if r['post_strict']]
    return dict(N=len(rows),P=len(P),B=len(B),PP=pc,PB=len(P)-pc,BP=len(B)-bc,BB=bc,
        accuracy=(pc+bc)/len(rows),balanced=(pc/len(P)+bc/len(B))/2 if P and B else None,
        recall_P=div(pc,len(P)),recall_B=div(bc,len(B)),false_pass=div(len(B)-bc,len(B)),false_block=div(len(P)-pc,len(P)),
        active_B=sum(r['active'] and r['correct'] for r in B),fallback_B=sum(not r['active'] for r in B),
        active_FR=sum(r['active'] and not r['correct'] for r in P),strict_B=sum(r['strict'] for r in B),
        strict_rate=div(sum(r['strict'] for r in B),len(B)),post_B=len(hits),post_rate=div(len(hits),len(B)),
        paired=sum(bool(r['paired_strict']) for r in B),sched_correct=sum(r['sched_correct'] for r in rows),
        P_correct_ms=times(P,'decision_ms'),B_correct_ms=times(B,'decision_ms'),post_B_after_ms=times(hits,'after_ms'),
        post_margin_ms=times(hits,'margin_ms'),mean_margin_all_B=div(sum(r['margin_ms'] for r in hits),len(B)),
        avg_decision_ms=float(np.mean([r['decision_ms'] for r in rows])),
        avg_max_depth_mm=float(np.mean([max(r['last_observed_depth_mm_L'],r['last_observed_depth_mm_R']) for r in rows])))

def groups(rows,keys):
    a=defaultdict(list)
    for r in rows:a[tuple(r[q] for q in keys)].append(r)
    return [dict(zip(keys,k),**stats(z)) for k,z in a.items()]

def evaluate(out,rule=RULE,folder=None):
    data=streams(out)
    gap=np.array(read(out/'audit.json')['fixture_gap_mm'])
    scores=[read('study/streams/R2M20.json'),read(out/'tuned_scores.json')]
    rows=[];on=[]
    with np.load(out/'command_mm.npz') as c:
        for method in 'ABC':
            for k,x in data.items():
                v=replay(k,x,scores[int(method=='C')][k],method,gap,c[k],RULE if method=='A' else rule)
                (on if TIMES[k]['split']=='online' else rows).append(v)
    if folder is not None:out=folder
    table(out/'episodes.csv',rows);table(out/'online_shadow.csv',on)
    for key in ('split','part','scene','family'):
        table(out/(key+'.csv'),groups(rows,['method','split']+([] if key=='split' else [key])))
    for r in groups(rows,['method','split']):print(*(r[k] for k in ('method','split','PP','PB','BB','active_FR','active_B','strict_B','post_B','paired','post_margin_ms','mean_margin_all_B')))
    for r in on:
        if r['label']=='B' or r['active']:print(r['method'],r['id'],r['reason'],r['decision_ms'],r['margin_ms'])
    return data,rows

if __name__=='__main__':
    out=Path(sys.argv[1])
    (out/'pilot').mkdir(exist_ok=True)
    evaluate(out,folder=out/'pilot')
