"""Paired first-request evaluation. Never concatenate independently docked runs."""
from win_models import *
from ac_policy import Response,Lifecycle,P,B,V
from collections import defaultdict
from statistics import median
A=ROOT/'action'
def records(folder):
    with np.load(folder/'verified.npz') as a:
        for m in read(folder/'index.json'):
            yield m,*[a[m['id']+'__'+key] for key in ('x','depth','signals')]
def evaluate(rec,method,cfg,compute=5,effect=0,stream=None,diagnostic=None):
    m,x,depth,signals=rec
    policy=Response(method,cfg);life=Lifecycle(method)
    t0=m['start'];cut=m['cutoff'];g=m['guard'];n=np.array(m['normal'])
    life.start=t0
    truth=m['label'];proof=m['evidence']
    # An earlier model write censors the recording. Only the observed terminal is available.
    censored=m['source']!='G' and m['write_step'] is not None
    if stream is None:stream=signals[:,1]
    first_depth=None;last_observed=None;ready=None;decel=False
    def resolve(t):
        if not life.pending:return
        p=life.pending;req=p['request']
        w=p['expires']
        if w<=t and w<cut:
            if w<req['step']+(compute+4)//5:life._cancel(w,'EXPIRED_OR_OFF_CLOCK')
            elif life.accept(w,p['id']):life.written(w,p['id'])
        if not life.final:life.boundary(t)
    for i,(xx,line,s) in enumerate(zip(x,signals,stream)):
        t=int(line[0])
        if t>=cut:
            if diagnostic is not None:
                policy.tick(t,xx,depth[t-t0,1:],n,line[6:8],float(s))
                diagnostic.append(dict(id=m['id'],step=t,depth_L=depth[t-t0,1],depth_R=depth[t-t0,2],
                                       score=float(s),request=None,terminal=True,**policy.diag))
            break
        resolve(t)
        if life.final and diagnostic is None:break
        d=depth[t-t0,1:]
        if not life.final and min(d)>=85 and ready is None:ready=t
        prev=signals[i-1,6:8] if i else line[6:8]
        u=line[6:8]
        slowing=bool(((((prev-u)>=10)&(prev>=20))|((d>=85)&(u<20))).any())
        y=policy.tick(t,xx,d,n,line[6:8],float(s) if method not in ('H','G') else None)
        token=life.propose(t,y,min(d)>=85) if not life.final else None
        if token and first_depth is None:first_depth=d.tolist();decel=slowing
        if diagnostic is not None:
            diag=dict(id=m['id'],step=t,depth_L=d[0],depth_R=d[1],score=float(s),request=y,terminal=False,
                      shadow_only=bool(life.final),**policy.diag)
            for j,h in enumerate('LR'):
                diag['reference_'+h]=line[2+j];diag['qcmd_'+h]=line[4+j]
                diag['ref_minus_travel_'+h]=(line[2+j]-signals[0,2+j])-(d[j]-depth[0,1+j])
            diagnostic.append(diag)
        last_observed=t
    if not life.final:
        resolve(cut-1)
    if not life.final:
        if g and g<=cut:life.boundary(cut,guard=True)
        elif not censored:life.boundary(cut,terminal='SPATIAL_END',qualified=method!='C' and min(depth[-1,1:])>=85)
        elif life.pending:life._cancel(cut,'CENSORED')
    final=life.final or {};y=final.get('label','')[:1]
    f=life.events[0]['request'] if life.events else {}
    req=f.get('label','')[:1];t=f.get('step')
    w=final.get('step')
    active=bool(final.get('applied'))
    act=life.events[-1]['request']['step'] if active else None
    timely=bool(active and truth==y=='B' and g is not None and proof is not None and act>=proof and (g-w)*5>effect)
    index=min(len(depth)-1,(act if active else cut)-t0)
    depths=depth[index,1:]
    return dict(method=method,id=m['id'],family=m['family'],source=m['source'],physical_id=m['physical_id'],
        material=m['material'],gap=m['gap'],label=truth,first=req,first_step=t,first_ms=(t-t0)*5 if t else None,
        first_depth=first_depth,first_error=bool(req and req!=truth),request_count=len(life.events),
        decel_error=bool(decel and req=='B' and truth=='P'),
        expired=sum((a['resolution'] or {}).get('status')=='EXPIRED_OR_OFF_CLOCK' for a in life.events),
        preempted=sum((a['resolution'] or {}).get('status')=='GUARD' for a in life.events),
        prediction=y or None,final_step=w,scheduled=w if active else None,applicable=active,reason=final.get('cause','CENSORED'),
        fallback=bool(y and not active),decision_ms=5*(index) if y else None,final_ms=5*(w-t0) if w else None,
        depth_L=float(depths[0]) if y else None,depth_R=float(depths[1]) if y else None,
        evidence=proof,guard=g,after_ms=(act-proof)*5 if active and proof is not None else None,timely=timely,
        premature=bool(active and truth==y=='B' and proof is not None and act<proof),
        margin_ms=(g-w)*5-effect if timely else 0,ready=ready,events=life.events)

def stats(rows):
    def frac(a,b):return a/b if b else None
    def med(L):return median(L) if L else None
    p=[r for r in rows if r['label']=='P'];b=[r for r in rows if r['label']=='B']
    t=[r for r in b if r['timely']]
    tp=sum(r['prediction']=='P' for r in p);tn=sum(r['prediction']=='B' for r in b)
    nreq=sum(bool(r['first']) for r in rows)
    err=sum(r['first_error'] for r in rows)
    return dict(N=len(rows),P=len(p),B=len(b),PP=tp,PB=len(p)-tp,BP=len(b)-tn,BB=tn,accuracy=(tp+tn)/len(rows),
        decel_errors=sum(r['decel_error'] for r in p),FPR=frac(len(b)-tn,len(b)),FBR=frac(len(p)-tp,len(p)),
        BA=.5*(tp/len(p)+tn/len(b)) if p and b else None,PR=frac(tp,len(p)),BR=frac(tn,len(b)),
        requests=nreq,request_errors=err,request_accuracy=frac(nreq-err,nreq),
        fallback=sum(r['fallback'] for r in rows),expired=sum(r['expired'] for r in rows),guard_wins=sum(r['preempted'] for r in rows),
        pre=sum(r['premature'] for r in rows),timely=len(t),rate=frac(len(t),len(b)),margin_all_B=frac(sum(r['margin_ms'] for r in b),len(b)),
        lead=med([r['margin_ms'] for r in t]),lag=med([r['after_ms'] for r in t]),request_P_ms=med([r['first_ms'] for r in p if r['first']=='P']),
        final_ms=float(np.mean([r['final_ms'] for r in rows])),depth=float(np.mean([max(r['depth_L'],r['depth_R']) for r in rows])))
def group(rows,keys):
    a=defaultdict(list)
    for r in rows:a[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**stats(z)) for k,z in a.items()]
def run(folder,locked=None,dev=False):
    cases=list(records(folder))
    if dev:cases=[r for r in cases if r[0]['family'][-2:] in ('01','02','03','04')]
    primary=[r for r in cases if r[0]['source']=='G']
    if not locked:
        scores=[]
        for k in (12.,16.,20.):
            cfg=dict(C=read('mm90/locked.json'),residual=k)
            h=stats([evaluate(r,'H',cfg) for r in primary if r[0]['family']=='new_c90_dev_k'])
            scores.append(dict(k=k,**h))
        table(folder/'calibration.csv',scores)
        best=min(scores,key=lambda h:(h['BP'],h['PB'],h['pre'],-h['timely'],-h['margin_all_B'],-h['k']))
        locked=dict(C=read('mm90/locked.json'),residual=best['k'])
        print(scores)
        write(A/'policy.json',locked)
    diagnostics=[];rows=[];delay=[]
    for m in ['G','C','H','D1']:
        for rec in cases:
            r=evaluate(rec,m,locked,diagnostic=diagnostics if m=='D1' else None)
            rows.append(r)
            if rec[0]['source']=='G':
                for c,e in [(5,0),(5,20),(10,0),(10,20)]:
                    delay.append(dict(compute=c,effect=e,**evaluate(rec,m,locked,c,e)))
    if dev:folder=folder/'dev';folder.mkdir(exist_ok=True)
    table(folder/'prefix.csv',diagnostics)
    write(folder/'events.json',rows)
    table(folder/'episodes.csv',[{k:v for k,v in r.items() if k!='events'} for r in rows])
    rows=[r for r in rows if r['source']=='G']
    assert all(r['prediction'] for r in rows)
    for name,keys in [('summary',[]),('families',['family']),('scene',['material','gap'])]:
        data=group(rows,['method']+keys)
        table(folder/(name+'.csv'),data)
        if not keys:print(data)
    table(folder/'delay.csv',group(delay,['method','compute','effect']))
if __name__=='__main__':
    run(Path(sys.argv[1]),read(A/'policy.json') if len(sys.argv)>2 else None,'dev' in sys.argv)
