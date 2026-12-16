"""Single predeclared paired replay. Never feed the evaluator's metadata into the policy."""
from pathlib import Path
import csv,hashlib,io,json,zipfile
from statistics import median
import numpy as np
import torch
from system_probe import Probe,FIELDS,B,P
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'closure'
read=lambda p:json.loads(p.read_bytes())
def table(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def raw(z):
    data=lambda name:np.load(io.BytesIO(z.read(name)),allow_pickle=False)
    index=json.loads(z.read('legal/index.json'))
    assert index['joint_names']==read(ROOT/'R2M_90MM_DECISION_CONTRACT_V1.json')['joint_names']
    obs=data('observed.npz') if 'observed.npz' in z.namelist() else {}
    measured={k:obs[k] for k in obs}
    for part in index['chunks']:
        a=data('legal/'+Path(part['path']).name)
        active=np.flatnonzero(a['phase']=='ADVANCE')
        if not len(active):continue
        fields={k:a[k] for k in FIELDS}
        for i in active:
            row={k:v[i] for k,v in fields.items()}
            if measured:
                j=int(row['step']-measured['step'][0])
                assert j>=0 and measured['step'][j]==row['step']
                row.update({k:v[j] for k,v in measured.items()})
            yield row

def stream(z,src,phase):
    doc=json.loads(z.read('decisions.json' if src=='plane90' else 'offline/mm90.json'))
    plane=doc['plane']; exp=plane['exposure_step']
    write=doc['spatial_or_guard_command']
    s=Probe()
    s.reset('replay',point=plane['point'],normal=plane['normal'],error_bound_mm=15,phase=phase,
            exposure_step=exp,exposure_ns=exp*5000000,max_age_ns=10000000,recovery_timeout_ns=10000000000)
    error=0.;depth_err=0.;i=0
    for row in raw(z):
        t=int(row['step'])
        terminal=write['cause'] if write['dispatch_step']==t else None
        result=s.observe(row,sample_ns=t*5000000,now_ns=t*5000000,terminal=terminal)
        if result['fault']:raise ValueError((t,result))
        if 'shadow' in result:
            tick=result['shadow']; old=doc['rows'][i];i+=1
            assert tick['step']==old['step']
            error=max(error,abs(tick['score']-old['score']))
            depth_err=max(depth_err,float(abs(np.array(tick['depth_mm'])-old['depth_mm']).max()))
        if result['decision']:break
    assert result['decision']['step']==write['write_step']==write['target_set_step']==write['dispatch_step']
    assert i==sum(v['step']<t for v in doc['rows']) and error<1e-5 and depth_err<.001
    assert write['dispatch_ns']<=write['target_set_ns']<=write['write_ns']
    return result['decision'],[a for a in s.log if a['kind']=='SHADOW'],error,depth_err,write

def compare(m,g,ticks,ms,effect):
    events=[];cut=g['step']
    for tick in ticks:
        if tick['advisory']!=B:continue
        t=tick['step'];w=tick['expires_step']
        status=('TERMINAL' if w>=cut else 'EXPIRED' if (w-t)*5<ms else 'WOULD_WRITE')
        events.append(dict(t=t,w=w,status=status,hands=tick['hands'],score=tick['score'],depth=tick['depth_mm']))
        if status=='WOULD_WRITE':break
    first=events[0]['t'] if events else None
    accepted=events[-1] if events and events[-1]['status']=='WOULD_WRITE' else None
    evidence=m['evidence'];guard=m['guard']
    y=B if accepted else g['label']
    lead=(guard-accepted['w'])*5-effect if accepted and guard is not None else None
    timely=bool(accepted and m['label']=='B' and evidence is not None and accepted['t']>=evidence and lead is not None and lead>0)
    return dict(id=m['id'],family=m['family'],truth=m['label'],material=m['material'],gap=m['gap'],
        compute_ms=ms,extra_effect_ms=effect,G=g['label'][0],combined=y[0],source='MODEL_HYPOTHESIS' if accepted else g['source'],
        first_request=first,first_wrong=first is not None and m['label']=='P',
        before_proof=first is not None and m['label']=='B' and evidence is not None and first<evidence,
        estimated_write=accepted['w'] if accepted else None,guard=guard,evidence=evidence,
        timely=timely,margin_ms=lead,credited_ms=lead if timely else 0,
        after_proof_ms=(accepted['t']-evidence)*5 if accepted and evidence is not None else None,
        expired=sum(a['status']=='EXPIRED' for a in events),preempted=sum(a['status']=='TERMINAL' for a in events),
        decision_ms=((accepted['t'] if accepted else cut)-m['start'])*5,events=json.dumps(events))

def summary(a):
    count=lambda key:sum(bool(r[key]) for r in a)
    p=sum(r['truth']=='P' for r in a);b=len(a)-p
    fr=sum(r['truth']=='P' and r['combined']=='B' for r in a)
    fp=sum(r['truth']=='B' and r['combined']=='P' for r in a)
    ok=[r for r in a if r['timely']]
    return dict(N=len(a),P=p,B=b,false_reject=fr,false_pass=fp,accuracy=(len(a)-fr-fp)/len(a),
        balanced=.5*(2-fr/p-fp/b),first_requests=count('first_request'),wrong=count('first_wrong'),
        premature=count('before_proof'),expired=sum(r['expired'] for r in a),terminal=count('preempted'),
        writes=count('estimated_write'),timely=len(ok),mean_all_B_ms=sum(r['credited_ms'] for r in a)/b,
        median_timely_ms=median(r['margin_ms'] for r in ok) if ok else None)

def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    rows=[];audit=[];ticks_out=[]
    spec=read(ROOT/'R2M_ACTION_CONDITIONED_DECISION_CONTRACT_V2.json')
    for src,folder in [('plane90','initial'),('cd08','cd08')]:
        path=ROOT/'data'/src
        assert hashlib.sha256((path/'index.json').read_bytes()).hexdigest()==spec['input_manifest'][src]
        meta={m['id']:m for m in read(ROOT/'action'/folder/'index.json')}
        for e in read(path/'index.json')['episodes']:
            if e['method']!='G':continue
            m=meta[e['id']];f=path/e['file']
            assert e['split']=='DEVELOPMENT_ONLY' and hashlib.sha256(f.read_bytes()).hexdigest()==e['sha256']==m['sha256']
            with zipfile.ZipFile(f) as z:
                g,ticks,err,de,w=stream(z,src,e.get('phase',0))
            assert g['step']==m['cutoff'] and g['label'][0]==m['actual']
            ticks_out.extend(dict(id=m['id'],step=a['step'],depth=a['depth_mm'],score=a['score'],D1=a['d1'],
                                  advisory=a['advisory'],hands=a['hands'],expires=a['expires_step']) for a in ticks)
            audit.append(dict(id=m['id'],physical=m['physical_id'],family=m['family'],truth=m['label'],G=m['actual'],
                start=m['start'],cause=g['cause'],source=g['source'],cutoff=g['step'],ticks=len(ticks),max_score_error=err,
                max_depth_error=de,depth=g['depth_mm'],dispatch_ns=w['dispatch_ns'],target_ns=w['target_set_ns'],write_ns=w['write_ns'],
                stop=m['mechanical_stop'],retract=m['retract'],applied_model=False))
            for c,delay in [(5,0),(5,20),(10,20)]:
                rows.append(compare(m,g,ticks,c,delay))
            print(e['id'],len(ticks),flush=True)
    assert len(audit)==len(set(r['physical'] for r in audit))==62
    table('native.csv',audit);table('shadow.csv',ticks_out);table('paired.csv',rows)
    agg=[]
    for c,d in [(5,0),(5,20),(10,20)]:
        cases=[r for r in rows if r['compute_ms']==c and r['extra_effect_ms']==d]
        for family in ['all']+sorted(set(r['family'] for r in cases)):
            agg.append(dict(compute_ms=c,extra_ms=d,family=family,
                **summary([r for r in cases if family=='all' or r['family']==family])))
    table('summary.csv',agg)
    print([r for r in agg if r['family']=='all'])
if __name__=='__main__':main()
