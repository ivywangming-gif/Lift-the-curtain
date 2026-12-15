"""Independent streaming and timing checks. Statistics use episodes/families only."""
from ea_return import *
from ea_observer import Observer
from itertools import groupby

def records(path):
    return {r['id']:r for r in csvread(path/'episodes.csv') if r['rule']=='EA3'}

def check(out):
    data,_,n,_=inputs(audit())
    rows=records(out)
    assert len(rows)==154
    p=read('study/streams/R2M20.json')
    by=[];delay=[];diff=[];traces=[]
    for k,r in rows.items():
        v=TIMES[k]
        obs=Observer(out);assert obs.names==n
        x=data[k].numpy()
        for i,xx in enumerate(x):
            t=int(r['start'])+10*i
            tm=time.perf_counter_ns()
            y=obs.tick(t,xx)
            delay.append((time.perf_counter_ns()-tm)/1.e6)
            diff.append(abs(y['score_P']-p[k][i]))
            assert not y['authority']
            d=y['first'] or {}
            when=int(r['decision_step'] or 0)
            assert d.get('step')==(when if when and when<=t else None)
            assert d.get('decision','U')[0]==(r['first'] if when and when<=t else 'U')
            if i==0:assert not obs.gate.commit
            if v['split']!='train':
                a,b,c,e,u,w,*_=map(float,xx[obs.gate.idx])
                traces.append(dict(id=k,step=t,frame=i+1,score=y['score_P'],left_m=a,right_m=b,
                    refL=c,refR=e,vL=u,vR=w,opportunity=y['opportunity'],first=d.get('decision'),
                    votes=sum(z>.5 for z in obs.gate.scores)))
        assert (y['opportunity'] or 0)==int(r['opportunity_step'] or 0)
        if v['split']=='validation' and v['label']=='P':
            folder=D/'episodes'/k/'200hz'
            last=read(folder/'index.json')['chunks'][-1]
            f=folder/Path(last['path']).name
            with np.load(f) as raw:raw_end=int(raw['step'][-1])
            assert raw_end>v['cutoff']
            scores=np.array(p[k]);base=DropDecision(V2['policy'])
            for i,y0 in enumerate(scores):base.tick(v['start']+10*i,y0)
            dec=base.commit or {}
            by.append(dict(id=k,start=v['start'],near=v['contact_s'],cloth10=v['physical_s'],
                cutoff=v['cutoff'],last200=v['last200'],last20=r['last20'],raw_end=raw_end,frames=len(x),
                gate_v2_start=v['start']+900,gate_v2_earliest=v['start']+940,
                min20=float(scores[20:].min()),max20=float(scores[20:].max()),final=float(scores[-1]),
                longest_high=max([len(list(g)) for high,g in groupby(scores>.95) if high]+[0]),
                old=dec.get('step'),old_score=dec.get('score_P'),gate=r['opportunity_step'],
                min_actual_m=float(x[-1,obs.gate.idx[:2]].min()),min_ref_m=float(x[-1,obs.gate.idx[2:4]].min()),
                ea=r['first'],ea_step=r['decision_step'],ea_score=r['first_score']))
    assert max(diff)<3.e-5 and len(by)==8
    table(out/'pass_audit.csv',by)
    table(out/'shadow_ticks.csv',traces)
    for invalid in ('gap','invalid','nan'):
        obs=Observer(out);xx=data['la_S2'][0].numpy().copy();obs.tick(1,xx)
        if invalid=='invalid':xx[-1]=0
        if invalid=='nan':xx[0]=np.nan
        try:obs.tick(21 if invalid=='gap' else 11,xx)
        except ValueError:continue
        raise AssertionError(invalid)
    measured=[float(q['total_ms']) for q in csvread('study/measured_latency.csv')]
    summary=dict(stream_ticks=len(diff),cases=len(rows),max_abs_score_error=max(diff),
        policy_model_ms=np.percentile(delay,[50,95,99,100]).tolist(),online_original_ms=np.percentile(measured,[50,95,99,100]).tolist(),
        online_n=len(measured),above_5ms=sum(z>5 for z in delay),bad_input_rejected=True)
    print(summary)
    write(out/'checks.json',summary)
    memory(out,data)

@torch.inference_mode()
def memory(out,data):
    # Exchange only past StageMemory entries for the other member of a matched pair.
    # Preserve current input, original GRU state, weights and the full attention path.
    report=[]
    for model in ('old','warm','fresh'):
        net,_=load('R2M20',existing['R2M20'] if model=='old' else out/(model+'.pt'))
        for k,v in TIMES.items():
            h=v['matched']
            if v['split']!='validation' or not h:continue
            s=None;delta=v['delta20']
            for i in range(min(len(data[k]),len(data[h]))):
                xx=torch.stack((data[k][i],data[h][i]))
                y,t=net.step(xx,s)
                step=v['start']+10*i
                if i>0 and step>=round(v['physical_s']*200):
                    other=dict(s,stage_memory={q:z.flip(0) for q,z in s['stage_memory'].items()})
                    swapped,_=net.step(xx,other)
                    p=y['p_trav'][:,0];w=swapped['p_trav'][:,0]
                    report.append(dict(model=model,id=k,matched=h,family=v['family'],step=step,
                        different_prior=bool(delta and step>delta),pB=float(p[0]),pP=float(p[1]),
                        swapB=float(w[0]),swapP=float(w[1]),separation_gain=float((p[1]-p[0])-(w[1]-w[0])),
                        final=step+10>v['last200']))
                s=t
    table(out/'memory_pairs.csv',report)
    for m in ('old','warm','fresh'):
        a=[r['separation_gain'] for r in report if r['model']==m and r['final'] and r['different_prior']]
        print(m,len(a),np.median(a),min(a),max(a),sum(q>0 for q in a))

if __name__=='__main__':check(Path(sys.argv[1]))
