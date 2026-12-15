"""CPU-only paired, evidence-aware optimization at 20 Hz. No held-out scores used for fitting."""
from win_models import *
from win_replay import measure,chunks
from ea_observer import Gate
from collections import Counter,defaultdict
from sim5090_falcon_foundation import ArmKinematics
import torch.nn.functional as F

TIMES=read('study/streams/times.json')
A=dict(V2['policy'],travel_m=.15,follow_m=.003,support='none')
del A['first_pass_frame']
GRID=[dict(A,support='motion',block_below=b,drop_above=d) for b in (.15,.35) for d in (.08,.04)]
# Every fourth of 17 full matched Train families, starting with the fourth.
full=sorted(f for f,c in Counter(v['family'] for v in TIMES.values() if v['split']=='train').items() if c==6)
reserved=full[3::4]
def split(v):
    return 'rule' if v['family'] in reserved and v['split']=='train' else ('fit' if v['split']=='train' else v['split'])

def inputs(m):
    data,t,pairs,(n,g)=tr.matched(m['attempts'])
    _,cp=load('R2M20',existing['R2M20'])
    assert cp['feature_names']==n and cp['feature_groups']==g
    fk=ArmKinematics(ROOT/'source/g1.urdf')
    for k,r in TIMES.items():
        if r['split']=='online':
            obs=api.rebuild(D/'online'/k/'200hz',read('online/'+k+'/protocol.json'),cp,fk,r['cutoff'],(10,))[10]
            data[k]=torch.from_numpy(np.stack([v for _,_,v in obs]))
            t[k]=np.array([s*.005 for s,_,_ in obs])
        else:
            raw=chunks(D/'episodes'/k/'200hz')['step']
            assert (raw[0],raw[-1])==(r['start'],r['last200'])
        assert np.array_equal(np.rint(t[k]*200),r['start']+10*np.arange(len(data[k])))
        assert 0<=r['last200']-round(t[k][-1]*200)<10 and r['last200']<=r['cutoff']
    assert set(data)==set(TIMES) and len(data)==154
    return data,pairs,n,g

def support(data,pairs,n,out):
    # The old and new diagnostics are computed on the SAME paired times.
    old=Counter();new=defaultdict(set);audit_rows=[]
    for p in pairs:
        if p['split']!='train':continue
        k,h,i=p['blocked'],p['passed'],p['frame']
        old[k]+=1;old[h]+=1
        v=TIMES[k]
        assert split(v) in ('fit','rule')
        distinct=v.get('delta20') is not None and v['start']+10*i>=v['delta20']
        keep=distinct and p['comparison']=='same_outer' and split(v)=='fit'
        audit_rows.append(dict(**p,part=split(v),after_difference=distinct,kept=keep))
        if keep:
            assert split(TIMES[h])=='fit'
            new[k].add(i);new[h].add(i)
    table(out/'original_pairs.csv',audit_rows)
    ids=sorted(k for k,v in TIMES.items() if split(v)=='fit')
    x=torch.nn.utils.rnn.pad_sequence([data[k] for k in ids],batch_first=True)
    lens=torch.tensor([len(data[k]) for k in ids])
    y=torch.tensor([float(TIMES[k]['label']=='P') for k in ids])[:,None]
    weights=[];records=[]
    for k,v in TIMES.items():
        if v['split']!='train':continue
        pos=v['label']=='P'
        ticks=v['start']+10*np.arange(len(data[k]))
        moving=data[k][:,[n.index(side+'/delta/x') for side in ('left','right')]].min(1).values.numpy()
        # Positive follow-through only after independent deformation and 10 cm bilateral motion.
        follow=np.flatnonzero((ticks>=round(v['physical_s']*200))&(moving>=.10)) if pos else []
        w=np.zeros(len(ticks))
        if k in ids:
            if new[k]:
                ordered=sorted(new[k])
                w[ordered]=[2 if ((ticks[i]+4)//4)*4<v['cutoff'] else 1 for i in ordered]
                w/=w.sum()
            if len(follow):
                w[follow]+=1/len(follow)
            if w.sum():w/=w.sum()
        records.append(dict(id=k,part=split(v),family=v['family'],label=v['label'],old_n=old[k],old_mass=old[k]/338,
            pair_frames=len(new[k]),follow_frames=len(follow) if k in ids else 0,active=bool(w.sum()),weight=0.))
        weights.append((k,w))
    # Each class gets half. Equal active families within class, then equal active histories.
    w=torch.zeros(x.shape[:2])
    per=Counter((r['label'],r['family']) for r in records if r['active'])
    nf=Counter(c for c,f in per)
    for r,(k,a) in zip(records,weights):
        if not r['active']:continue
        c,f=r['label'],r['family']
        r['weight']=.5/nf[c]/per[c,f]
        w[ids.index(k),:len(a)]=torch.from_numpy(a)*r['weight']
    assert abs(float((w*y).sum())-.5)<1.e-6 and abs(float(w.sum())-1)<1.e-6
    table(out/'weights.csv',records)
    table(out/'mask.csv',[dict(id=k,frame=j+1,w=float(w[i,j])) for i,k in enumerate(ids) for j in range(len(data[k])) if w[i,j]>0])
    return ids,x,lens,y,w

def stage_a(data,n,out):
    from win_decisions import apply,metrics
    p=read('study/streams/R2M20.json')
    rows=[]
    for k,v in TIMES.items():
        g=Gate(n,A)
        for i,s in enumerate(p[k]):g.tick(v['start']+i*10,s,data[k][i].numpy())
        rows.append(dict(**v,opportunity=g.opportunity,**apply(v,g.commit or {}),hz=20))
    table(out/'stage_a.csv',rows)
    print('A',metrics([r for r in rows if r['split']=='validation']),flush=True)

def train(out):
    out.mkdir(exist_ok=False)
    m=audit()
    data,pairs,n,g=inputs(m)
    stage_a(data,n,out)
    ids,x,lens,y,w=support(data,pairs,n,out)
    write(out/'design.json',dict(seed=tr.SEED,reserved=reserved,gate=A,grid=GRID,
        split={k:split(v) for k,v in TIMES.items()},selection='FP,FR,-executable_correct,-post_evidence_B,-lead_total,grid_index'))
    for mode,lr,epochs in [('warm',.00010,16),('fresh',.001,30)]:
        torch.manual_seed(tr.SEED)
        if mode=='warm':
            net,cp=load('R2M20',existing['R2M20']);mu,sd=cp['mean'],cp['std']
        else:
            mu,sd=tr.normalization([data[k] for k in ids],n,g)
            net=construct('R2M20',n,g,mu,sd)
        assert sum(a.numel() for a in net.parameters())==195457
        opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001)
        curve=[]
        for epoch in range(epochs+1):
            net.train()
            opt.zero_grad(set_to_none=True)
            outp=net(x,lens)
            assert (w[~outp['valid']]==0).all()
            logits=outp['logit']
            terms=w*F.binary_cross_entropy_with_logits(logits,y.expand_as(logits),reduction='none')
            loss=terms.sum()
            curve.append(dict(epoch=epoch,lr=lr,loss=loss.item(),positive=2*(terms*y).sum().item(),negative=2*(terms*(1-y)).sum().item()))
            if epoch<epochs:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
        table(out/(mode+'_train.csv'),curve)
        print(mode,curve[-1],flush=True)
        path=out/(mode+'.pt')
        torch.save(dict(model=net.state_dict(),method='R2-M',feature_names=n,feature_groups=g,
            mean=mu,std=sd,seed=tr.SEED,epochs=epochs,sample_dt=.05,scope='EA_V3_SHADOW_ONLY',
            manifest_sha256=m['source_sha256'],init_sha256=sha(existing['R2M20']) if mode=='warm' else None),path)
        model,_=load('R2M20',path)
        probs={};lat=[];err=[]
        for k,obs in data.items():
            probs[k],ms,e=measure(model,'R2M20',obs)
            lat+=ms;err.append(e)
        with torch.inference_mode():
            padded=model(x,lens)['p_trav']
            pad=max(float(np.max(np.abs(padded[i,:len(data[k])].numpy()-probs[k]))) for i,k in enumerate(ids))
            assert pad<3.e-5
        write(out/(mode+'_scores.json'),probs)
        write(out/(mode+'_id.json'),dict(sha256=sha(path),ms=np.percentile(lat,[50,95,99,100]).tolist(),
            steps=len(lat),max_diff=max(err),max_pad_diff=pad,torch=str(torch.__version__),numpy=np.__version__))

if __name__=='__main__':train(Path(sys.argv[1]))
