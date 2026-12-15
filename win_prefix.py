"""One developmental intervention on Train: discourage premature low scores."""
from win_models import *
from win_replay import measure
from sim5090_falcon_foundation import ArmKinematics
from torch.nn import functional as F

def experiment(root):
    m=audit()
    data,t,pairs,(n,g)=tr.matched(m['attempts'])
    tb,vb=[list(tr.batches(data,pairs,s)) for s in ('train','validation')]
    mu,sd=tr.normalization([xx for x,_,_ in tb for xx in x],n,g)
    # Only original paired training IDs. Same prediction times, no terminal labels.
    # Penalize B overconfidence on P and on B before near-wall evidence.
    ids=sorted({r[key] for r in pairs if r['split']=='train' for key in ('passed','blocked')})
    assert len(ids)==115
    meta={r['id']:r for r in m['attempts']}
    seq=[data[k] for k in ids]
    lens=torch.tensor(list(map(len,seq)))
    batch=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True)
    mask=torch.zeros(batch.shape[:2],dtype=torch.bool)
    for i,k in enumerate(ids):
        r=meta[k];assert r['split']=='train'
        band=r['interaction'].get('first_2mm_s')
        if r['reference']=='B':assert band
        times=t[k]
        valid=times<band-1.e-7 if band else np.ones(len(times),dtype=bool)
        mask[i,:len(times)]=torch.tensor(valid)&(torch.arange(len(times))>=20)
    torch.manual_seed(tr.SEED)
    net=construct('R2M20',n,g,mu,sd)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    def penalty():
        logits=net(batch,lens)['logit']
        # Hinge at p=.5. No positive class target inferred from missing contact.
        return (F.relu(-logits)*mask).sum(1).div(mask.sum(1).clamp_min(1)).mean()
    curve=[]
    for epoch in range(31):
        if epoch:
            net.train();opt.zero_grad(set_to_none=True)
            loss=tr.evaluate(net,tb)+penalty()
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        net.eval()
        with torch.inference_mode():
            curve.append(dict(epoch=epoch,train_BCE=float(tr.evaluate(net,tb)),penalty=float(penalty()),validation_BCE=float(tr.evaluate(net,vb))))
    print(curve[-1],flush=True)
    out=root/'prefix';out.mkdir(exist_ok=False)
    path=out/'prefix.pt'
    torch.save(dict(model=net.state_dict(),method='R2-M',feature_names=n,feature_groups=g,mean=mu,std=sd,
        manifest_sha256=m['source_sha256'],sample_dt=.05,seed=tr.SEED,epochs=30,scope='DEVELOPMENT_ONLY_NO_POLICY'),path)
    table(out/'curve.csv',curve)
    net,cp=load('R2M20',path)
    with torch.inference_mode():
        y=net(batch,lens)['p_trav']
        pad_error=max(float((y[i,:len(x)]-net(x[None],lens[i:i+1])['p_trav'][0]).abs().max()) for i,x in enumerate(seq))
        assert pad_error<3e-5
    fk=ArmKinematics(ROOT/'source/g1.urdf')
    for k in [f'S{i}' for i in range(1,10)]:
        rows=api.rebuild(D/'online'/k/'200hz',read('online/'+k+'/protocol.json'),cp,fk)[10]
        data[k]=torch.from_numpy(np.stack([v for _,_,v in rows]))
    predictions={};delay=[];errs=[]
    for k,x in data.items():
        p,t,e=measure(net,'R2M20',x)
        predictions[k]=p;delay+=t;errs.append(e)
    write(out/'Prefix20.json',predictions)
    write(out/'identity.json',dict(file=path.as_posix(),sha256=sha(path),params=sum(t.numel() for t in net.parameters()),
        p50_ms=float(np.median(delay)),p95_ms=float(np.percentile(delay,95)),stream_batch=max(errs),
        train_ids=ids,pad_max_error=pad_error,masked_ticks=int(mask.sum())))
if __name__=='__main__':experiment(Path(sys.argv[1]))
