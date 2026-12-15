"""One fixed trust-region update to R2-M. No validation/online samples in loss."""
from mm_audit import *
import torch.nn.functional as F

def improve(out):
    data,pairs,n,g=inputs(audit())
    model,cp=load('R2M20',existing['R2M20'])
    torch.manual_seed(50900)
    ids=sorted(k for k,r in TIMES.items() if split(r)=='fit')
    assert len(ids)==95
    seq=[data[k] for k in ids]
    x=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True)
    lens=torch.tensor(list(map(len,seq)))
    with torch.no_grad():
        teacher=model(x,lens)
        z0=teacher['logit'];valid=teacher['valid']
    def norm(w):
        return w/w.sum(1,keepdim=True).clamp_min(1)
    motion=torch.zeros_like(z0);band=torch.zeros_like(z0);pre=torch.zeros_like(z0)
    matched=[]
    for p in pairs:
        k,h,j=p['blocked'],p['passed'],p['frame']
        if k not in ids or p['comparison']!='same_outer':continue
        v=TIMES[k];t=v['start']+j*10
        if not v['delta20'] or t<v['delta20']:continue
        for key in (h,k):
            a=ids.index(key)
            motion[a,j]=max(float(motion[a,j]),2 if (t+4)//4*4<v['cutoff'] else 1)
        matched.append(dict(block=k,positive=h,step=t))
    gap=np.array(read(out/'audit.json')['fixture_gap_mm'])
    for i,k in enumerate(ids):
        r=TIMES[k]
        for j,xx in enumerate(data[k].numpy()):
            t=r['start']+10*j
            if t<round(r['contact_s']*200):pre[i,j]=1
            if r['label']=='P' and t>=round(r['physical_s']*200):
                depth=min(xx[TIP]*1000-gap)
                if 80<=depth<=90:band[i,j]=1
    sign=torch.tensor([1 if TIMES[k]['label']=='P' else -1 for k in ids])[:,None]
    def balance(w):
        a=norm(w)
        families=defaultdict(list)
        for i,k in enumerate(ids):
            if w[i].sum()>0:families[TIMES[k]['label'],TIMES[k]['family']].append(i)
        cnt=Counter(y for y,f in families)
        for (y,f),ii in families.items():a[ii]/=len(ii)*cnt[y]*len(cnt)
        assert abs(float(a.sum())-1)<1.e-5
        return a
    W,U,T,H=map(balance,[motion,band,valid.float(),pre])
    table(out/'supervision.csv',[dict(id=k,step=TIMES[k]['start']+10*j,pair=float(W[i,j]),arrival=float(U[i,j]),anchor=float(T[i,j]),pre=float(H[i,j]))
                                  for i,k in enumerate(ids) for j in range(len(data[k]))])
    table(out/'pairs.csv',matched)
    # Penalize under-supported boundary margins, never push already confident scores to saturation.
    cfg=dict(seed=50900,epochs=12,lr=.000035,weight_decay=.0001,gradient_clip=1.,fit=ids,
             init=sha(existing['R2M20']),margin=2.,arrival_margin=.8,pre_cap=2.0,
             coef=[1,.25,.5,.05],band_mm=[80,90],sample_dt=.05)
    write(out/'training.json',cfg)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    logs=[]
    for epoch in range(cfg['epochs']+1):
        model.train();opt.zero_grad(set_to_none=True)
        z=model(x,lens)['logit']
        terms=[(W*F.relu(2-sign*z)).sum(),(U*F.relu(.8-z)).sum(),(T*(z-z0).square()).sum(),(H*F.relu(z.abs()-2)).sum()]
        loss=sum(a*b for a,b in zip(cfg['coef'],terms))
        logs.append(dict(epoch=epoch,loss=float(loss.detach()),**dict(zip(['pair','arrival','anchor','pre'],[q.item() for q in terms]))))
        if epoch<cfg['epochs']:
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    dst=out/'tuned.pt'
    torch.save(dict(model=model.state_dict(),method='R2-M',feature_names=n,feature_groups=g,mean=cp['mean'],std=cp['std'],
        manifest_sha256=cp['manifest_sha256'],sample_dt=.05,scope='90MM_DEVELOPMENT',seed=50900,epochs=12),dst)
    table(out/'training.csv',logs)
    model,_=load('R2M20',dst)
    scores={};lat=[];errors=[]
    for k,xx in data.items():
        scores[k],ms,e=measure(model,'R2M20',xx)
        lat+=ms;errors.append(e)
    write(out/'tuned_scores.json',scores)
    for k in ('S3','S4','S5','S6'):
        print(k,np.round(scores[k][-4:],4))
    with torch.no_grad():
        y=model(x,lens)['p_trav'].numpy()
        pad=max(float(abs(y[i,:len(data[k])]-scores[k]).max()) for i,k in enumerate(ids))
    assert pad<1.e-5
    write(out/'model.json',dict(checkpoint=sha(dst),steps=len(lat),params=sum(t.numel() for t in model.parameters()),
        model_ms=np.percentile(lat,[50,95,99,100]).tolist(),max_batch=max(errors),max_pad=pad,torch=str(torch.__version__)))
    print(logs[0],logs[-1])
if __name__=='__main__':improve(Path(sys.argv[1]))
