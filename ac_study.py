"""One fixed update schedule. No test, confirmation or DR64 ingestion."""
from ac_eval import *
from mm_policy import logit
from win_replay import measure
from collections import Counter
FIT=['new_c90_dev_k','new_c90_dev_m']+['continuous_dev08_0'+str(i) for i in range(1,5)]
HELD=['continuous_dev08_0'+str(i) for i in range(5,9)]
CK='mm90/tuned.pt'
CFG=dict(seed=216,epochs=10,lr=.000025,anchor=.15,clip=1.,weight_decay=.0001,
         source=CK,fit=FIT,held=HELD,method='matched prefix preservation + evidence margin',clock_hz=20)
def split(m):
    assert m['family'] in FIT+HELD
    return 'censored_controls' if m['source']!='G' else 'fit' if m['family'] in FIT else 'held'
def train(samples):
    torch.manual_seed(CFG['seed'])
    net,cp=load('R2M20',CK)
    counts=Counter((r['family'],r['label']) for r,*_ in samples)
    assert len(counts)==12 and len(samples)==39
    inp=[];target=[];w=[];mask=[];weight=[]
    for r,x,d,s in samples:
        valid=s[:,0]<r['cutoff']
        xx=x[valid];t=s[valid,0];sc=s[valid,1];p=r['label']=='P'
        inp.append(torch.as_tensor(xx,dtype=torch.float32))
        target.append(torch.tensor([logit(y) for y in sc]))
        v=xx[:,V]@r['normal']*1000
        u=s[valid,6:8]
        difficult=((u-v>10)|(np.diff(u,axis=0,prepend=u[:1])<-10)|(d[(t-r['start']).astype(int),1:]>=85)).any(1)
        if p:
            use=np.min(d[(t-r['start']).astype(int),1:],1)>=0
            ww=1.+difficult.astype(float)
        else:
            use=t>=r['evidence'] if r['evidence'] is not None else np.zeros(len(t),bool)
            ww=np.where(use & (use.cumsum()<=2),2.,1.)
        mask.append(torch.tensor(ww*use,dtype=torch.float32))
        weight.append(1/(12*counts[r['family'],r['label']]))
        w.append(1. if p else -1.)
    pad=torch.nn.utils.rnn.pad_sequence
    X=pad(inp,batch_first=True);L=torch.tensor(list(map(len,inp)))
    Z=pad(target,batch_first=True);M=pad(mask,batch_first=True);W=torch.tensor(weight)
    Y=torch.tensor(w)[:,None]
    opt=torch.optim.AdamW(net.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    curve=[]
    for epoch in range(CFG['epochs']+1):
        opt.zero_grad();net.eval() # keep dropout off, gradients on
        out=net(X,L);z=torch.logit(out['p_trav'].clamp(1e-6,1-1e-6))
        reg=(torch.nn.functional.smooth_l1_loss(z,Z,reduction='none')*out['valid']).sum(1)/L
        loss=(torch.nn.functional.softplus(1-Y*z)*M).sum(1)/M.sum(1).clamp_min(1)
        obj=((loss+CFG['anchor']*reg)*W).sum()
        curve.append(dict(epoch=epoch,total=obj.item(),anchor=(W*reg).sum().item(),
                          p=(W*loss*(Y[:,0]>0)).sum().item(),b=(W*loss*(Y[:,0]<0)).sum().item()))
        print(curve[-1],flush=True)
        if epoch<CFG['epochs']:
            obj.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),CFG['clip'],error_if_nonfinite=True);opt.step()
    table(A/'train.csv',curve)
    cp={k:cp[k] for k in ('feature_names','feature_groups','mean','std','sample_dt')}
    torch.save(dict(**cp,model=net.state_dict(),scope='DEVELOPMENT_ONLY',parent=sha(CK),schedule=CFG),A/'D2.pt')
def main(fit):
    cases=[r for f in ['initial','cd08'] for r in records(A/f)]
    samples=[r for r in cases if split(r[0])=='fit']
    if fit or '--calibrate' in sys.argv:
        write(A/'training.json',CFG)
        table(A/'split.csv',[dict(id=m['id'],family=m['family'],physical=m['physical_id'],use=split(m)) for m,*_ in cases])
        scores=[]
        for k in (16.,20.,25.,30.):
            rule=dict(C=read('mm90/locked.json'),residual=k)
            scores.append(dict(k=k,**stats([evaluate(r,'H',rule) for r in samples])))
        table(A/'H_calibration.csv',scores)
        best=min(scores,key=lambda h:(h['BP'],h['PB'],h['pre'],-h['timely'],-h['margin_all_B'],-h['k']))
        write(A/'policy.json',dict(C=rule['C'],residual=best['k']))
        if fit:train(samples)
    rule=read(A/'policy.json');net,_=load('R2M20',A/'D2.pt')
    rows=[];delay=[];diag=[];new=[]
    for rec in cases:
        m,x,d,s=rec
        alt=measure(net,'R2M20',torch.tensor(x,dtype=torch.float32))[0]
        new.extend(dict(id=m['id'],step=int(a[0]),C=a[1],D2=b) for a,b in zip(s,alt))
        for method in ['G','H','C','D1','D2']:
            stream=alt if method=='D2' else None
            r=evaluate(rec,method,rule,stream=stream,diagnostic=diag if method=='D1' else None)
            r['split']=split(m);rows.append(r)
            if m['source']=='G':
                for c,e in [(5,0),(5,20),(10,0),(10,20),(15,20)]:
                    delay.append(dict(compute=c,effect=e,split=r['split'],**evaluate(rec,method,rule,c,e,stream)))
    table(A/'scores.csv',new);table(A/'prefix.csv',diag)
    write(A/'events.json',rows)
    table(A/'episodes.csv',[{k:v for k,v in r.items() if k!='events'} for r in rows])
    base=[r for r in rows if r['source']=='G']
    assert all(r['prediction'] for r in base)
    for name,keys in [('summary',[]),('families',['family']),('materials',['material']),('gaps',['gap'])]:
        table(A/(name+'.csv'),group(base,['split','method']+keys))
    table(A/'delay.csv',group(delay,['split','method','compute','effect']))
    print((A/'summary.csv').read_text())
if __name__=='__main__':main('--fit' in sys.argv)
