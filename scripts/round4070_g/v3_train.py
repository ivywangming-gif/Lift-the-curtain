"""Fixed R2-M development diagnostic. Balanced observed pairs, no padding or decision policy."""
from collections import defaultdict
from pathlib import Path
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
from sim5090_predictive_memory import canonicalize
from sim5090_expa_r5_models import make_model
from v3_manifest import table
from v3_features import read,write,sha

SEED=50900
EPOCHS=30

def normalization(train,names,groups):
    # Same reflection and tied arm moments as train_sim5090_expa_v2.normalization (Linux-only fcntl import).
    x=torch.cat([canonicalize(r,names,groups) for r in train]);mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1.e-4)
    left,right=([i for i,g in enumerate(groups) if g==side] for side in ('left','right'))
    both=torch.cat((x[:,left],x[:,right]));mu[left]=mu[right]=both.mean(0);sd[left]=sd[right]=both.std(0,unbiased=False).clamp_min(1.e-4)
    return mu,sd


def matched(rows):
    usable={r['id']:r for r in rows if r['usable']}
    schema=None;data={};times={};families={}
    for name,r in usable.items():
        assert r['mode']=='A1-Probe' and r['accounting']=='DEVELOPMENT_PROBE' and r['split'] in ('train','validation')
        assert families.setdefault(r['family'],r['split'])==r['split']
        path=r['history']['observations_path'];assert sha(path)==r['history']['observations_sha256']
        with np.load(path) as z:
            names=z['feature_names'].tolist();groups=z['feature_groups'].tolist()
            if schema is None:schema=(names,groups)
            assert schema==(names,groups) and len(names)==241
            x=torch.from_numpy(z['observations']);times[name]=z['timestamps']
            assert torch.all(x[:,-8:]==x[0,-8:]) and (z['phase']=='ADVANCE').all()
            data[name]=x
    pairs=[]
    for name,r in usable.items():
        if r['reference']!='B':continue
        ctrl=name.split('_')[0]+('_S2' if r['scene']=='H5' else '_S1')
        if ctrl not in usable:continue
        c=usable[ctrl];assert c['family']==r['family'] and c['reference']=='P'
        def outer(item):
            sc=read(Path(item['raw'])/'effective_scene.json')['asset']['scene_config']
            return [sc[k] for k in ('geometry','physics','topology','sheets')]
        assert outer(c)==outer(r)
        a=r['interaction']['first_2mm_s'];b=c['interaction']['first_10mm_s']
        if a is None or b is None:continue
        # Truth determines which existing prefix has independent evidence for supervised scoring ONLY.
        # The prediction stream itself receives every eligible frame. No future index is appended.
        for j,(t,u) in enumerate(zip(times[name],times[ctrl])):
            assert t==u
            if t+1.e-7<max(a,b):continue
            assert torch.equal(data[name][j,-8:],data[ctrl][j,-8:])
            pairs.append(dict(split=r['split'],family=r['family'],blocked=name,passed=ctrl,frame=j,stamp=t))
    # Additional Train-only PVC/mesh/rail histories have no same-material B.
    # At each already supported Train clock, add one same-length negative for
    # each available proxy positive. Rotate negatives without looking at scores.
    bins=defaultdict(list)
    for row in pairs:
        row["comparison"]="same_outer"
        if row["split"]=="train":
            bins[row["frame"]].append(row)
    proxies=sorted(k for k in usable if k.startswith("p_"))
    for step,(j,items) in enumerate(sorted(bins.items())):
        for offset,key in enumerate(proxies):
            r=usable[key]
            assert r["split"]=="train" and r["reference"]=="P"
            if j>=len(times[key]) or times[key][j]<r["interaction"]["first_10mm_s"]:
                continue
            neg=items[(step+offset)%len(items)]
            assert times[key][j]==neg["stamp"]
            assert torch.equal(data[key][j,-8:],data[neg["blocked"]][j,-8:])
            pairs.append(dict(neg,passed=key,comparison="train_proxy_cross_material"))
    return data,times,pairs,schema


def batches(data,pairs,split):
    # Every minibatch has identical clock length, balanced labels and no pad tokens.
    bins=defaultdict(list)
    for p in pairs:
        if p['split']==split:bins[p['frame']+1].append(p)
    for n,items in sorted(bins.items()):
        x=torch.stack([data[r[k]][:n] for r in items for k in ('blocked','passed')]);y=torch.tensor([0.,1.]*len(items))
        yield x,y,items


def evaluate(net,bins):
    terms=[]
    for x,y,_ in bins:
        # Constant available length, never an episode end time. Check this path against step() below.
        out=net(x,torch.full((len(x),),x.shape[1],dtype=torch.long))
        terms.append(F.binary_cross_entropy_with_logits(out['logit'][:,-1],y,reduction='none'))
    return torch.cat(terms).mean()


def stream(net,x):
    state=None;ys=[]
    for frame in x:
        out,state=net.step(frame.reshape(1,1,-1),state)
        ys.append(float(out['p_trav'][0,-1]))
    return np.array(ys)


def train(manifest,dest):
    torch.set_num_threads(1);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True)
    rows=read(manifest)['attempts'];data,times,pairs,(names,groups)=matched(rows)
    tb=list(batches(data,pairs,'train'));vb=list(batches(data,pairs,'validation'))
    if not tb or not vb:raise RuntimeError('Requires independently supervised matched Train and Validation')
    mu,sd=normalization([xx for x,_,_ in tb for xx in x],names,groups)
    net=make_model('R2-M',names,groups,mu,sd);count=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1.e-4);curve=[];started=time.perf_counter()
    for epoch in range(EPOCHS+1):
        if epoch:
            net.train();opt.zero_grad(set_to_none=True);loss=evaluate(net,tb);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        net.eval()
        with torch.no_grad():curve.append(dict(epoch=epoch,train_BCE=float(evaluate(net,tb)),validation_BCE=float(evaluate(net,vb))))
    dest.mkdir(exist_ok=False,parents=True);cp=dest/'r2m_dev.pt'
    torch.save(dict(model=net.state_dict(),method='R2-M',feature_names=names,feature_groups=groups,mean=mu,std=sd,
        manifest_sha256=sha(manifest),seed=SEED,epochs=EPOCHS,scope='DEVELOPMENT_ONLY_NO_POLICY'),cp)
    cold=make_model('R2-M',names,groups,mu,sd);cold.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['model']);cold.eval()
    pred={};gap=[];full=[]
    with torch.inference_mode():
        for key,x in data.items():
            y=stream(cold,x);pred[key]=y
            batched=cold(x[None],torch.tensor([len(x)]))['p_trav'][0].numpy()
            gap.append(float(abs(y-batched).max()))
            full.extend(dict(id=key,clock_s=float(t),score_P=float(v)) for t,v in zip(times[key],y))
        assert max(gap)<2.e-5
        first=next(iter(data));assert np.array_equal(pred[first],stream(cold,data[first]))
        # Same prefix after another independent episode, with no future or terminal token supplied.
        assert np.array_equal(pred[first][:10],stream(cold,data[first][:10]))
    for r in pairs:
        for k in ('passed','blocked'):r[k+'_score_P']=pred[r[k]][r['frame']]
        r['delta_P']=r['passed_score_P']-r['blocked_score_P']
    size={}
    for split in ('train','validation'):
        items=[p for p in pairs if p['split']==split];used=set(r[k] for r in items for k in ('passed','blocked'))
        size[split]=dict(independent_histories=sorted(used),outer_families=sorted({r['family'] for r in rows if r['id'] in used}),
            same_outer_clocks=sum(r['comparison']=='same_outer' for r in items),
            matched_clocks=len(items),mean_delta_P=float(np.mean([p['delta_P'] for p in items])))
    report=dict(architecture='sim5090_expa_r5_models.make_model(R2-M)',n_parameters=count,seed=SEED,epochs=EPOCHS,scope='Development only, no thresholds or online decisions',
        optimizer="AdamW",lr=.001,weight_decay=1.e-4,grad_clip=1.,device="cpu",threads=1,
        checkpoint=cp.name,sha256=sha(cp),elapsed_s=time.perf_counter()-started,counts=size,loss=[curve[0],curve[-1]],
        max_stream_vs_batch=max(gap),state_reset_and_prefix_verified=True,normalization='Train only, matched clocks',
        exclusions=sorted(set(data)-{p[k] for p in pairs for k in ('passed','blocked')}))
    table(dest/'loss.csv',curve);table(dest/'scores.csv',full);table(dest/'equal_time_pairs.csv',pairs);write(dest/'diagnostics.json',report);print(report)
if __name__=='__main__':train(Path(sys.argv[1]),Path(sys.argv[2]))
