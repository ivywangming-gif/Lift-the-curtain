"""M0-M6 V2: retain every legal sample in variable-length frozen histories."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from run_sim5090_v1 import ROOT, OUTPUT, read, sha, write
from run_gru_ts2vec_exploratory import (GRUEncoder, DilatedCNNEncoder, SequenceClassifier,
    augmentation_view, ordinary_supcon, matched_supcon,
    set_seed)
from sim5090_observation import e1_bilateral
from if_else_baseline import Reference, load_thresholds

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'
METHODS = ('M0','M1','M2','M3','M4','M5','M6')
VIEWS = ('Left only','Right only','Left+Right','Left+Right+Body','Time-order permutation')
TARGETS = ('left','right','overall')
HIDDEN, SSL_EPOCHS, EPOCHS = 48, 20, 80


class LengthAwareCNN(DilatedCNNEncoder):
    def forward(self,x,lengths):
        # Run the unchanged CNN on real samples: GroupNorm must not see padding.
        result = x.new_zeros((len(x),x.shape[1],self.hidden))
        for length in lengths.unique():
            n = int(length)
            ids = torch.where(lengths==length)[0]
            encoded = super().forward(x[ids,:n],lengths[ids])
            result[ids] = F.pad(encoded,(0,0,0,x.shape[1]-n))
        return result


def variable_hierarchical_loss(a,b,lengths):
    # A pooled tail may contain padding only; mask before max-pooling too.
    from run_gru_ts2vec_exploratory import nt_xent_pooled,masked_mean,TEMPERATURE
    def temporal(x,y):
        if len(x)<2:
            return x.sum()*0.
        batch,steps = x.shape[:2]
        valid = torch.arange(steps,device=x.device)[None,:]<lengths[:,None]
        bb = torch.arange(batch,device=x.device)
        tt = torch.arange(steps,device=x.device)
        allowed = ((bb[:,None,None,None]!=bb[None,None,:,None])|
            (tt[None,:,None,None]==tt[None,None,None,:]))
        allowed = allowed&valid[:,:,None,None]&valid[None,None,:,:]
        similarity = torch.einsum('btd,usd->btus',F.normalize(x,dim=-1,eps=1e-8),
            F.normalize(y,dim=-1,eps=1e-8))
        logits = similarity.masked_fill(~allowed,-torch.inf).reshape(batch*steps,batch*steps)/TEMPERATURE
        anchors = valid.reshape(-1)
        target = torch.arange(batch*steps,device=x.device)[anchors]
        return .5*(F.cross_entropy(logits[anchors],target)+
            F.cross_entropy(logits.T[anchors],target))
    total,levels = a.sum()*0.,0
    while True:
        total = total+.5*temporal(a,b)
        total = total+.5*nt_xent_pooled(masked_mean(a,lengths),masked_mean(b,lengths),TEMPERATURE)
        levels += 1
        if int(lengths.max())<=1:
            break
        valid = torch.arange(a.shape[1],device=a.device)[None,:]<lengths[:,None]
        def pool(value):
            pooled = F.max_pool1d(value.masked_fill(~valid[:,:,None],-torch.inf).transpose(1,2),
                2,2,ceil_mode=True).transpose(1,2)
            new_valid = torch.arange(pooled.shape[1],device=a.device)[None,:]<((lengths+1)//2)[:,None]
            return pooled.masked_fill(~new_valid[:,:,None],0.)
        a,b = pool(a),pool(b)
        lengths = (lengths+1)//2
    return total/levels


def metrics(y, p, decisions):
    known = y >= 0
    y, p, d = y[known], p[known], decisions[known]
    pos, neg, covered = y==1, y==0, d>=0
    tp,tn,fp,fn = [int(v.sum()) for v in (pos&(d==1),neg&(d==0),neg&(d==1),pos&(d==0))]
    def ratio(a,b):
        return float(a/b) if b else None
    positive, negative = int(pos.sum()), int(neg.sum())
    bins = []
    bin_index = np.minimum((p*10).astype(int),9)
    for index in range(10):
        ix = bin_index==index
        if ix.any():
            bins.append(float(ix.mean())*abs(float(p[ix].mean()-y[ix].mean())))
    return dict(n=len(y),tp=tp,tn=tn,fp=fp,fn=fn,uncertain=int((~covered).sum()),
        passable=positive,blocked=negative,false_pass=ratio(fp,negative),false_reject=ratio(fn,positive),
        passable_recall=ratio(tp,positive),blocked_recall=ratio(tn,negative),coverage=float(covered.mean()),
        balanced_accuracy=.5*(tp/positive+tn/negative) if positive and negative else None,
        conditional_balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)) if tp+fn and tn+fp else None,
        brier=float(np.mean((p-y)**2)),ece=float(sum(bins)))


def calibrate(y,p):
    best = None
    for low in np.linspace(0,1,51):
        for high in np.linspace(low,1,51):
            d = np.where(p>=high,1,np.where(p<low,0,-1))
            m = metrics(y,p,d)
            if m['false_pass'] is None or m['false_reject'] is None:
                raise ValueError('Both calibration classes required')
            if m['false_pass']>.05+1e-12 or m['false_reject']>.05+1e-12:
                continue
            key = (m['coverage'],m['balanced_accuracy'],-abs(high-low))
            if best is None or key>best[0]:
                best = (key,float(low),float(high),m)
    if best is None:
        return dict(low=-1.,high=2.,status='ABSTAIN_ALL_NO_FEASIBLE_CALIBRATION_POINT')
    return dict(low=best[1],high=best[2],status='CALIBRATION_EMPIRICAL_5PCT_CAP_NOT_A_POPULATION_GUARANTEE',
        calibration_metrics=best[3])


def resource_check():
    import psutil
    from run_sim5090_v1 import gpu_memory
    sample = dict(gpu_mib=gpu_memory(),rss_mib=psutil.Process().memory_info().rss/1024**2,
        available_ram_mib=psutil.virtual_memory().available/1024**2,
        torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
    if sample['gpu_mib']>=24576 or sample['rss_mib']>=36864 or sample['available_ram_mib']<4096:
        raise RuntimeError('GLOBAL_RESOURCE_LIMIT:'+json.dumps(sample))
    return sample


def load_data(cohort):
    observations = []
    for e in cohort['episodes']:
        path = ROOT/e['metadata_path']
        if sha(path)!=e['metadata_sha256'] or sha(path.parent/'observations.npz')!=e['observations_sha256']:
            raise ValueError('Frozen cohort bytes changed')
        with np.load(path.parent/'observations.npz',allow_pickle=False) as raw:
            observations.append({k:raw[k] for k in raw.files})
    lengths = np.array([len(a['timestamps']) for a in observations],np.int64)
    names,groups = observations[0]['feature_names'],observations[0]['feature_groups']
    if not all(np.array_equal(a['feature_names'],names) for a in observations):
        raise ValueError('Feature whitelist differs across episodes')
    x = np.zeros((len(observations),int(lengths.max()),len(names)),np.float32)
    valid = np.zeros(x.shape,bool)
    for i,a in enumerate(observations):
        x[i,:lengths[i]] = a['observations']
        valid[i,:lengths[i]] = a['validity']
    y = np.array([[1 if e['labels'][t]=='PASSABLE' else 0 if e['labels'][t]=='BLOCKED' else -1
        for t in TARGETS] for e in cohort['episodes']])
    roles = {r:np.array([i for i,e in enumerate(cohort['episodes']) if e['split']==r],int)
        for r in ('train','validation','calibration','test')}
    train = roles['train']
    count = valid[train].sum((0,1)).clip(1)
    mean = (x[train]*valid[train]).sum((0,1))/count
    std = np.sqrt((((x[train]-mean)*valid[train])**2).sum((0,1))/count).clip(1e-6)
    z = np.where(valid, np.clip((x-mean)/std,-10,10), 0).astype(np.float32)
    return x,valid,z,y,roles,observations,groups,mean,std,lengths


def selected_inputs(z,valid,groups,view,episodes,lengths):
    allowed = {'left'} if view=='Left only' else {'right'} if view=='Right only' else (
        {'left','right'} if view=='Left+Right' else {'left','right','body'})
    selected = np.array([g in allowed for g in groups])
    x = np.concatenate([z[:,:,selected],valid[:,:,selected].astype(np.float32)],axis=-1)
    if view=='Time-order permutation':
        for i,e in enumerate(episodes):
            rng = np.random.default_rng(int(e['observations_sha256'][:8],16))
            x[i,:lengths[i]] = x[i,rng.permutation(lengths[i])]
    return x


def model(kind,dim):
    encoder = GRUEncoder(dim,HIDDEN) if kind=='GRU' else LengthAwareCNN(dim,HIDDEN)
    result = SequenceClassifier(encoder,HIDDEN)
    result.head = nn.Linear(HIDDEN,3)
    return result.to('cuda')


def predict(model_,x,lengths):
    values = []
    model_.eval()
    with torch.no_grad():
        for start in range(0,len(x),16):
            batch = torch.from_numpy(x[start:start+16]).cuda()
            ll = torch.from_numpy(lengths[start:start+16]).cuda()
            values.append(model_(batch,ll)[0].sigmoid().cpu().numpy())
    return np.concatenate(values)


def ssl_state(kind,x,lengths,seed,cache):
    if cache.exists():
        journal = read(cache.with_suffix('.json'))
        if (sha(cache)!=journal['sha256'] or journal['seed']!=seed or journal['training_episodes']!=len(x)
                or journal['actual_lengths']!=lengths.tolist()):
            raise ValueError('Pretraining cache integrity failed')
        return torch.load(cache,map_location='cpu',weights_only=True)['state']
    started = time.monotonic()
    set_seed(seed)
    model_ = model(kind,x.shape[-1])
    params = list(model_.encoder.parameters())+list(model_.projector.parameters())
    optimizer = torch.optim.AdamW(params,lr=.001,weight_decay=.01)
    rng = np.random.default_rng(seed)
    curve = []
    # Validity masks are never perturbed by sensor-noise augmentation.
    channels = np.flatnonzero(x[:,:,x.shape[-1]//2:].any(axis=(0,1)))
    for epoch in range(SSL_EPOCHS):
        losses = []
        permutation = rng.permutation(len(x))
        for start in range(0,len(x),8):
            ids = permutation[start:start+8]
            if len(ids)<2:
                continue
            a,b = [torch.from_numpy(augmentation_view(x[ids],lengths[ids],seed+epoch*7919+start+delta,channels)).cuda()
                for delta in (11,29)]
            ll = torch.from_numpy(lengths[ids]).cuda()
            optimizer.zero_grad()
            loss = variable_hierarchical_loss(model_.projector(model_.encoder(a,ll)),
                model_.projector(model_.encoder(b,ll)),ll)
            if not torch.isfinite(loss):
                raise FloatingPointError('NONFINITE_SELF_SUPERVISED_LOSS')
            loss.backward()
            nn.utils.clip_grad_norm_(params,5.)
            optimizer.step()
            losses.append(float(loss.detach()))
        curve.append(dict(epoch=epoch,loss=float(np.mean(losses)),resource=resource_check()))
    state = {k:v.detach().cpu() for k,v in model_.encoder.state_dict().items()}
    torch.save(dict(state=state,curve=curve,seed=seed,training_episodes=len(x),
        wall_seconds=time.monotonic()-started),cache)
    write(cache.with_suffix('.json'),dict(sha256=sha(cache),seed=seed,training_episodes=len(x),
        actual_lengths=lengths.tolist()))
    return state


def fit(method,x,y,roles,cohort,seed,cache,lengths):
    set_seed(seed)
    kind = 'GRU' if method in ('M1','M3','M4') else 'CNN'
    state = None
    if method!='M1':
        state = ssl_state(kind,x[roles['train']],lengths[roles['train']],seed,cache)
    supervised_started = time.monotonic()
    set_seed(seed)
    model_ = model(kind,x.shape[-1])
    if state is not None:
        model_.encoder.load_state_dict(state)
    optimizer = torch.optim.AdamW(model_.parameters(),lr=.001,weight_decay=.01)
    pair_map = {(p['a'],p['b']):p['kind'] for p in cohort['matched_pairs']}
    rng = np.random.default_rng(seed)
    best, best_loss, curve = None,float('inf'),[]
    for epoch in range(EPOCHS):
        model_.train()
        losses, pair_counts = [],[0,0]
        order = rng.permutation(roles['train'])
        for start in range(0,len(order),16):
            ids = order[start:start+16]
            xx = torch.from_numpy(x[ids]).cuda()
            yy = torch.from_numpy(y[ids].astype(np.float32)).cuda()
            ll = torch.from_numpy(lengths[ids]).cuda()
            optimizer.zero_grad()
            logits,representation,_ = model_(xx,ll)
            mask = yy>=0
            loss = F.binary_cross_entropy_with_logits(logits[mask],yy[mask])
            if method in ('M4','M5'):
                local = []
                for a in range(len(ids)):
                    for b in range(a+1,len(ids)):
                        key = (cohort['episodes'][ids[a]]['run_id'],cohort['episodes'][ids[b]]['run_id'])
                        kind_ = pair_map.get(key) or pair_map.get(key[::-1])
                        if kind_:
                            local.append((a,b,kind_))
                contrastive,np_,nn_ = matched_supcon(model_.projector(representation),local)
                pair_counts[0] += np_; pair_counts[1] += nn_
                loss = loss+.1*contrastive
            elif method=='M6':
                # Same CNN, projection head and pretraining as M5; only pair rule differs.
                pattern = (yy[:,0]+2*yy[:,1]+4*yy[:,2]).long()
                contrastive,_ = ordinary_supcon(model_.projector(representation),pattern,.2)
                loss = loss+.1*contrastive
            if not torch.isfinite(loss):
                raise FloatingPointError('NONFINITE_SUPERVISED_LOSS')
            loss.backward()
            nn.utils.clip_grad_norm_(model_.parameters(),5.)
            optimizer.step()
            losses.append(float(loss.detach()))
        p = predict(model_,x[roles['validation']],lengths[roles['validation']])
        val_y = y[roles['validation']]
        val_loss = float(-(val_y*np.log(p.clip(1e-7,1-1e-7))+(1-val_y)*np.log((1-p).clip(1e-7,1-1e-7))).mean())
        curve.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation_bce=val_loss,
            matched_positive_pairs=pair_counts[0],matched_negative_pairs=pair_counts[1],resource=resource_check()))
        if val_loss<best_loss:
            best_loss = val_loss
            best = {k:v.detach().cpu().clone() for k,v in model_.state_dict().items()}
    model_.load_state_dict(best)
    return model_,curve,time.monotonic()-supervised_started


def evaluate(y,p,roles,episodes,thresholds):
    d = np.stack([np.where(p[:,j]>=thresholds[j]['high'],1,np.where(p[:,j]<thresholds[j]['low'],0,-1))
        for j in range(3)],axis=1)
    rows = []
    for role,ids in roles.items():
        for j,target in enumerate(TARGETS):
            rows.append(dict(split=role,target=target,**metrics(y[ids,j],p[ids,j],d[ids,j])))
    per_scene = []
    for sid in sorted({episodes[i]['scene_id'] for i in roles['test']}):
        ids = np.array([i for i in roles['test'] if episodes[i]['scene_id']==sid])
        for j,target in enumerate(TARGETS):
            per_scene.append(dict(scene_id=sid,target=target,**metrics(y[ids,j],p[ids,j],d[ids,j])))
    ids = roles['test']
    discriminative = ids[(y[ids,0]!=y[ids,1])&(y[ids,0]>=0)&(y[ids,1]>=0)]
    choices = np.argmax(p[discriminative,:2],axis=1)
    covered = d[discriminative,choices]==1
    choice = dict(discriminative_test_episodes=len(discriminative),covered=int(covered.sum()),
        correct=int((y[discriminative,choices][covered]==1).sum()),
        accuracy=float((y[discriminative,choices][covered]==1).mean()) if covered.any() else None,
        reason='No asymmetric outcome evidence' if not len(discriminative) else None)
    groups = sorted({episodes[i]['group'] for i in ids})
    boot = []
    rng = np.random.default_rng(5090)
    for _ in range(500):
        selected = rng.choice(groups,len(groups),replace=True)
        sample = np.concatenate([ids[[episodes[i]['group']==g for i in ids]] for g in selected])
        score = metrics(y[sample,2],p[sample,2],d[sample,2])['balanced_accuracy']
        if score is not None:
            boot.append(score)
    uncertainty = dict(test_configurations=len(groups),unit='whole physical configuration',bootstrap_replicates=500,
        valid_two_class_bootstrap_replicates=len(boot),
        balanced_accuracy_95pct=np.quantile(boot,[.025,.975]).tolist() if boot and len(groups)>=4 else None,
        interval_status='EXPLORATORY' if len(groups)>=4 else 'INSUFFICIENT_INDEPENDENT_TEST_GROUPS',
        scope='Exploratory configuration bootstrap conditional on resamples containing both classes; '
            'single-class resamples have undefined balanced accuracy and are omitted. '
            'Very few independent test groups limit interpretation.')
    risk = []
    for radius in np.linspace(0,.5,11):
        dd = np.where(p[ids,2]>=.5+radius,1,np.where(p[ids,2]<.5-radius,0,-1))
        mm = metrics(y[ids,2],p[ids,2],dd)
        risk.append(dict(radius=float(radius),coverage=mm['coverage'],false_pass=mm['false_pass'],
            false_reject=mm['false_reject'],selected_operating_point=False))
    return dict(metrics=rows,per_scene=per_scene,choice=choice,uncertainty=uncertainty,risk_coverage=risk,
        decisions=d.tolist())


def frozen_e1(observations,view):
    reference_path = OUT/'e1_adapter_diagnostic01.json'
    frozen = read(reference_path)
    for name,digest in frozen['reference_hashes'].items():
        if sha(OUT/'g1'/name/'synchronized_bilateral_diagnostic.npz')!=digest:
            raise ValueError('Frozen EMPTY reference changed')
    refs = {side:Reference(side,tuple(frozen['reference_hashes']),v['progress_m'],np.array(v['effort_mean']),v['tracking_rms'])
        for side,v in frozen['references'].items()}
    thresholds = load_thresholds(ROOT/'configs/proprioceptive_thresholds.json')
    p,d = [],[]
    for obs in observations:
        obs = dict(obs)
        if view=='Time-order permutation':
            # Same deterministic time permutation as neural methods, preserving actual timestamp grid.
            # source hash is supplied by main, avoiding any labels in the permutation seed.
            perm = np.random.default_rng(obs.pop('_permutation_seed')).permutation(len(obs['timestamps']))
            obs['observations'] = obs['observations'][perm]
        result = e1_bilateral(obs,refs,thresholds)
        if view=='Left only':
            result['right'] = 'UNCERTAIN'
        if view=='Right only':
            result['left'] = 'UNCERTAIN'
        result['overall'] = ('RESPONSIVE' if 'RESPONSIVE' in (result['left'],result['right']) else
            'BLOCKED' if result['left']==result['right']=='BLOCKED' else 'UNCERTAIN')
        d.append([{'RESPONSIVE':1,'BLOCKED':0,'UNCERTAIN':-1}[result[t]] for t in TARGETS])
        p.append([{'RESPONSIVE':1.,'BLOCKED':0.,'UNCERTAIN':.5}[result[t]] for t in TARGETS])
    return np.array(p),np.array(d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',required=True,type=Path)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    parser.add_argument('--views',nargs='+',choices=VIEWS,default=list(VIEWS))
    args = parser.parse_args()
    lock = (OUTPUT/'campaign.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cohort = read(args.cohort)
    if len(cohort['episodes'])<120:
        raise ValueError('Refuse a method ranking below 120 actual complete episodes')
    frozen_contract = ROOT/'research/round4070_comprehensive_traversability/sim5090_v2/COMMON_OBSERVATION_CONTRACT_V1.json'
    if sha(Path(__file__).with_name('sim5090_observation.py'))!=read(frozen_contract)['adapter_sha256']:
        raise ValueError('Frozen common observation adapter changed')
    if (sha(Path(__file__).with_name('if_else_baseline.py'))!='7c264b68f74df161e3d317ed858acba0f91daef888da9c25f7600414d62fefb2'
            or sha(ROOT/'configs/proprioceptive_thresholds.json')!='7970fff8fafbf17a947585c4dfeee235a6807be88d048d3df17c329c5dd3ddf7'):
        raise ValueError('Frozen E1 changed')
    run = args.run.resolve()
    run.mkdir(parents=True,exist_ok=True)
    config = dict(cohort_sha256=sha(args.cohort),source_sha256=sha(__file__),
        reused_encoder_loss_source_sha256=sha(Path(__file__).with_name('run_gru_ts2vec_exploratory.py')),
        hidden=HIDDEN,ssl_epochs=SSL_EPOCHS,supervised_epochs=EPOCHS,seeds=cohort['training_seeds'],
        learning_rate=.001,weight_decay=.01,gradient_clip=5.,ssl_batch=8,supervised_batch=16,
        validation='Best validation BCE within common 80-epoch budget',
        calibration='Per-target empirical false-pass/false-reject <=5%; maximize calibration coverage; test never tunes thresholds',
        frozen_e1_sha256=sha(Path(__file__).with_name('if_else_baseline.py')),
        frozen_thresholds_sha256=sha(ROOT/'configs/proprioceptive_thresholds.json'),
        frozen_reference_sha256=sha(OUT/'e1_adapter_diagnostic01.json'),
        observation_adapter_sha256=sha(Path(__file__).with_name('sim5090_observation.py')),
        torch_version=torch.__version__,cuda_version=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0),
        cohort_status=cohort['status'],M6='Same CNN/pretraining/projector as M5; Ordinary SupCon replaces matched pairs',
        execution_version='SIM5090_SCREENING_V2_VARIABLE_LENGTH',
        history='All legal samples retained; no resampling/truncation. Actual lengths in GRU, '
            'CNN GroupNorm, pooling, loss, prediction and time permutation; E1 uses original arrays.',
        previous_training_source_sha256=sha(Path(__file__).with_name('train_sim5090_screening.py')))
    manifest = run/'training_manifest.json'
    if manifest.exists() and read(manifest)!=config:
        raise ValueError('Training contract changed; use a new version')
    if not manifest.exists():
        write(manifest,config)
        archive = run/'source_snapshot'
        archive.mkdir()
        for name in ('train_sim5090_screening_v2.py','train_sim5090_screening.py',
                'run_gru_ts2vec_exploratory.py','sim5090_observation.py'):
            shutil.copyfile(Path(__file__).with_name(name),archive/name)
    torch.set_num_threads(1)
    x,valid,z,y,roles,observations,groups,mean,std,lengths = load_data(cohort)
    normalization = run/'train_only_normalization.npz'
    if normalization.exists():
        with np.load(normalization,allow_pickle=False) as stored:
            if (not np.array_equal(stored['mean'],mean) or not np.array_equal(stored['std'],std)
                    or not np.array_equal(stored['actual_lengths'],lengths)):
                raise ValueError('Train-only normalization changed')
    else:
        np.savez_compressed(normalization,mean=mean,std=std,actual_lengths=lengths)
    for e,obs in zip(cohort['episodes'],observations):
        obs['_permutation_seed'] = int(e['observations_sha256'][:8],16)
    for view in args.views:
        xx = selected_inputs(z,valid,groups,view,cohort['episodes'],lengths)
        slug = view.lower().replace(' ','_').replace('+','_')
        for method in args.methods:
            for seed in ([0] if method=='M0' else cohort['training_seeds']):
                folder = run/f'{method}_{slug}_{seed}'
                if (folder/'result.json').exists():
                    existing = read(folder/'result.json')
                    if existing['status']=='EXPLORATORY_EVALUATED':
                        if existing['training_manifest_sha256']!=sha(manifest):
                            raise ValueError('Model result belongs to a different cohort/contract')
                        for name,digest in existing['artifact_sha256'].items():
                            if sha(folder/name)!=digest:
                                raise ValueError('Model artifact changed: '+name)
                    continue
                folder.mkdir(exist_ok=True)
                write(run/'checkpoint.json',dict(status='RUNNING',method=method,view=view,seed=seed,
                    training_manifest_sha256=sha(manifest)))
                started = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                if method=='M0':
                    inference_started = time.monotonic()
                    pp,dd = frozen_e1(observations,view)
                    inference_ms_per_episode=1000*(time.monotonic()-inference_started)/len(pp)
                    # Equal probabilities with an explicit uncertainty interval preserve frozen E1 abstention.
                    thresholds = [dict(low=.25,high=.75,status='FROZEN_E1_NO_THRESHOLD_TUNING')]*3
                    curve = []
                    parameter_count = 0
                    supervised_seconds,pretraining_seconds,cached_pretraining = 0.,0.,False
                else:
                    if method in ('M4','M5') and not all(cohort['matched_pair_counts'].get(k,0)>=2
                            for k in ('cross_configuration_positive','hard_negative')):
                        write(folder/'result.json',dict(status='INSUFFICIENT_REAL_TRAINING_MATCHED_PAIRS',method=method,view=view,seed=seed))
                        continue
                    kind = 'GRU' if method in ('M1','M3','M4') else 'CNN'
                    cache = run/f'ssl_{kind}_{slug}_{seed}.pt'
                    cached_pretraining = cache.exists()
                    model_,curve,supervised_seconds = fit(method,xx,y,roles,cohort,seed,cache,lengths)
                    pretraining_seconds = (torch.load(cache,map_location='cpu',weights_only=True)['wall_seconds']
                        if method!='M1' else 0.)
                    torch.cuda.synchronize()
                    inference_started = time.monotonic()
                    pp = predict(model_,xx,lengths)
                    torch.cuda.synchronize()
                    inference_ms_per_episode = 1000*(time.monotonic()-inference_started)/len(pp)
                    thresholds = [calibrate(y[roles['calibration'],j],pp[roles['calibration'],j]) for j in range(3)]
                    parameter_count = sum(v.numel() for v in model_.parameters())
                    torch.save(model_.state_dict(),folder/'model.pt')
                elapsed = time.monotonic()-started
                result = evaluate(y,pp,roles,cohort['episodes'],thresholds)
                result.update(status='EXPLORATORY_EVALUATED',method=method,view=view,seed=seed,thresholds=thresholds,
                    training_manifest_sha256=sha(manifest),wall_seconds=elapsed,parameter_count=parameter_count,
                    normalization_sha256=sha(normalization),
                    output_score_scope='Frozen three-valued E1 decision scores, not calibrated probabilities' if method=='M0' else
                        'Three sigmoid probabilities; thresholds chosen only on calibration configurations',
                    supervised_training_seconds=supervised_seconds,encoder_pretraining_seconds=pretraining_seconds,
                    pretraining_cache_reused=cached_pretraining,
                    algorithm_training_seconds=supervised_seconds+pretraining_seconds,
                    end_to_end_inference_ms_per_episode=inference_ms_per_episode,
                    resources=resource_check(),inference_cost_scope='Mean over actual cohort, batch size <=16, '
                        'full real history; CPU E1 includes reference validation; not single-episode device latency')
                np.savez_compressed(folder/'predictions.npz',probabilities=pp,labels=y,
                    run_ids=np.array([e['run_id'] for e in cohort['episodes']]))
                write(folder/'curves.json',curve)
                result['artifact_sha256'] = {p.name:sha(p) for p in
                    (folder/'predictions.npz',folder/'curves.json',folder/'model.pt') if p.exists()}
                write(folder/'result.json',result)
                print('MODEL_EVALUATED',method,view,seed,elapsed,
                    next(r for r in result['metrics'] if r['split']=='test' and r['target']=='overall'),flush=True)
                if method!='M0':
                    del model_
                torch.cuda.empty_cache()
    write(run/'checkpoint.json',dict(status='REQUESTED_QUEUE_COMPLETE',training_manifest_sha256=sha(manifest),
        result_files=len(list(run.glob('*/result.json'))),formal_research_complete=False))


if __name__=='__main__':
    main()
