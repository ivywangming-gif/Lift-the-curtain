"""Resumable V5 reference-outcome comparison; never controls the robot.

Prefixes, normalizers, model selection and calibration have distinct roles.
Y_ref is not used as a counterfeit Y_now(t). Confirmation is not opened here.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
import copy
import fcntl
from pathlib import Path
import time
import numpy as np
import psutil
import torch
from torch import nn
import torch.nn.functional as F
from run_sim5090_v1 import ROOT, read, sha, write
from sim5090_predictive_memory import canonicalize, marginal_loss, joint_probabilities, response_targets
from sim5090_predictive_memory_v5 import PhasePredictiveMemory, planned_response_mask
from train_sim5090_history_controls_smoke import Control
from train_sim5090_screening_v2 import LengthAwareCNN, variable_hierarchical_loss
from run_gru_ts2vec_exploratory import GRUEncoder, ordinary_supcon, matched_supcon

SEEDS=list(range(50900,50905))
MAIN=['R1_M1','R2_M','R2_P','R2','M2','M3','M4','M5','M6']
CONTROLS=['SINGLE_FRAME','CAUSAL_MEAN_STD_TREND','CONCAT_GRU','JOINT_TIME_SHUFFLE',
          'PER_FRAME_RESET_GRU','REPOSITION_RESET','LEFT_ONLY','RIGHT_ONLY','BOTH_NO_BODY']
SETTINGS=dict(epochs=12,pretrain_epochs=4,learning_rate=.001,weight_decay=.01,
              gradient_clip=5.,sample_dt_s=.05,prefix_times_s=[5.,15.,30.,45.,60.,90.],
              lambda_d_candidates=[.03,.1,.3],supcon_weight=.1,
              maximum_rss_mib=12288,minimum_available_ram_mib=8192,
              maximum_invocation_s=13800)


def atomic_torch_save(value,path):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as f:
        torch.save(value,f);f.flush();os.fsync(f.fileno())
    temporary.replace(path)


def split_integrity(cohort):
    seen={}; families={}; ids=set()
    for e in cohort['episodes']+cohort.get('partial',[])+cohort.get('auxiliary_train',[]):
        if e['episode_id'] in ids: raise ValueError('Duplicate episode')
        ids.add(e['episode_id'])
        for key,lookup in (('group',seen),('matched_family',families)):
            value=e[key]
            if value in lookup and lookup[value]!=e['split']:
                raise ValueError('Cross-role '+key+' leakage')
            lookup[value]=e['split']
    return dict(physical_groups=len(seen),matched_families=len(families),
                roles={r:sum(e['split']==r for e in cohort['episodes'])
                       for r in ('train','validation','calibration','test','confirmation')})


def load_data(cohort):
    data=[]; schema=None
    for e in cohort['episodes']+cohort.get('partial',[])+cohort.get('auxiliary_train',[]):
        if e['split']=='confirmation': continue
        for side,meta in e['histories'].items():
            path=ROOT/meta['observations_path']
            if sha(path)!=meta['observations_sha256']: raise ValueError('History hash changed')
            with np.load(path,allow_pickle=False) as f:
                names=f['feature_names'].tolist();groups=f['feature_groups'].tolist()
                if schema and schema!=(names,groups): raise ValueError('Schema differs')
                schema=names,groups
                if not np.allclose(np.diff(f['timestamps']),.005,atol=1e-6):raise ValueError('Not native 200 Hz')
                # Select every tenth CURRENT sample. No interpolation/filter using future.
                x=torch.tensor(f['observations'][::10].copy(),dtype=torch.float32)
                t=torch.tensor(f['timestamps'][::10].copy(),dtype=torch.float64)
                phase=f['phase'][::10].copy()
            labels=torch.tensor([e['labels'][s] for s in ('left','right')])
            data.append(dict(episode=e,branch=side,x=x,t=t,phase=phase,labels=labels,
                             weight=1./len(e['histories'])))
    if not data:raise ValueError('No new V5 data')
    return data,*schema


def prefix_ids(t):
    requested=torch.tensor(SETTINGS['prefix_times_s'],dtype=t.dtype)+t[0]
    ids=torch.searchsorted(t,requested,right=True)-1
    # A prefix is never interpolated, nor extended beyond its actual current frame.
    return torch.unique(torch.cat((ids[(requested<=t[-1])&(ids>=0)],torch.tensor([len(t)-1]))))


class LegacyJoint(nn.Module):
    """Existing GRU/CNN with a four-state head and real-prefix CNN evaluation."""
    def __init__(self,kind,names,groups,mean,std):
        super().__init__();self.names=names;self.groups=groups;self.kind=kind
        self.register_buffer('mean',mean);self.register_buffer('std',std)
        self.encoder=(GRUEncoder(len(names),64) if kind=='gru' else LengthAwareCNN(len(names),64))
        self.head=nn.Linear(64,4);self.projector=nn.Linear(64,32)

    def sequence(self,x):
        z=((canonicalize(x,self.names,self.groups)-self.mean)/self.std).clamp(-10,10)
        return self.encoder(z[None],torch.tensor([len(z)]))[0]

    def prefix(self,x,ids):
        if self.kind=='gru':
            h=self.sequence(x);means=h.cumsum(0)/torch.arange(1,len(x)+1)[:,None]
            rep=means[ids]
        else:
            # Symmetric convolutions/GroupNorm must NEVER see later observations.
            rep=torch.stack([self.sequence(x[:int(i)+1]).mean(0) for i in ids])
        return self.head(rep),rep


class V5Control(Control):
    def __init__(self,method,names,groups,mean,std):
        super().__init__(method,names,groups,mean,std)
        if method=='REPOSITION_RESET':self.net=PhasePredictiveMemory(names,groups,mean,std,sample_dt=.05)

    def forward(self,x,ids):
        if self.method!='REPOSITION_RESET':return super().forward(x,ids)
        phase=self.names.index('v5_phase/REPOSITION')
        hit=torch.where((x[1:,phase]>.5)&(x[:-1,phase]<=.5))[0]+1
        cut=int(hit[0]) if len(hit) else len(x)
        first=self.net(x[None,:cut],torch.tensor([cut]))['joint_logits'][0]
        if cut<len(x):
            second=self.net(x[None,cut:],torch.tensor([len(x)-cut]))['joint_logits'][0]
            first=torch.cat((first,second),0)
        return first[ids]


def make_model(method,names,groups,mean,std,response,free=None):
    if method=='A11_INTERACTION_RESIDUAL':
        from sim5090_v5_mechanisms import ResidualInputMemory
        return ResidualInputMemory(names,groups,mean,std,free)
    if method=='A12_MATCHED_HISTORY':return PhasePredictiveMemory(names,groups,mean,std)
    if method in ('R1_M1','R2_M','R2_P','R2'):
        return PhasePredictiveMemory(names,groups,mean,std,
            memory=method in ('R2_M','R2'),prediction=method in ('R2_P','R2'),
            response_indices=response,sample_dt=.05)
    if method.startswith('M'):return LegacyJoint('gru' if method in ('M3','M4') else 'cnn',names,groups,mean,std)
    return V5Control(method,names,groups,mean,std)


def forward(model,method,row,epoch=0,seed=0):
    x=row['x'];ids=prefix_ids(row['t'])
    if method=='JOINT_TIME_SHUFFLE':
        # Joint permutation WITHIN each prefix; no future frame enters an earlier prefix.
        logits=[]
        for i in ids:
            order=np.random.default_rng(seed+epoch*7919+int(i)).permutation(int(i)+1)
            logits.append(model(x[:int(i)+1][order],torch.tensor([int(i)]))[0])
        return torch.stack(logits),None,None,ids
    if isinstance(model,PhasePredictiveMemory):
        out=model(x[None],torch.tensor([len(x)]))
        return out['joint_logits'][0,ids],out.get('response'),out['representation'][0,ids],ids
    if isinstance(model,LegacyJoint):
        logits,rep=model.prefix(x,ids);return logits,None,rep,ids
    return model(x,ids),None,None,ids


def normalizer(data,names,groups):
    train=[r for r in data if r['episode']['split']=='train']
    if not train:raise ValueError('No Train history')
    x=torch.cat([canonicalize(r['x'],names,groups) for r in train])
    mean=x.mean(0);std=x.std(0,unbiased=False).clamp_min(1e-5)
    left=[i for i,g in enumerate(groups) if g=='left'];right=[i for i,g in enumerate(groups) if g=='right']
    both=torch.cat((x[:,left],x[:,right]),0)
    mean[left]=mean[right]=both.mean(0);std[left]=std[right]=both.std(0,unbiased=False).clamp_min(1e-5)
    return mean,std


def ssl_pretrain(model,train,seed):
    opt=torch.optim.AdamW(model.encoder.parameters(),lr=.001,weight_decay=.01);curve=[]
    # Crop only Train observations, same 128-frame budget in each SSL method.
    for epoch in range(SETTINGS['pretrain_epochs']):
        rng=np.random.default_rng(seed+epoch);losses=[]
        order=rng.permutation(len(train))
        for lo in range(0,len(order),4):
            rows=[train[i] for i in order[lo:lo+4]]
            if len(rows)<2:continue
            length=min(128,min(len(r['x']) for r in rows));views=[[],[]]
            for r in rows:
                start=int(rng.integers(0,len(r['x'])-length+1));z=canonicalize(r['x'][start:start+length],model.names,model.groups)
                z=((z-model.mean)/model.std).clamp(-10,10)
                # Shared timestamp masking keeps all commands and feedback paired.
                for v in range(2):
                    view=z.clone();mask=torch.from_numpy(rng.random(length)<.08);view[mask]=0
                    views[v].append(view)
            a,b=[model.encoder(torch.stack(v),torch.full((len(rows),),length,dtype=torch.long)) for v in views]
            loss=variable_hierarchical_loss(a,b,torch.full((len(rows),),length,dtype=torch.long))
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(loss.detach()))
        curve.append(float(np.mean(losses)) if losses else None)
    return curve


def risk_metrics(rows):
    if not rows:return dict(n=0)
    y=np.array([r['truth'] for r in rows]);d=np.array([r['decision']=='PASSABLE' for r in rows])
    # Wrong-side selection counts against passage even if the OTHER side is open.
    wrong=np.array([r['decision']=='PASSABLE' and r['selected_side_truth']!=1 for r in rows])
    return dict(n=len(y),TP=int(((y==1)&d).sum()),FN=int(((y==1)&~d).sum()),
        TN=int(((y==0)&~d).sum()),FP=int(((y==0)&d).sum()),
        false_pass=float(((y==0)&d).sum()/max(1,(y==0).sum())),
        false_reject=float(((y==1)&~d).sum()/max(1,(y==1).sum())),
        binary_coverage=1.,selected_side_failures=int(wrong.sum()),
        selected_side_failure_rate=float(wrong.sum()/max(1,d.sum())),
        executable_opportunities_missed=int(((y==1)&(~d|wrong)).sum()))


def collapse_predictions(model,method,data,seed):
    model.eval();rows=[]
    with torch.no_grad():
        for r in data:
            logits,_,_,ids=forward(model,method,r,seed=seed)
            p=joint_probabilities(logits).numpy()
            rows.append(dict(episode_id=r['episode']['episode_id'],branch=r['branch'],scene_id=r['episode']['scene_id'],
                group=r['episode']['group'],split=r['episode']['split'],labels=r['labels'].tolist(),
                source_indices=ids.tolist(),times_s=(r['t'][ids]-r['t'][0]).tolist(),probabilities=p.tolist()))
    return rows


def decision_rows(predictions,threshold):
    # Same registered RIGHT branch at final observation for offline ranking.
    # Left is an additional independent reference experiment, NOT a free extra view.
    out=[]
    for p in predictions:
        if p['branch']!='right' or min(p['labels'])<0:continue
        probs=p['probabilities'][-1];side=0 if probs[0]>probs[1] else 1
        decision='PASSABLE' if probs[side]>=threshold else 'BLOCKED'
        out.append(dict(episode_id=p['episode_id'],scene_id=p['scene_id'],group=p['group'],split=p['split'],
            truth=int(any(p['labels'])),selected_side='left' if side==0 else 'right',
            selected_side_truth=p['labels'][side],decision=decision,probability=probs[side]))
    return out


def calibrate(predictions):
    cal=[p for p in predictions if p['split']=='calibration']
    candidates=[]
    for threshold in [.5,.6,.7,.8,.9,.95,.975,1.000001]:
        rows=decision_rows(cal,threshold);m=risk_metrics(rows)
        if m.get('n',0):candidates.append((max(m['false_pass'],m['selected_side_failure_rate'])>.05,m['false_reject'],threshold,m))
    if not candidates:raise ValueError('No complete Calibration reference episodes')
    fail,_,threshold,m=min(candidates)
    return dict(threshold=threshold,metrics=m,target_supported=not fail,
        scope='OFFLINE_FINAL_Y_REF_ONLY; no Y_now or sequential/online risk guarantee',
        calibration_groups=len({p['group'] for p in cal}),
        inadequate_independent_risk_support=len({p['group'] for p in cal})<59)


def grouped_uncertainty(rows,seed):
    """Resample physical configurations, preserving both seeds in each group."""
    groups=sorted({r['group'] for r in rows});rng=np.random.default_rng(seed)
    samples={k:[] for k in ('false_pass','false_reject','selected_side_failure_rate')}
    for _ in range(500):
        chosen=rng.choice(groups,len(groups),replace=True) if groups else []
        batch=[r for group in chosen for r in rows if r['group']==group]
        if not batch:continue
        result=risk_metrics(batch)
        for key in samples:
            if key=='false_pass' and not any(r['truth']==0 for r in batch):continue
            if key=='false_reject' and not any(r['truth']==1 for r in batch):continue
            if key=='selected_side_failure_rate' and not any(r['decision']=='PASSABLE' for r in batch):continue
            samples[key].append(result[key])
    return dict(unit='physical_configuration',groups=len(groups),replicates=500,
        intervals={k:(np.quantile(v,[.025,.975]).tolist() if v else None) for k,v in samples.items()},
        small_configuration_support_warning=len(groups)<20)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out=a.run.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'training.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cohort=read(a.cohort);integrity=split_integrity(cohort);data,names,groups=load_data(cohort)
    train=[r for r in data if r['episode']['split']=='train'];validation=[r for r in data if r['episode']['split']=='validation']
    if not train or not validation:raise ValueError('Train AND Validation required')
    mean,std=normalizer(data,names,groups)
    response=[i for i,n in enumerate(names) if n.startswith(('tracking_error/','pd_effort_proxy/','base_lin_vel_b/','base_ang_vel_b/','projected_gravity_b/')) or '/hand_pos_relative_visible_estimate/' in n]
    targets=[]
    for r in train:
        y,mask=response_targets(r['x'],r['t'],response)
        phase=torch.tensor([list(dict.fromkeys(r['phase'])).index(v) for v in r['phase']])
        mask=planned_response_mask(r['t'],phase,mask);r['response_targets']=(y,mask)
        if mask.any():targets.append(y[mask])
    if not targets:raise ValueError('No valid short-horizon targets')
    response_std=torch.cat(targets).std(0,unbiased=False).clamp_min(1e-5)
    from sim5090_v5_mechanisms import fit_free_response,matched_history_pairs,repeat_dispersion,consistency_loss
    auxiliary=[];auxiliary_support={};free=None;matched=[];dispersion=None
    try:
        free=fit_free_response(data,names,groups,response);auxiliary.append('A11_INTERACTION_RESIDUAL')
        atomic_torch_save(free,out/'A11_train_free_response.pt')
        auxiliary_support['A11']=dict(status='QUEUED',train_empty_episode_ids=free['free_episode_ids'])
    except ValueError as exc:auxiliary_support['A11']=dict(status='WAITING_FOR_DATA',reason=str(exc))
    try:
        matched=matched_history_pairs(data)
        if not matched:raise ValueError('No real matched Train wall/no-wall histories')
        dispersion=repeat_dispersion(data,names,groups);auxiliary.append('A12_MATCHED_HISTORY')
        auxiliary_support['A12']=dict(status='QUEUED',pairs=len(matched),weight=.1,
            matched_episode_pairs=[(a['episode']['episode_id'],b['episode']['episode_id']) for a,b in matched])
        atomic_torch_save(dict(dispersion=dispersion),out/'A12_train_repeat_dispersion.pt')
    except ValueError as exc:auxiliary_support['A12']=dict(status='WAITING_FOR_DATA',reason=str(exc))
    write(out/'mechanism_data_support.json',auxiliary_support)
    manifest=dict(schema='SIM5090_V5_FORMAL_REFERENCE_COMPARISON_V1',cohort_sha256=sha(a.cohort),
        roles=integrity,settings=SETTINGS,seeds=SEEDS,methods=MAIN+CONTROLS+auxiliary,
        auxiliary_support=auxiliary_support,
        M1_alias='R1_M1; old V2 M1 remains a different frozen model',
        M0='Frozen E1 raw rules; RESPONSIVE=CONTINUE, not PASSABLE; separate operational audit, no invented calibrated release predicate',
        label_scope='Paired full-initial-state Y_ref, missing=-1; NOT Y_now(t)',
        weighting='Each episode has total branch weight 1; each prefix averaged within branch',
        CNN='Rerun each legal prefix; no future or padded GroupNorm samples',
        ssl='Train only; four epochs, 128-frame causal recorded crops',
        matching='Train only, same matched family, different physical group, exact known joint label for positives; different known label hard negatives',
        decision='Offline final RIGHT reference history shared by all models; final binary 100%; no second-run sensor averaging',
        calibration='Calibration-only fixed-grid final rule; no formal repeated-look or Y_now guarantee',
        confirmation_opened=False,device='cpu',kit_parallel=False,
        sources={f.name:sha(f) for f in (Path(__file__),Path(__file__).with_name('sim5090_predictive_memory_v5.py'),Path(__file__).with_name('sim5090_predictive_memory.py'),Path(__file__).with_name('sim5090_v5_mechanisms.py'))})
    frozen=out/'training_manifest.json'
    if frozen.exists() and read(frozen)!=manifest:raise ValueError('Immutable fit registration differs')
    if not frozen.exists():write(frozen,manifest)
    normalizer_path=out/'train_normalization.npz'
    values=dict(mean=mean.numpy(),std=std.numpy(),response_std=response_std.numpy(),names=np.array(names),groups=np.array(groups))
    if normalizer_path.exists():
        with np.load(normalizer_path,allow_pickle=False) as old:
            if any(not np.array_equal(old[k],v) for k,v in values.items()):raise ValueError('Frozen normalizer differs')
    else:np.savez_compressed(normalizer_path,**values)
    digest=sha(frozen);start=time.monotonic();completed=[]
    from audit_sim5090_v5_e1 import audit as e1_audit
    if not (out/'M0_OPERATIONAL_STATUS.json').exists():e1_audit(data,out)
    def checkpoint(status,**extra):
        write(out/'checkpoint.json',dict(status=status,pid=os.getpid(),time_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
              completed=completed,manifest_sha256=digest,research_complete=False,**extra));print(status,extra,flush=True)
    def resources():
        if time.monotonic()-start>SETTINGS['maximum_invocation_s'] or psutil.Process().memory_info().rss/1024**2>=12288 or psutil.virtual_memory().available/1024**2<8192:
            checkpoint('RESOURCE_OR_TIME_STOP_RESUMABLE');return False
        return True
    # Finite lambda selection exclusively on Train/Validation, before Test access.
    selection=out/'lambda_selection.json'
    jobs=[(m,s,.1,False) for m in MAIN+CONTROLS+auxiliary for s in SEEDS]
    pilots=[(m,SEEDS[0],v,True) for m in ('R2_P','R2') for v in SETTINGS['lambda_d_candidates']]
    results={}
    for method,seed,weight,pilot in pilots+jobs:
        if not pilot and method in ('R2_P','R2'):
            if not selection.exists():
                selected={}
                for name in ('R2_P','R2'):
                    choices=[(v['best_validation_loss'],v['lambda_d']) for v in results.values() if v['method']==name and v['pilot']]
                    if len(choices)!=3:raise ValueError('Missing finite lambda pilots')
                    selected[name]=min(choices)[1]
                write(selection,dict(selected=selected,source='Train/Validation only',test_opened=False))
            weight=read(selection)['selected'][method]
        key=f'{method}_{seed}'+(f'_lambda{weight}' if pilot else '')
        dest=out/key;dest.mkdir(exist_ok=True);result_path=dest/'result.json'
        if result_path.exists():
            result=read(result_path)
            if result['checkpoint_sha256']!=sha(dest/'model.pt') or result['manifest_sha256']!=digest:raise ValueError('Checkpoint reuse/hash error')
            results[key]=result
            if not pilot:completed.append(key)
            continue
        if not resources():return
        torch.manual_seed(seed);model=make_model(method,names,groups,mean,std,response,free=free)
        resume=dest/'resume.pt';curve=[];best=float('inf');best_state=None;ssl_curve=[]
        if resume.exists():
            saved=torch.load(resume,map_location='cpu',weights_only=True)
            if saved['manifest_sha256']!=digest:raise ValueError('Resume registration differs')
            model.load_state_dict(saved['model']);curve=saved['curve'];best=saved['best'];best_state=saved['best_state'];ssl_curve=saved['ssl_curve']
        elif method in ('M2','M3','M4','M5','M6'):ssl_curve=ssl_pretrain(model,train,seed)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        if resume.exists():optimizer.load_state_dict(saved['optimizer'])
        for epoch in range(len(curve),SETTINGS['epochs']):
            if not resources():return
            model.train();losses=[];contrast_counts=dict(matched_positive=0,matched_negative=0,ordinary_anchors=0)
            order=np.random.default_rng(seed+epoch).permutation(len(train))
            # Four distinct episode branches permit genuine contrastive terms.
            for lo in range(0,len(order),4):
                rows=[train[i] for i in order[lo:lo+4]];terms=[];reps=[];known=[]
                for r in rows:
                    logits,pred,rep,ids=forward(model,method,r,epoch,seed)
                    loss=marginal_loss(logits,r['labels'].expand(len(ids),-1))
                    if pred is not None:
                        target,mask=r['response_targets'];valid=mask[ids]
                        if valid.any():
                            dy=F.smooth_l1_loss(pred[0,ids],target[ids]/response_std,reduction='none').mean(-1)
                            loss=loss+weight*dy[valid].mean()
                    terms.append(loss*r['weight'])
                    if rep is not None and min(r['labels']).item()>=0:
                        reps.append(rep[-1]);known.append(r)
                loss=torch.stack(terms).mean()
                if method=='A12_MATCHED_HISTORY':
                    a_match,b_match=matched[(epoch*len(order)+lo)%len(matched)]
                    constraint,counts=consistency_loss(model,a_match,b_match,dispersion,names,groups)
                    loss=loss+.1*constraint
                    for k,v in counts.items():contrast_counts[k]=contrast_counts.get(k,0)+v
                if method in ('M4','M5','M6') and len(reps)>1:
                    z=model.projector(torch.stack(reps));labels=torch.tensor([int(r['labels'][0])+2*int(r['labels'][1]) for r in known])
                    if method=='M6':
                        contrast,n=ordinary_supcon(z,labels,.2);contrast_counts['ordinary_anchors']+=n
                    else:
                        pairs=[]
                        for i,r in enumerate(known):
                            for j,s in enumerate(known[:i]):
                                if r['episode']['matched_family']!=s['episode']['matched_family'] or r['episode']['group']==s['episode']['group']:continue
                                pairs.append((i,j,'cross_configuration_positive' if labels[i]==labels[j] else 'hard_negative'))
                        contrast,npos,nneg=matched_supcon(z,pairs)
                        contrast_counts['matched_positive']+=npos;contrast_counts['matched_negative']+=nneg
                    loss=loss+.1*contrast
                if not torch.isfinite(loss):raise ValueError('Nonfinite formal fit')
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(float(loss.detach()))
            model.eval();val=[]
            with torch.no_grad():
                for r in validation:
                    logits,_,_,ids=forward(model,method,r,seed=seed)
                    val.append(float(marginal_loss(logits,r['labels'].expand(len(ids),-1))))
            score=float(np.mean(val))
            if score<best:best=score;best_state=copy.deepcopy(model.state_dict())
            curve.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_loss=score,contrast_counts=contrast_counts))
            atomic_torch_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),curve=curve,best=best,best_state=best_state,
                 ssl_curve=ssl_curve,manifest_sha256=digest),resume)
            checkpoint('ACTUAL_FORMAL_CPU_TRAINING',current=key,epoch=epoch+1)
        model.load_state_dict(best_state);atomic_torch_save(dict(model=best_state,method=method,seed=seed,manifest_sha256=digest),dest/'model.pt')
        result=dict(method=method,seed=seed,lambda_d=weight,pilot=pilot,best_validation_loss=best,curve=curve,ssl_curve=ssl_curve,
            checkpoint_sha256=sha(dest/'model.pt'),manifest_sha256=digest)
        if not pilot:
            # Freeze checkpoint BEFORE Calibration/Test. They never influence fit selection.
            predictions=collapse_predictions(model,method,[r for r in data if r['episode']['split']!='train'],seed)
            calibration=calibrate(predictions);write(dest/'calibration.json',calibration)
            decisions=decision_rows(predictions,calibration['threshold']);write(dest/'predictions.json',dict(histories=predictions,decisions=decisions))
            result['test_metrics']=risk_metrics([r for r in decisions if r['split']=='test'])
            test=[r for r in decisions if r['split']=='test']
            result['test_grouped_uncertainty']=grouped_uncertainty(test,seed)
            result['per_scene_test']={s:risk_metrics([r for r in test if r['scene_id']==s]) for s in sorted({r['scene_id'] for r in test})}
            result['test_error_episodes']=[r for r in test if (r['decision']=='PASSABLE')!=bool(r['truth']) or (r['decision']=='PASSABLE' and r['selected_side_truth']!=1)]
            result['online_or_early_pass_validated']=False
            completed.append(key)
        write(result_path,result);results[key]=result;checkpoint('FORMAL_FIT_SAVED',current=key)
    write(out/'complete.json',dict(manifest_sha256=digest,completed=completed,formal_reference_fits=len(completed),
        online_risk_or_R3_validated=False,confirmation_evaluated=False,research_complete=False))


if __name__=='__main__':main()
