"""Real-data causal Core-v1 training. No old400 data, pseudo-labels or PPO.

Initial response-only training is explicitly a smoke experiment, not supervised
traversability evidence. Formal classification waits for independent class and
family support in Train/Validation. Five seeds, Train-only normalization, frozen
cohort and independent weight files. Test never selects a checkpoint/threshold.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,copy,time,hashlib,json,fcntl
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_core_dataset import OUT,REP
from sim5090_core_models import CorePhaseMemory,SequenceControl
from sim5090_predictive_memory import canonicalize,marginal_loss,response_targets,joint_probabilities
from sim5090_predictive_memory_v5 import planned_response_mask

METHODS=['MLP-S','MLP-H','Causal-TCN','R1','R2-M','R2-P','R2']
CONTROLS=['R1_CONCAT_GRU','R1_LEFT_ONLY','R1_RIGHT_ONLY','R1_BOTH_NO_BODY','R1_LAST','R1_TIME_SHUFFLE','R1_REDUCED_10HZ','R1_SHORT_1S']
SEEDS=list(range(50900,50905))
SETTINGS=dict(epochs=12,learning_rate=.001,weight_decay=.01,gradient_clip=5.,sample_hz=20,seeds=SEEDS,
    horizons_s=[.1,.25,.5],lambda_d_candidates=[.03,.1,.3],prefixes_s=[.5,1.,2.,3.,5.,8.,12.,20.,30.],
    mlp_history_seconds=.5,short_history_seconds=1.,max_rss_mib=12288,min_free_ram_mib=8192,max_training_seconds=13800)

def atomic_save(d,p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');torch.save(d,tmp);tmp.replace(p)

def load(rows):
    data=[];schema=None
    for e in rows:
        if e['split']=='confirmation':continue
        for branch,meta in e['histories'].items():
            p=ROOT/meta['observations_path']
            if sha(p)!=meta['observations_sha256']:raise ValueError('CORE_FROZEN_HISTORY_CHANGED')
            with np.load(p,allow_pickle=False)as d:
                names=d['feature_names'].tolist();groups=d['feature_groups'].tolist()
                if schema and schema!=(names,groups):raise ValueError('CORE_FEATURE_SCHEMA_DIFFERS')
                schema=names,groups
                data.append(dict(e=e,x=torch.tensor(d['observations'].copy()),t=torch.tensor(d['timestamps'].copy()),phase=d['phase'].copy(),labels=torch.tensor([e['labels'][s]for s in ('left','right')],dtype=torch.long)))
    if not schema:raise ValueError('No core legal histories')
    return data,*schema

def normalize(train,names,groups):
    x=torch.cat([canonicalize(r['x'],names,groups)for r in train]);mean=x.mean(0);std=x.std(0,unbiased=False).clamp_min(1e-4)
    left=[i for i,g in enumerate(groups)if g=='left'];right=[i for i,g in enumerate(groups)if g=='right']
    pair=torch.cat((x[:,left],x[:,right]));mean[left]=mean[right]=pair.mean(0);std[left]=std[right]=pair.std(0,unbiased=False).clamp_min(1e-4)
    return mean,std

def indices(t):
    requested=t.new_tensor(SETTINGS['prefixes_s'])+t[0];ids=torch.searchsorted(t,requested,right=True)-1
    return torch.unique(torch.cat((ids[(requested<=t[-1])&(ids>=0)],torch.tensor([len(t)-1]))))

class ConcatGRU(nn.Module):
    def __init__(self,c):super().__init__();self.gru=nn.GRU(c,64,batch_first=True);self.head=nn.Linear(64,4)
    def forward(self,x,lengths):h,_=self.gru(x);return self.head(h[torch.arange(len(x)),lengths-1])

def make(method,names,groups,mean,std,response):
    if method in ('R1','R2-M','R2-P','R2'):return CorePhaseMemory(names,groups,mean,std,method in ('R2-M','R2'),method in ('R2-P','R2'),response)
    if method=='R1_CONCAT_GRU':return ConcatGRU(len(names))
    if method in CONTROLS:return CorePhaseMemory(names,groups,mean,std,sample_dt=.1 if method=='R1_REDUCED_10HZ'else .05)
    return SequenceControl(method,len(names))

def response_fields(names):
    return [i for i,n in enumerate(names)if n.startswith(('tracking_error/','effort/','body/imu_','body/projected_gravity_','body/ankle_fk_height','left/velocity/','right/velocity/','left/delta/','right/delta/'))]

def infer(model,method,r,names,groups,mean,std,seed=0,epoch=0):
    x=r['x'];ids=indices(r['t'])
    if method=='R1_REDUCED_10HZ':x=x[::2];ids=indices(r['t'][::2])
    if method in ('R1_LEFT_ONLY','R1_RIGHT_ONLY','R1_BOTH_NO_BODY'):
        x=x.clone();remove=('right','body')if method=='R1_LEFT_ONLY'else('left','body')if method=='R1_RIGHT_ONLY'else('body',)
        # Mean substitution is a retrained channel mask, not a frozen causal claim.
        for i,g in enumerate(groups):
            if g in remove and not names[i].startswith(('v5_phase/','observation/')):x[:,i]=mean[i]/model.reflection[i]
    if isinstance(model,CorePhaseMemory)and method not in ('R1_LAST','R1_TIME_SHUFFLE','R1_SHORT_1S','R1_RESET_EACH_FRAME'):
        out=model(x[None],torch.tensor([len(x)]));return out['joint_logits'][0,ids],out.get('response'),ids
    logits=[]
    for idx in ids.tolist():
        z=x[:idx+1]
        if method in ('R1_LAST','R1_RESET_EACH_FRAME'):z=z[-1:]
        if method=='R1_SHORT_1S':z=z[-max(1,int(SETTINGS['short_history_seconds']*20)):]
        if method=='MLP-H':z=z[-max(1,int(SETTINGS['mlp_history_seconds']*20)):]
        if method=='R1_TIME_SHUFFLE':z=z[np.random.default_rng(seed+epoch*7919+idx).permutation(len(z))]
        if isinstance(model,CorePhaseMemory):logits.append(model(z[None],torch.tensor([len(z)]))['joint_logits'][0,-1])
        else:
            z=((canonicalize(z,names,groups)-mean)/std).clamp(-10,10)
            logits.append(model(z[None],torch.tensor([len(z)]))[0])
    return torch.stack(logits),None,ids

def responses(r,fields,plans):
    target,mask=response_targets(r['x'],r['t'],fields)
    phase=torch.tensor([{'ADVANCE':0,'HOLD':1}.get(str(x),2)for x in r['phase']])
    mask=planned_response_mask(r['t'],phase,mask)
    # Mask changed executed references; the target future command is loss-only.
    commands=[i for i,n in enumerate(plans['names'])if n.startswith('action/upper_reference_')]
    for k,dt in enumerate(SETTINGS['horizons_s']):
        at=torch.searchsorted(r['t'],r['t']+dt-1e-7).clamp(max=len(r['x'])-1)
        known=r['x'][:,plans['indices'][k]];executed=r['x'][at][:,commands]
        mask[:,k]&=(known-executed).abs().max(-1).values<=.04
    return target,mask

def smoke(output_name='response_smoke_v1'):
    dest=OUT/output_name
    if (dest/'result.json').exists():return
    audit=read(OUT/'run_audit_v1.json')['jobs'];rows=[]
    for r in audit:
        if r.get('history')and r['status']=='PHYSICS_VALID_UNLABELLED'and r['role']=='probe'and r['split'].lower()=='train':
            rows.append(dict(episode_id=r['id'],split='train',labels=dict(left=-1,right=-1),histories=dict(probe=r['history'])))
    if not rows:write(OUT/'training_status.json',dict(status='WAITING_FOR_DATA'));return
    data,names,groups=load(rows);train=data;mean,std=normalize(train,names,groups)
    fields=response_fields(names)
    plan=dict(names=names,indices=[[i for i,n in enumerate(names)if n.startswith('known_plan/'+s+'/')]for s in ('100ms','250ms','500ms')])
    torch.manual_seed(SEEDS[0]);torch.set_num_threads(1)
    model=make('R2-P',names,groups,mean,std,fields);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    curve=[];mask_count=0
    targets=[responses(r,fields,plan)for r in train];scale=torch.cat([t[m]for t,m in targets if m.any()]).std(0,unbiased=False).clamp_min(.001)
    for epoch in range(3):
        losses=[]
        for r,(target,mask)in zip(train,targets):
            out=model(r['x'][None],torch.tensor([len(r['x'])]));pred=out['response'][0]
            if not mask.any():continue
            loss=F.smooth_l1_loss(pred[mask],target[mask]/scale)
            if not torch.isfinite(loss):raise ValueError('Nonfinite actual response smoke')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()));mask_count+=int(mask.sum())
        curve.append(dict(epoch=epoch+1,mean_huber_loss=float(np.mean(losses))if losses else None))
    dest.mkdir(exist_ok=True)
    atomic_save(dict(model=model.state_dict(),normalizer_mean=mean,normalizer_std=std,response_scale=scale,source_history_shas=[r['histories']['probe']['observations_sha256']for r in rows]),dest/'model.pt')
    with torch.no_grad():
        r=data[0];x=r['x'];n=min(40,len(x));a=model(x[None],torch.tensor([len(x)]))['joint_logits'][0,:n];b=model(x[:n][None],torch.tensor([n]))['joint_logits'][0]
        causal_error=float((a-b).abs().max())
    write(dest/'result.json',dict(status='SMOKE_PASSED'if mask_count and causal_error<1e-5 else'TECHNICALLY_BLOCKED',actual_physical_histories=len(rows),actual_response_training_updates=len(rows)*3,valid_horizon_targets_across_epochs=mask_count,curve=curve,causal_prefix_max_abs_error=causal_error,checkpoint_sha256=sha(dest/'model.pt'),supervised_labels_used=0,formal_traversability_metrics=False,main_method_selected=False))

def audit_models(output_name='model_development_recovery_v2'):
    dest=OUT/output_name
    if (dest/'result.json').exists():return
    cohort=read(OUT/'cohort_v1.json');rows=[e for e in cohort['episodes']if e['split']=='train']
    if not rows:raise ValueError('Actual Train reference data required for model audit')
    data,names,groups=load(rows);mean,std=normalize(data,names,groups);results=[];fields=response_fields(names)
    for method in METHODS+CONTROLS:
        torch.manual_seed(SEEDS[0]);model=make(method,names,groups,mean,std,fields);model.eval();r=data[0];n=min(40,len(r['x']));causal_error=None;stream_error=None
        if isinstance(model,CorePhaseMemory):
            with torch.no_grad():
                full=model(r['x'][None],torch.tensor([len(r['x'])]))['joint_logits'][0,:n];short=model(r['x'][:n][None],torch.tensor([n]))['joint_logits'][0]
                causal_error=float((full-short).abs().max());state=None;stream=[]
                for frame in r['x'][:n]:out,state=model.step(frame[None],state);stream.append(out['joint_logits'][0,0])
                stream_error=float((short-torch.stack(stream)).abs().max())
            if causal_error>1e-5 or stream_error>1e-5:raise ValueError('Core recurrent/attention causality or streaming mismatch:'+method)
        opt=torch.optim.AdamW(model.parameters(),lr=.001);losses=[]
        for epoch in range(3):
            for r in data:
                model.train();logits,_,_=infer(model,method,r,names,groups,mean,std);loss=marginal_loss(logits,r['labels'].expand(len(logits),-1))
                if not torch.isfinite(loss):raise ValueError('Core model audit nonfinite:'+method)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
        checkpoint=dest/(method+'.pt')
        atomic_save(dict(model=model.state_dict(),method=method,seed=SEEDS[0],normalizer_mean=mean,normalizer_std=std,train_history_shas=[r['e']['histories']for r in data],development_only=True),checkpoint)
        results.append(dict(method=method,parameters=sum(p.numel()for p in model.parameters()),actual_masked_reference_updates=len(losses),mean_train_loss=float(np.mean(losses)),causal_prefix_max_error=causal_error,streaming_max_error=stream_error,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint)))
        write(dest/'progress.json',dict(completed_methods=results,formal_method_comparison=False))
    result=dict(status='DEVELOPMENT_TRAINING_COMPLETED',epochs=3,seed=SEEDS[0],actual_train_episodes=len(data),results=results,formal_method_comparison=False,no_test_or_confirmation_used=True,notes=['These Train-only development updates do not support a performance ranking.','R2-P/R2 response training is performed in the separate response-only run; this path audits classification gradients.','R1_LAST and R1_RESET_EACH_FRAME have equivalent no-memory semantics.','Single-arm controls retain common actions; body sensor masking retains phase/mask.'])
    write(dest/'result.json',result)
    write(REP/'MODEL_DEVELOPMENT_RECOVERY_V2.json',result)

def formal():
    with(OUT/'formal_training.lock').open('a+')as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        return _formal()

def _formal():
    # Hash the exact parsed cohort bytes, even if acquisition writes a newer
    # version while this independent CPU fit is in progress.
    cohort_bytes=(OUT/'cohort_v1.json').read_bytes();cohort=json.loads(cohort_bytes)
    digest=hashlib.sha256(cohort_bytes).hexdigest()
    eligible=[e for e in cohort['episodes']if e.get('formal_eligible',False)]
    counts={r:{'P':sum(e['split']==r and 1 in e['labels'].values()for e in eligible),'B':sum(e['split']==r and set(e['labels'].values())=={0}for e in eligible)}for r in ('train','validation','calibration','test')}
    families={r:len({e['matched_family']for e in eligible if e['split']==r})for r in counts}
    positive_families={r:len({e['matched_family']for e in eligible if e['split']==r and 1 in e['labels'].values()})for r in counts}
    support=all(counts[r][c]>0 for r in ('train','validation')for c in ('P','B'))and all(positive_families[r]>=2 for r in ('train','validation'))
    if not support:
        write(OUT/'training_status.json',dict(status='WAITING_FOR_DATA',reason='Need both reference classes and >=2 independent P families in each of Train and Validation; pilot mixed-start histories are mechanism/response-only. This is a development-fit minimum, not statistical sufficiency.',counts=counts,groups=cohort['group_counts'],families=families,positive_families=positive_families,cohort_sha256=digest,entry=__file__,methods=METHODS,controls=CONTROLS,five_seeds=SEEDS,old400_not_mixed=True));return
    data,names,groups=load([e for e in eligible if e['split']in('train','validation')]);train=[r for r in data if r['e']['split']=='train'];val=[r for r in data if r['e']['split']=='validation'];mean,std=normalize(train,names,groups)
    fields=response_fields(names)
    plans=dict(names=names,indices=[[i for i,n in enumerate(names)if n.startswith('known_plan/'+s+'/')]for s in ('100ms','250ms','500ms')])
    targets={r['e']['episode_id']:responses(r,fields,plans)for r in train};known=[t[m]for t,m in targets.values()if m.any()];scale=torch.cat(known).std(0,unbiased=False).clamp_min(.001)
    dest=OUT/'training'/digest;dest.mkdir(parents=True,exist_ok=True)
    source_names=['train_sim5090_core.py','sim5090_core_models.py','sim5090_core_dataset.py','sim5090_predictive_memory.py','sim5090_predictive_memory_v5.py']
    source_hashes={name:sha(Path(__file__).parent/name)for name in source_names}
    frozen=dict(cohort=cohort,cohort_sha256=digest,settings=SETTINGS,methods=METHODS,controls=CONTROLS,source_hashes=source_hashes)
    manifest=dest/'frozen_training_manifest.json'
    if manifest.exists()and read(manifest)!=frozen:
        raise ValueError('CORE_FROZEN_TRAINING_SOURCE_OR_SETTINGS_CHANGED: use an explicit new experiment version; never reuse cached weights')
    if not manifest.exists():write(manifest,frozen)
    started=time.monotonic();results=[]
    for method in METHODS+CONTROLS:
        for seed in SEEDS:
            lambdas=SETTINGS['lambda_d_candidates']if method in ('R2-P','R2')else[0.]
            choices=[]
            for weight in lambdas:
                key=f'{method}_seed{seed}_lambda{weight}';save=dest/key;save.mkdir(exist_ok=True)
                if (save/'result.json').exists():choices.append(read(save/'result.json'));continue
                torch.manual_seed(seed);model=make(method,names,groups,mean,std,fields);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);best=float('inf');best_state=None;curve=[]
                resume=save/'resume.pt'
                if resume.exists():
                    state=torch.load(resume,weights_only=True,map_location='cpu');model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);curve=state['curve'];best=state['best'];best_state=state['best_state']
                for epoch in range(len(curve),SETTINGS['epochs']):
                    import psutil
                    if time.monotonic()-started>SETTINGS['max_training_seconds']or psutil.Process().memory_info().rss/1024**2>SETTINGS['max_rss_mib']or psutil.virtual_memory().available/1024**2<SETTINGS['min_free_ram_mib']:
                        write(OUT/'training_status.json',dict(status='RESOURCE_YIELD_RESUMABLE',method=method,seed=seed,epoch=len(curve),resume=str(resume),cohort_sha256=digest))
                        return
                    model.train();losses=[]
                    for j in np.random.default_rng(seed+epoch).permutation(len(train)):
                        r=train[j];logits,pred,ids=infer(model,method,r,names,groups,mean,std,seed,epoch);loss=marginal_loss(logits,r['labels'].expand(len(ids),-1))
                        if pred is not None:
                            target,mask=targets[r['e']['episode_id']]
                            if mask[ids].any():loss=loss+weight*F.smooth_l1_loss(pred[0,ids][mask[ids]],(target[ids]/scale)[mask[ids]])
                        if not torch.isfinite(loss):raise ValueError('Nonfinite core formal loss')
                        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(loss.detach()))
                    model.eval();v=[]
                    with torch.no_grad():
                        for r in val:
                            z,_,ids=infer(model,method,r,names,groups,mean,std,seed);v.append(float(marginal_loss(z,r['labels'].expand(len(ids),-1))))
                    score=float(np.mean(v))
                    if score<best:best=score;best_state=copy.deepcopy(model.state_dict())
                    curve.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_loss=score))
                    atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),curve=curve,best=best,best_state=best_state),resume)
                    write(OUT/'training_status.json',dict(status='RUNNING',method=method,seed=seed,lambda_d=weight,epoch=epoch+1,cohort_sha256=digest,pid=os.getpid(),heartbeat_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()))
                atomic_save(dict(model=best_state,mean=mean,std=std,response_scale=scale,response_fields=fields,method=method,seed=seed,cohort_sha256=digest,settings=SETTINGS),save/'model.pt')
                result=dict(method=method,seed=seed,lambda_d=weight,best_validation_loss=best,curve=curve,checkpoint=str(save/'model.pt'),checkpoint_sha256=sha(save/'model.pt'),test_used_for_selection=False);write(save/'result.json',result);choices.append(result)
            selected=min(choices,key=lambda c:c['best_validation_loss']);results.append(selected)
    write(dest/'selected_by_validation.json',dict(results=results,calibration_and_test_evaluation_status='WAITING_FOR_FROZEN_CALIBRATION_SUPPORT',confirmation_not_opened=True))
    write(OUT/'training_status.json',dict(status='COMPLETED',actual_fits=sum(len(SETTINGS['lambda_d_candidates'])if m in ('R2-P','R2')else 1 for m in METHODS+CONTROLS)*len(SEEDS),selected=len(results),cohort_sha256=digest,no_final_method_claim=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--response-smoke',action='store_true');p.add_argument('--response-output-name',default='response_smoke_v1');p.add_argument('--audit-models',action='store_true');p.add_argument('--development-output-name',default='model_development_recovery_v2');a=p.parse_args();torch.set_num_threads(1)
    if a.audit_models:audit_models(a.development_output_name)
    elif a.response_smoke:smoke(a.response_output_name)
    else:formal()
