"""Opt-in R2-M quality sensitivity fit and predeclared Validation selection.

Architecture unchanged. No calibration/test histories are loaded. One episode
remains one sampling unit. Historical runs/checkpoints are never overwritten.
"""
import os,sys,copy,time,argparse,fcntl,json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'scripts/round4070_g')]
from run_sim5090_expa_r5 import D,read,write,sha,immutable,queue
from train_sim5090_expa_v2 import load_histories,normalization,save_torch
from sim5090_expa_r5_models import make_model,MAX_FRAMES
from train_sim5090_expa_r5 import audit_model,infer
Q=D/'r2m_final_v1/quality_repair_v2'

def metrics(rows):
    b=[r for r in rows if r['label']==0];p=[r for r in rows if r['label']==1]
    fp=sum(r['p_trav'][-1]>=.5 for r in b)/len(b);fn=sum(r['p_trav'][-1]<.5 for r in p)/len(p)
    return dict(false_pass=fp,false_reject=fn,balanced_error=(fp+fn)/2,n_B=len(b),n_P=len(p))

def predictions(model,data):
    model.eval();rows=[]
    with torch.inference_mode():
        for r in data:
            p=infer(model,r)['p_trav'][0].tolist()
            rows.append(dict(episode_id=r['e']['episode_id'],split=r['e']['split'],label=r['e']['label'],physical_family=r['e']['physical_family'],timestamps=r['t'].tolist(),p_trav=p))
    return rows

def policy_grid(rows,allow_disable_early=False):
    candidates=[]
    options=[(True,t) for t in (.01,.03,.05,.1,.2)]
    if allow_disable_early:options.append((False,.01))
    for enabled,threshold in options:
      for persistence in (3,5,7):
       for final in (.35,.5,.65,.8):
        counts=Counter();times=[]
        for r in rows:
            t=np.asarray(r['timestamps']);p=r['p_trav'];run=0;decision=None
            for j,value in enumerate(p):
                run=run+1 if enabled and value<=threshold and t[j]-t[0]>=.5 else 0
                if run>=persistence:decision=0;elapsed=float(t[j]-t[0]);break
            if decision is None:decision=int(p[-1]>=final);elapsed=float(t[-1]-t[0]);counts['terminal_evidence' if decision else 'budget_fallback']+=1
            elif r['label']==0:counts['active_correct_B']+=1;times.append(elapsed)
            if r['label']==0:counts['B']+=1;counts['FP']+=int(decision==1)
            else:counts['P']+=1;counts['FN']+=int(decision==0)
        fp=counts['FP']/counts['B'];fn=counts['FN']/counts['P']
        candidates.append(dict(early_block_enabled=enabled,early_block_threshold=threshold,persistence_updates=persistence,final_pass_threshold=final,minimum_decision_s=.5,early_pass=False,balanced_error=(fp+fn)/2,false_pass=fp,false_reject=fn,mean_active_correct_B_s=float(np.mean(times)) if times else 99.,counts=dict(counts)))
    candidates.sort(key=lambda r:(r['balanced_error'],r['false_pass'],r['mean_active_correct_B_s'],r['early_block_threshold'],r['persistence_updates'],-r['final_pass_threshold']))
    return dict(selected_on_validation_only=candidates[0],candidates=candidates,not_calibrated_or_deployable=True)

def run(cohort_path,out,epochs=60):
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=True);wall=time.perf_counter()
    with (out/'train.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'results.json').exists():return read(out/'results.json')
        c=read(cohort_path)
        if any(e['split'] not in ('train','validation') for e in c['episodes']):raise ValueError('QUALITY_TRAINING_TV_ONLY')
        data,names,groups=load_histories(c,cohort_path,'exploratory');train=[r for r in data if r['e']['split']=='train'];val=[r for r in data if r['e']['split']=='validation']
        if any({r['e']['label'] for r in rr}!={0,1} for rr in (train,val)):raise ValueError('BOTH_CLASSES_REQUIRED')
        if any(len(r['x'])>MAX_FRAMES for r in data):raise ValueError('HISTORY_CAP')
        mean,std=normalization(train,names,groups);settings=dict(revision='R2M_QUALITY_TERMINAL_TRAINING_V2',architecture_parameters=195457,seeds=list(range(50900,50905)),max_epochs=epochs,patience=8,lr=.001,weight_decay=.01,device='cpu',threads=2,loss='terminal BCE only after independent interaction-quality review; early unknown prefixes do not receive forced full-reference labels',sampling='episode replacement, equal P/B, equal scene within class, equal episodes within class/scene; no prefix is an independent episode',epoch_and_seed_selection='Validation terminal balanced error, then false-pass, then BCE, then seed; fixed 0.5 development classifier',policy_grid='Validation only: earlyB .01/.03/.05/.1/.2; persistence3/5/7; finalP .35/.5/.65/.8; no earlyP; fresh independent Calibration still required')
        manifest=dict(settings=settings,cohort_path=str(cohort_path),cohort_sha256=sha(cohort_path),source_sha256={n:sha(Path(__file__).with_name(n)) for n in ('train_sim5090_r2m_quality.py','sim5090_expa_r5_models.py','sim5090_expa_v2_models.py','sim5090_core_models.py','sim5090_predictive_memory.py','sim5090_predictive_memory_v5.py')},counts=dict(Counter(f'{e["split"]}:{e["label"]}' for e in c['episodes'])),registered_before_training_utc=queue.now(),calibration_test_confirmation_opened=False)
        if c.get('quality_protocol_revision'):
            settings['loss']='mean episode BCE at fixed causal prefixes after independently observed interaction and final frame; no forced label on pre-interaction prefixes'
            settings['policy_grid']+='; include no-early-B candidate if evidence cannot support safe active decisions; this is not an early stopping success'
        # The registration time remains fixed across an interrupted resume.
        if (out/'frozen_training_manifest.json').exists():
            old=read(out/'frozen_training_manifest.json');manifest['registered_before_training_utc']=old['registered_before_training_utc']
        immutable(out/'frozen_training_manifest.json',manifest)
        source_dir=out/'executed_sources';source_dir.mkdir(exist_ok=True)
        for name in manifest['source_sha256']:
            dst=source_dir/name
            if not dst.exists():dst.write_bytes(Path(__file__).with_name(name).read_bytes())
        from run_sim5090_expa_r5 import catalog
        scenes={i['id']:i['scene_family'] for i in catalog()};ns=Counter((r['e']['label'],scenes[r['e']['episode_id']]) for r in train);families={y:{s for yy,s in ns if yy==y} for y in (0,1)}
        weights=np.array([1/(2*len(families[r['e']['label']])*ns[r['e']['label'],scenes[r['e']['episode_id']]]) for r in train]);weights/=weights.sum();selected=[]
        for seed in settings['seeds']:
            dest=out/f'R2-M_seed{seed}';dest.mkdir(exist_ok=True)
            if (dest/'result.json').exists():selected.append(read(dest/'result.json'));continue
            seed_start=time.perf_counter();torch.manual_seed(seed);model=make_model('R2-M',names,groups,mean,std,False)
            if sum(p.numel() for p in model.parameters())!=195457:raise ValueError('ARCHITECTURE_CHANGED')
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);best=(float('inf'),)*3;beststate=None;bestepoch=0;curve=[];updates=0;opt_s=val_s=0.
            if (dest/'resume.pt').exists():
                z=torch.load(dest/'resume.pt',map_location='cpu',weights_only=True);model.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);best,beststate,bestepoch,curve,updates=z['best'],z['beststate'],z['bestepoch'],z['curve'],z['updates'];opt_s=z['optimizer_wall_s'];val_s=z['validation_wall_s']
            for epoch in range(len(curve),epochs):
                model.train();losses=[];t0=time.perf_counter()
                for index in np.random.default_rng(seed+epoch).choice(len(train),size=len(train),replace=True,p=weights):
                    r=train[index];all_logits=infer(model,r)['logit'][0]
                    if 'quality_supervision_start_s' in r['e']:
                        cutoff=float(r['e']['quality_supervision_start_s'])
                        ids=[j for j in range(10,len(r['x']),10) if float(r['t'][j])>=cutoff]+[len(r['x'])-1]
                        logit=all_logits[sorted(set(ids))]
                    else:logit=all_logits[-1]
                    loss=F.binary_cross_entropy_with_logits(logit,torch.full_like(logit,float(r['e']['label'])))
                    if not torch.isfinite(loss):raise ValueError('NONFINITE_LOSS')
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();updates+=1;losses.append(float(loss.detach()))
                opt_s+=time.perf_counter()-t0;t0=time.perf_counter();vp=predictions(model,val);m=metrics(vp)
                with torch.inference_mode():vl=float(np.mean([F.binary_cross_entropy_with_logits(infer(model,r)['logit'][0,-1],torch.tensor(float(r['e']['label']))).item() for r in val]))
                val_s+=time.perf_counter()-t0;score=(m['balanced_error'],m['false_pass'],vl);curve.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_loss=vl,**m))
                if score<best:best,beststate,bestepoch=score,copy.deepcopy(model.state_dict()),epoch+1
                save_torch(dest/'resume.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),best=best,beststate=beststate,bestepoch=bestepoch,curve=curve,updates=updates,optimizer_wall_s=opt_s,validation_wall_s=val_s))
                write(out/'training_status.json',dict(status='ACTUAL_TRAINING',seed=seed,epoch=epoch+1,optimizer_updates=updates))
                if epoch+1-bestepoch>=8:break
            model.load_state_dict(beststate);checks=audit_model(model,max(train,key=lambda r:len(r['x'])));cp=dest/'model.pt'
            save_torch(cp,dict(model=beststate,method='R2-M',seed=seed,mean=mean,std=std,feature_names=names,feature_groups=groups,settings=settings,cohort_sha256=sha(cohort_path),source_sha256=manifest['source_sha256'],lambda_response=0.,normal_response=None))
            pp=dest/'causal_predictions.json';write(pp,dict(rows=predictions(model,data),checkpoint_sha256=sha(cp),calibration_test_confirmation_opened=False))
            r=dict(method='R2-M',seed=seed,checkpoint=str(cp),checkpoint_sha256=sha(cp),curve=curve,best_epoch=bestepoch,best_validation_loss=best[2],selection_score=list(best),actual_optimizer_updates=updates,checkpoint_parameters=195457,causal_checks=checks,predictions=str(pp),actual_fit_wall_s=time.perf_counter()-seed_start,optimizer_wall_s=opt_s,validation_wall_s=val_s,mean_optimizer_step_wall_s=opt_s/updates,device='cpu')
            write(dest/'result.json',r);selected.append(r)
        chosen=min(selected,key=lambda r:(*r['selection_score'],r['seed']));p=read(chosen['predictions']);grid=policy_grid([r for r in p['rows'] if r['split']=='validation'],bool(c.get('quality_protocol_revision')));write(out/'VALIDATION_POLICY_CANDIDATES.json',grid)
        result=dict(status='COMPLETED_DEVELOPMENT_NOT_CALIBRATED',selected=selected,chosen=chosen,selection_uses_validation_only=True,wall_s=time.perf_counter()-wall,sum_fit_wall_s=sum(r['actual_fit_wall_s'] for r in selected),new_protocol_deployment_permitted=False,calibration_test_confirmation_opened=False)
        write(out/'results.json',result);write(out/'training_status.json',dict(status=result['status'],chosen_seed=chosen['seed']));return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cohort');ap.add_argument('--output');args=ap.parse_args()
    if args.cohort:cp=Path(args.cohort);out=Path(args.output)
    else:
        a=read(Q/'PROBE_QUALITY_225.json');c=read(a['source_cohort']);allowed={r['episode_id'] for r in a['rows'] if r.get('strict_interaction_gate_passed') and r['split'] in ('train','validation')}
        c=copy.deepcopy(c);c['episodes']=[e for e in c['episodes'] if e['episode_id'] in allowed];c['quality_subset']='Conservative interaction-proxy subset, old exploration protocol only; sensitivity analysis, no claim of repaired-protocol performance';c['source_quality_audit_sha256']=sha(Q/'PROBE_QUALITY_225.json')
        cp=Q/'quality_sensitivity_old_protocol_cohort.json';immutable(cp,c);out=Q/'quality_sensitivity_old_protocol_training'
    r=run(cp,out);print(json.dumps(dict(status=r['status'],seeds=len(r['selected']),chosen_seed=r['chosen']['seed'],wall_s=r['wall_s'])))

if __name__=='__main__':main()
