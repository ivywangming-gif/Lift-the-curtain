"""Only TCN/R2-M; identical causal histories and Train-only normalization.

No rule/grid/model search. Both candidates get the same seeds, optimizer,
maximum epochs and Validation early stopping. Calibration/Test never opened.
"""
import argparse,copy,fcntl,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from train_sim5090_expa_v2 import load_histories,normalization,sha,write_json,save_torch
from sim5090_expa_r5_models import make_model,METHODS,MAX_FRAMES

SOURCE_NAMES=('sim5090_expa_r5_models.py','sim5090_expa_v2_models.py','sim5090_core_models.py',
              'sim5090_predictive_memory.py','sim5090_predictive_memory_v5.py','train_sim5090_expa_r5.py')

def selected_indices(n):
    # Fixed past times, no normalization by future final record length.
    return torch.tensor(sorted(set(range(10,n,10))|{n-1}),dtype=torch.long)

def infer(model,row):
    x=row['x'][None];n=len(row['x'])
    return model(x,torch.tensor([n]))

def audit_model(model,row):
    model.eval();x=row['x'];state=None;stream=[];ms=[]
    with torch.inference_mode():
        for t in range(len(x)):
            start=time.perf_counter_ns();z,state=model.step(x[t:t+1][None],state)
            stream.append(z['logit'][0,-1]);ms.append((time.perf_counter_ns()-start)/1e6)
        actual=torch.stack(stream);offline=infer(model,row)['logit'][0]
        stream_error=float((actual-offline).abs().max())
        future=x.clone();cut=max(1,len(x)//2);future[cut:]=torch.randn_like(future[cut:])*2
        prefix=model(future[None],torch.tensor([len(x)]))['logit'][0,:cut]
        future_error=float((prefix-offline[:cut]).abs().max())
        # A fresh episode must not inherit the preceding episode's GRU/cache.
        reset=model.step(x[:1][None],None)[0]['logit'][0,0]
        reset_error=float((reset-offline[0]).abs())
    if max(stream_error,future_error,reset_error)>2e-4:raise ValueError('R5_CAUSAL_OR_STREAMING_INCONSISTENCY')
    return dict(stream_vs_offline_logit_max_abs=stream_error,future_perturbation_prefix_error=future_error,
        new_episode_reset_error=reset_error,inference_ms_p50=float(np.median(ms)),inference_ms_p95=float(np.percentile(ms,95)))

def run(args):
    torch.set_num_threads(2)
    cohort_path=Path(args.cohort).resolve();cohort=json.loads(cohort_path.read_text());out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'train.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data,names,groups=load_histories(cohort,cohort_path,'exploratory')
        data=[r for r in data if r['e']['label']>=0]
        training=[r for r in data if r['e']['split']=='train'];validation=[r for r in data if r['e']['split']=='validation']
        if not all({r['e']['label'] for r in rr}=={0,1} for rr in (training,validation)):raise ValueError('R5_REQUIRES_BOTH_CLASSES_TRAIN_AND_VALIDATION')
        for r in data:
            if len(r['x'])>MAX_FRAMES:raise ValueError('R5_COMMON_HISTORY_RANGE_EXCEEDED')
        mean,std=normalization(training,names,groups)
        sources={n:sha(Path(__file__).parent/n) for n in SOURCE_NAMES}
        methods=tuple(args.method) if getattr(args,'method',None) else METHODS
        if len(set(methods))!=len(methods) or any(m not in METHODS for m in methods):
            raise ValueError('R5_ONLY_REGISTERED_CANDIDATES')
        settings=dict(methods=list(methods),seeds=[50900,50901,50902,50903,50904],max_epochs=args.epochs,
            patience=8,learning_rate=.001,weight_decay=.01,gradient_clip=5.,sample_hz=20,device='cpu',
            loss='mean BCE at fixed causal 0.5s increments and last valid observation; no response/value loss',
            max_frames=MAX_FRAMES,history_scope=cohort.get('history_scope','short_only_not_long_deployment_certified'))
        manifest=dict(schema='EXPA_R5_FROZEN_TRAINING',cohort_path=str(cohort_path),cohort_sha256=sha(cohort_path),
            cohort=cohort,settings=settings,feature_names=names,feature_groups=groups,source_sha256=sources)
        mp=out/'frozen_training_manifest.json'
        if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError('R5_IMMUTABLE_TRAINING_MANIFEST')
        write_json(mp,manifest);selected=[]
        for method in methods:
            for seed in settings['seeds']:
                dest=out/f'{method}_seed{seed}';dest.mkdir(exist_ok=True);rp=dest/'result.json'
                if rp.exists():
                    r=json.loads(rp.read_text())
                    if sha(r['checkpoint'])!=r['checkpoint_sha256']:raise ValueError('R5_CHECKPOINT_HASH')
                    selected.append(r);continue
                torch.manual_seed(seed);model=make_model(method,names,groups,mean,std,response=False)
                opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
                best=float('inf');beststate=None;bestepoch=0;curve=[];updates=0
                resume=dest/'resume.pt'
                if resume.exists():
                    z=torch.load(resume,map_location='cpu',weights_only=True);model.load_state_dict(z['model']);opt.load_state_dict(z['optimizer'])
                    best,beststate,bestepoch,curve,updates=z['best'],z['beststate'],z['bestepoch'],z['curve'],z['updates']
                for epoch in range(len(curve),args.epochs):
                    model.train();losses=[]
                    for idx in np.random.default_rng(seed+epoch).permutation(len(training)):
                        row=training[idx];logit=infer(model,row)['logit'][0,selected_indices(len(row['x']))]
                        loss=F.binary_cross_entropy_with_logits(logit,torch.full_like(logit,float(row['e']['label'])))
                        if not torch.isfinite(loss):raise ValueError('R5_NONFINITE_LOSS')
                        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();updates+=1;losses.append(float(loss.detach()))
                    model.eval();vl=[]
                    with torch.inference_mode():
                        for row in validation:
                            y=infer(model,row)['logit'][0,selected_indices(len(row['x']))]
                            vl.append(float(F.binary_cross_entropy_with_logits(y,torch.full_like(y,float(row['e']['label'])))))
                    score=float(np.mean(vl));curve.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_loss=score))
                    if score<best-1e-5:best,beststate,bestepoch=score,copy.deepcopy(model.state_dict()),epoch+1
                    save_torch(resume,dict(model=model.state_dict(),optimizer=opt.state_dict(),best=best,beststate=beststate,bestepoch=bestepoch,curve=curve,updates=updates))
                    write_json(out/'training_status.json',dict(status='ACTUAL_TRAINING',method=method,seed=seed,epoch=epoch+1,optimizer_updates=updates))
                    if epoch+1-bestepoch>=8:break
                model.load_state_dict(beststate);checks=audit_model(model,max(training,key=lambda r:len(r['x'])))
                cp=dest/'model.pt';save_torch(cp,dict(model=beststate,method=method,seed=seed,mean=mean,std=std,
                    feature_names=names,feature_groups=groups,cohort_sha256=sha(cohort_path),source_sha256=sources,
                    settings=settings,lambda_response=0.,normal_response=None))
                preds=[]
                model.eval()
                with torch.inference_mode():
                    for row in data:
                        values=infer(model,row)['p_trav'][0].tolist()
                        preds.append(dict(episode_id=row['e']['episode_id'],split=row['e']['split'],label=row['e']['label'],
                            physical_family=row['e']['physical_family'],timestamps=row['t'].tolist(),p_trav=values))
                pp=dest/'causal_predictions.json';write_json(pp,dict(rows=preds,checkpoint_sha256=sha(cp),test_calibration_confirmation_opened=False))
                result=dict(method=method,seed=seed,lambda_response=0.,checkpoint=str(cp),checkpoint_sha256=sha(cp),
                    cohort_sha256=sha(cohort_path),curve=curve,best_epoch=bestepoch,best_validation_loss=best,
                    actual_optimizer_updates=updates,checkpoint_parameters=sum(p.numel() for p in model.parameters()),
                    causal_checks=checks,predictions=str(pp),prediction_sha256=sha(pp),test_used_for_selection=False)
                write_json(rp,result);selected.append(result)
        result=dict(schema='EXPA_R5_TWO_CANDIDATE_TRAINING',status='COMPLETED',selected=selected,
            actual_completed_fits=len(selected),cohort_sha256=sha(cohort_path),
            test_calibration_confirmation_histories_opened=False,history_scope=settings['history_scope'])
        write_json(out/'results.json',result);write_json(out/'training_status.json',dict(status='COMPLETED',actual_completed_fits=len(selected)))
        print(json.dumps(dict(status='COMPLETED',fits=len(selected),output=str(out))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cohort',required=True);p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--method',choices=METHODS,action='append',help='Only for the independently confirmed selected-model phase; omitted means both candidates.')
    run(p.parse_args())
