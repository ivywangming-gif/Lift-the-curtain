"""Independent Calibration policy selection and Train-only R3 value fitting.

An observed<=5% calibration error is not a <=5% population-risk certificate.
Future outcomes are R3 training targets only, never deployment inputs.
"""
from pathlib import Path
import math,itertools
import numpy as np
import torch
from scipy.stats import beta
from run_sim5090_core_v4_experiment_a import A,ROOT,read,write,sha,immutable,queue
from sim5090_expa_v2_models import make_model
from sim5090_expa_r4_evaluation import D,freeze,identity


def history(e):
    p=Path(e['history']['observations_path']);p=p if p.is_absolute()else ROOT/p
    if sha(p)!=e['history']['observations_sha256']:raise ValueError('CALIBRATION_HISTORY_CHANGED')
    with np.load(p,allow_pickle=False)as z:
        return {k:z[k].copy()for k in ('observations','timestamps','phase','feature_names','feature_groups')}


def curve(fit,e):
    h=history(e);s=torch.load(fit['checkpoint'],map_location='cpu',weights_only=True)
    if sha(fit['checkpoint'])!=fit['checkpoint_sha256']:raise ValueError('CALIBRATION_CHECKPOINT_CHANGED')
    model=make_model(s['method'],s['feature_names'],s['feature_groups'],s['mean'],s['std'],response=any(k.startswith('heads.response_heads.')for k in s['model']))
    model.load_state_dict(s['model'],strict=True);model.eval()
    x=torch.tensor(h['observations'],dtype=torch.float32)
    with torch.inference_mode():p=model(x[None],torch.tensor([len(x)]))['p_trav'][0].numpy()
    names=h['feature_names'].tolist();ref=h['observations'][:,[i for i,n in enumerate(names)if n.endswith('/reference_progress/x')]].mean(-1)
    t=h['timestamps']-h['timestamps'][0]
    return dict(episode=e,p=p,t=t,reference=ref,phase=h['phase'])


def value_features(p,t,ref):
    p=np.asarray(p).clip(1e-6,1-1e-6)
    return np.stack((p,-p*np.log(p)-(1-p)*np.log(1-p),np.asarray(t),np.asarray(ref),np.ones_like(p)),axis=-1)


def fit_r3(fit,train):
    X=[];Y=[]
    for e in train:
        c=curve(fit,e);p,t=c['p'],c['t'];future=np.searchsorted(t,t+.5-1e-6);valid=future<len(t)
        if not valid.any():continue
        now=np.flatnonzero(valid);target=np.abs(e['label']-p[now])-np.abs(e['label']-p[future[valid]])-.02*.5
        X.extend(value_features(p[now],t[now],c['reference'][now]));Y.extend(target)
    if not X:return None
    x=np.asarray(X);w=np.linalg.solve(x.T@x+.1*np.eye(5),x.T@np.asarray(Y))
    dest=D/'R3_TRAIN_ONLY_VALUE.json';r=dict(schema='EXPA_R4_TRAIN_ONLY_CONTINUATION_VALUE',weights=w.tolist(),samples=len(Y),
        features=['current_p','current_entropy','elapsed_s','current_reference_progress_m','intercept'],future_horizon_s=.5,
        exploration_cost_per_second=.02,source_checkpoint_sha256=fit['checkpoint_sha256'],
        target='Train-only reduction in absolute probability error after0.5s minus0.02/s cost',train_episode_ids=[e['episode_id']for e in train],
        simulator_truth_in_deployment=False,test_calibration_used_for_value_fit=False)
    write(dest,r);return r


def policy_result(c,b,p,min_t,value=None):
    br=pr=0
    for i,(prob,t)in enumerate(zip(c['p'],c['t'])):
        if t<min_t:continue
        allowed=True if value is None else float(value_features(prob,t,c['reference'][i])@np.asarray(value['weights']))<=0
        br=br+1 if allowed and prob<=b and c['phase'][i]=='ADVANCE'else 0
        pr=pr+1 if allowed and prob>=p and c['phase'][i]=='ADVANCE'else 0
        if br>=3:return 0,float(t),'EARLY_BLOCKED'
        if pr>=3:return 1,float(t),'EARLY_PASSABLE'
    return int(c['p'][-1]>=.5),float(c['t'][-1]),'BUDGET'


def calibrate():
    torch.set_num_threads(1)
    out=D/'A2_POLICY_FREEZE.json'
    if out.exists():return read(out)
    if not(D/'LATEST_TRAINING.json').exists():return None
    # Freeze new complete-reference fits BEFORE opening independent Calibration.
    if (D/'A2_MODEL_FREEZE.json').exists():td=Path(read(D/'A2_MODEL_FREEZE.json')['training_dir'])
    else:td=Path(read(D/'LATEST_TRAINING.json')['output'])
    m=read(td/'frozen_training_manifest.json');res=read(td/'results.json')
    frozen=dict(training_dir=str(td),manifest_sha256=sha(td/'frozen_training_manifest.json'),results_sha256=sha(td/'results.json'),cohort_sha256=m['cohort_sha256'],
        rules_path=str(D/'confound_audit/RULE_SELECTION.json'),rules_sha256=sha(D/'confound_audit/RULE_SELECTION.json'),seed=50900,
        stage='EXPA_R4_COMPLETE_REFERENCE_FROZEN_BEFORE_CALIBRATION',test_selection=False,reference_variant=m['cohort']['reference_variant'])
    immutable(D/'A2_MODEL_FREEZE.json',frozen)
    variant=m['cohort']['reference_variant']
    allc=read(D/('COHORT_'+variant+'.json'))['episodes'];cal=[e for e in allc if e['split']=='calibration'and e['label']>=0]
    if any(len({e['physical_config_id']for e in cal if e['label']==y})<2 for y in(0,1)):return None
    train=[e for e in m['cohort']['episodes']if e['split']=='train'and e['label']>=0]
    trainfamilies={e['physical_family']for e in m['cohort']['episodes']if e['split']in('train','validation')}
    if trainfamilies & {e['physical_family']for e in cal}:raise ValueError('INDEPENDENT_CALIBRATION_FAMILY_LEAKAGE')
    fits=[f for f in res['selected']if f['seed']==50900 and f['method']in('MLP-S','MLP-H','Causal-TCN','R1','R2-M','R2-P','R2')]
    r2=next(f for f in fits if f['method']=='R2');value=fit_r3(r2,train);selected={}
    for fit in fits:
        curves=[curve(fit,e)for e in cal]
        for method,v in [(fit['method'],None)]+([('R3',value)]if fit['method']=='R2'and value is not None else[]):
            candidates=[]
            for b,p,tmin in itertools.product((.01,.05,.1,.2),(.8,.9,.95,.99),(.5,1.,1.25,1.5)):
                rr=[(c,policy_result(c,b,p,tmin,v))for c in curves];P=sum(c['episode']['label']==1 for c,x in rr);B=len(rr)-P
                fp=sum(c['episode']['label']==0 and x[0]==1 for c,x in rr);fn=sum(c['episode']['label']==1 and x[0]==0 for c,x in rr)
                ba=1-.5*(fp/B+fn/P);mt=float(np.mean([x[1]for c,x in rr]));score=ba-2*fp/B-.02*mt
                candidates.append(dict(block_probability_threshold=b,early_pass_probability_threshold=p,minimum_decision_s=tmin,
                    P=P,B=B,false_pass=fp/B,false_reject=fn/P,balanced_accuracy=ba,mean_decision_s=mt,score=score,
                    early_passes=sum(x[2]=='EARLY_PASSABLE'for c,x in rr),early_blocks=sum(x[2]=='EARLY_BLOCKED'for c,x in rr)))
            best=max(candidates,key=lambda c:(c['score'],-c['false_pass'],-c['mean_decision_s']))
            chosen=[(c,policy_result(c,best['block_probability_threshold'],best['early_pass_probability_threshold'],best['minimum_decision_s'],v))for c in curves]
            bcfg={c['episode']['physical_config_id']for c,x in chosen if c['episode']['label']==0};bad={c['episode']['physical_config_id']for c,x in chosen if c['episode']['label']==0 and x[0]==1}
            upper=1. if len(bad)==len(bcfg)else float(beta.ppf(.95,len(bad)+1,len(bcfg)-len(bad)))
            selected[method]=dict(best,checkpoint_sha256=fit['checkpoint_sha256'],early_pass_enabled=best['false_pass']<=.05,
                independent_B_configs=len(bcfg),independent_B_error_configs=len(bad),false_pass_upper95_config_level=upper,
                risk_below5_percent_certified=upper<=.05,calibration_only_not_test=True,
                R3_value_sha256=sha(D/'R3_TRAIN_ONLY_VALUE.json')if method=='R3'else None)
    policy=dict(schema='EXPA_R4_A2_INDEPENDENT_CALIBRATION',models=frozen,selected=selected,model_freeze_sha256=sha(D/'A2_MODEL_FREEZE.json'),
        calibration_episode_ids=[e['episode_id']for e in cal],calibration_family_ids=sorted({e['physical_family']for e in cal}),
        calibration_config_ids=sorted({e['physical_config_id']for e in cal}),selection='balanced_accuracy-2*false_pass-0.02*mean_decision_seconds',
        persistence_updates=3,update_hz=20,development_early_pass_not_formal_risk_certificate=True,
        test_confirmation_used=False,R3_train_only_value_available=value is not None)
    immutable(out,policy);return policy


if __name__=='__main__':print(calibrate())
