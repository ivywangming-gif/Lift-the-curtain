"""Actual frozen-model common-window and acquisition-confound diagnostics.

Only Train/Validation are opened. Full length is explicitly an illegal,
posthoc diagnostic. No checkpoint, threshold or raw trial is modified.
"""
import copy,itertools,json,os
os.environ.setdefault('OMP_NUM_THREADS','1')
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from run_sim5090_core_v4_experiment_a import A,ROOT,read,write,sha
from train_sim5090_expa_v2 import load_histories,normal_residual_features
from sim5090_expa_v2_models import make_model
from sim5090_core_rules import CoreRules,DEFAULT

OUT=A/'continuation_r4/confound_audit';TIMES=(.5,1.,1.25,1.5,2.)


def metrics(rows):
    c=Counter(('TP'if p else'FN')if e['label'] else('FP'if p else'TN')for e,p in rows)
    P=c['TP']+c['FN'];B=c['TN']+c['FP'];n=P+B
    return dict(P=P,B=B,n=n,configs=len({e['physical_config_id']for e,p in rows}),outer_families=len({e['physical_family']for e,p in rows}),
        confusion=dict(c),accuracy=(c['TP']+c['TN'])/n if n else None,
        balanced_accuracy=(c['TP']/P+c['TN']/B)/2 if P and B else None,
        false_pass=c['FP']/B if B else None,false_reject=c['FN']/P if P else None,
        threshold=.5,risk_certified=False)


def linear_fit(X,y):
    a=np.asarray(X,dtype=float);m=a.mean(0);s=a.std(0).clip(.001);z=np.c_[(a-m)/s,np.ones(len(a))]
    reg=np.eye(z.shape[1]);reg[-1,-1]=0
    w=np.linalg.solve(z.T@z+.1*reg,z.T@np.asarray(y))
    return m,s,w


def linear_predict(fit,X):
    m,s,w=fit;return np.c_[(np.asarray(X)-m)/s,np.ones(len(X))]@w>=.5


def prefix(r,t):
    elapsed=r['t']-r['t'][0]
    if float(elapsed[-1])+1e-7<t:return None
    idx=int(torch.searchsorted(elapsed,torch.tensor(t+1e-7,dtype=elapsed.dtype),right=True))-1
    if idx<0 or abs(float(elapsed[idx])-t)>1e-6:return None
    return dict(r,x=r['x'][:idx+1],t=r['t'][:idx+1],phase=r['phase'][:idx+1])


def infer(fit,data):
    p=Path(fit['checkpoint'])
    if sha(p)!=fit['checkpoint_sha256']:raise ValueError('CHECKPOINT_CHANGED')
    s=torch.load(p,map_location='cpu',weights_only=True)
    for name,h in s['source_sha256'].items():
        if sha(ROOT/'scripts/round4070_g'/name)!=h:raise ValueError('FROZEN_MODEL_SOURCE_CHANGED:'+name)
    model=make_model(s['method'],s['feature_names'],s['feature_groups'],s['mean'],s['std'],
        response=any(k.startswith('heads.response_heads.')for k in s['model']))
    model.load_state_dict(s['model'],strict=True);model.eval();rows=[]
    with torch.inference_mode():
        for r in data:
            if r['e']['label']<0:continue
            for t in TIMES:
                rr=prefix(r,t)
                if rr is None:continue
                normal=s.get('normal_response')
                residual=normal_residual_features(rr,normal,s['feature_names'],s['feature_groups'],s['response_layout'])[None]if normal is not None else None
                out=model(rr['x'][None],torch.tensor([len(rr['x'])]),residual)
                prob=float(out['p_trav'][0,-1]);rows.append(dict(method=fit['method'],seed=fit['seed'],episode_id=r['e']['episode_id'],split=r['e']['split'],label=r['e']['label'],
                    physical_config_id=r['e']['physical_config_id'],physical_family=r['e']['physical_family'],elapsed_s=t,
                    actual_current_phase=str(rr['phase'][-1]),actual_reference_mean_x_m=float(rr['x'][-1,REFERENCE_COLUMNS].mean()),p_trav=prob,pred=int(prob>=.5)))
    return rows


def select_rules(data,names):
    train=[r for r in data if r['e']['label']>=0 and r['e']['split']=='train'];val=[r for r in data if r['e']['label']>=0 and r['e']['split']=='validation'];selected={};candidates=[]
    for kind in('E1','E2'):
        for progress,tracking,w in itertools.product((.04,.08,.15),(.03,.045),((0.,)if kind=='E1'else(.1,.3,.5))):
            settings=dict(DEFAULT,version='EXPA_R4_TRAIN_VALIDATION_RULES_V1',minimum_progress_m=progress,instant_tracking_increase_rad=tracking,
                selection='Prespecified grid, Train/Validation only; no Test or Calibration')
            scored={}
            for split,dd in(('train',train),('validation',val)):
                rr=[]
                for r in dd:
                    rule=CoreRules(names,kind,w,settings)
                    for t,x,phase in zip(r['t']-r['t'][0],r['x'],r['phase']):rule.observe(float(t),x.numpy(),str(phase))
                    rr.append((r['e'],int(rule.finalize()['decision']=='PASSABLE')))
                scored[split]=metrics(rr)
            m=scored['validation'];score=m['balanced_accuracy']-.5*m['false_pass']
            candidates.append(dict(kind=kind,settings=settings,window_s=w,score=score,metrics=scored))
        best=max((c for c in candidates if c['kind']==kind),key=lambda c:(c['score'],-c['window_s']))
        selected[kind]=best
    write(OUT/'RULE_SELECTION.json',dict(revision='EXPA_R4_TRAIN_VALIDATION_RULES_V1',selection_criterion='Validation balanced accuracy -0.5*false-pass; grid frozen before scoring; no test use',selected=selected,candidates=candidates,
        responsive_semantics='CONTINUE, never early PASSABLE',formal_risk_calibration=False))


def main():
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    pointer=read(A/'LATEST_TRAINING.json');td=Path(pointer['output']);manifest=read(td/'frozen_training_manifest.json');res=read(td/'results.json')
    c=manifest['cohort'];data,names,groups=load_histories(c,td/'frozen_training_manifest.json','exploratory')
    global REFERENCE_COLUMNS
    REFERENCE_COLUMNS=[i for i,n in enumerate(names)if n.endswith('/reference_progress/x')]
    control=[i for i,n in enumerate(names)if groups[i]=='action'or n.startswith('v5_phase/')or n.endswith('/reference_progress/x')]
    tr=[];va=[]
    for r in data:
        if r['e']['label']<0:continue
        for t in TIMES[:4]:
            q=prefix(r,t)
            if q is None:continue
            (tr if r['e']['split']=='train'else va).append((r,q,t))
    baselines=[]
    for label,name in((1,'ALWAYS_PASSABLE'),(0,'ALWAYS_BLOCKED')):
        for t in TIMES[:4]:baselines.append(dict(method=name,elapsed_s=t,metrics=metrics([(r['e'],label)for r,q,tt in va if tt==t])))
    for label,feature in(('CURRENT_ELAPSED_TIME',lambda r,q,t:np.asarray([t])),('CURRENT_REFERENCE_AND_PHASE',lambda r,q,t:q['x'][-1,control].numpy())):
        fit=linear_fit([feature(*x)for x in tr],[x[0]['e']['label']for x in tr])
        predictions=linear_predict(fit,[feature(*x)for x in va])
        for t in TIMES[:4]:baselines.append(dict(method=label,elapsed_s=t,metrics=metrics([(x[0]['e'],int(p))for x,p in zip(va,predictions)if x[2]==t])))
    # Future length is forbidden in deployment: fit a threshold on Train only.
    def length(r):return float(r['t'][-1]-r['t'][0])
    train=[r for r in data if r['e']['label']>=0 and r['e']['split']=='train'];val=[r for r in data if r['e']['label']>=0 and r['e']['split']=='validation']
    vals=sorted({length(r)for r in train});thresholds=[(a+b)/2 for a,b in zip(vals,vals[1:])]
    threshold=max(thresholds,key=lambda t:sum(int(length(r)>t)==r['e']['label']for r in train))
    baselines.append(dict(method='POSTHOC_FULL_LENGTH_ILLEGAL_DEPLOYMENT',threshold_s=threshold,deployable=False,metrics=metrics([(r['e'],int(length(r)>threshold))for r in val])))
    write(OUT/'DIAGNOSTIC_BASELINES.json',baselines)
    select_rules(data,names)
    allrows=[]
    for fit in res['selected']:
        allrows+=infer(fit,data)
        write(OUT/'AUDIT_PROGRESS.json',dict(status='ACTUAL_FROZEN_MODEL_INFERENCE',method=fit['method'],seed=fit['seed'],completed_predictions=len(allrows)))
    write(OUT/'COMMON_WINDOW_PREDICTIONS.json',dict(source_results_sha256=sha(td/'results.json'),threshold=.5,never_test=True,rows=allrows))
    summary=[]
    for method in dict.fromkeys(r['method']for r in allrows):
        for t in TIMES:
            for phase_filter in('ALL_CURRENT_PHASES','ADVANCE'):
                mm=[]
                for seed in range(50900,50905):
                    rr=[r for r in allrows if r['method']==method and r['seed']==seed and r['elapsed_s']==t and r['split']=='validation'and(phase_filter=='ALL_CURRENT_PHASES'or r['actual_current_phase']==phase_filter)]
                    mm.append(dict(seed=seed,**metrics([(r,int(r['pred']))for r in rr])))
                summary.append(dict(method=method,elapsed_s=t,phase_condition=phase_filter,seeds=mm,
                    average_accuracy=float(np.mean([m['accuracy']for m in mm]))if mm[0]['n']else None,
                    average_balanced_accuracy=float(np.mean([m['balanced_accuracy']for m in mm]))if mm[0]['P']and mm[0]['B']else None))
    write(OUT/'COMMON_WINDOW_METRICS.json',summary)
    # Reference-matched bins compare actual current commands; no future
    # length normalization. Coverage is reported instead of extrapolated.
    progress=[]
    for target in(.04,.06,.08):
        fit=next(f for f in res['selected']if f['method']=='R2'and f['seed']==50900)
        matched=[]
        for r in val:
            ref=r['x'][:,REFERENCE_COLUMNS].mean(-1);idx=torch.nonzero((ref>=target)&torch.tensor(r['phase']=='ADVANCE')).flatten()
            if not len(idx):continue
            at=int(idx[0]);matched.append(dict(episode_id=r['e']['episode_id'],label=r['e']['label'],physical_config_id=r['e']['physical_config_id'],physical_family=r['e']['physical_family'],elapsed_s=float(r['t'][at]-r['t'][0]),reference_mean_x_m=float(ref[at]),phase='ADVANCE'))
        progress.append(dict(target_reference_progress_m=target,coverage=metrics([(r,0)for r in matched]),actual_matches=matched,
            predicted_performance='Not scored by reusing a different time window; exact event-matched inference is a separate next analysis'))
    write(OUT/'REFERENCE_PROGRESS_MATCHING.json',progress)
    inventory=dict(actual_features=names,only_train_validation=True,forbidden_input_names=[n for n in names if any(s in n.lower()for s in('scene_id','solver','reason','length','role','label','wall'))],
        future_padding='Models receive explicit actual prefix lengths; MLP-H pads missing past only. Existing saved future-mutation checks retained.',
        reference_plan='Online worker extrapolates current progress/frozen state; no actual future state or terminal reason read.',
        phase='Current ADVANCE/HOLD one-hot is legal but response/controller mediated and may be a shortcut; ADVANCE-only metrics reported.',
        future_length_stump_deployable=False,label_censoring_confound_unresolved=True,
        model_future_checks={f"{f['method']}_{f['seed']}":f.get('causal_checks')for f in res['selected']})
    write(OUT/'INPUT_AUDIT.json',inventory)
    R=ROOT/'research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a'
    text=['Experiment A 采集截断与共同时间窗实际审计','',f'冻结训练结果：{td}；仅Train/Validation；65个真实冻结模型重新做严格前缀推理。',
        '',f'完整记录长度事后诊断：Train选择阈值{threshold:.6f}s，Validation准确率{baselines[-1]["metrics"]["accuracy"]:.3f}。该特征含未来信息，禁止部署及正式排名。',
        '', '下表为五初始化均值；0.5阈值仅诊断。P/B/配置/家族为实际可用数量，不把多前缀当独立episode。','',
        '|方法|窗口s|P/B|配置/家族|Accuracy|Balanced Accuracy|','|---|---:|---|---|---:|---:|']
    for q in summary:
        if q['phase_condition']!='ALL_CURRENT_PHASES':continue
        m=q['seeds'][0];text.append(f"|{q['method']}|{q['elapsed_s']}|{m['P']}/{m['B']}|{m['configs']}/{m['outer_families']}|{q['average_accuracy']}|{q['average_balanced_accuracy']}|")
    text+=['','完整诊断基线、每seed混淆矩阵/FP/FN、当前阶段限定指标及动作参考匹配覆盖分别保存于outputs/.../experiment_a/continuation_r4/confound_audit。',
        '该分析不能证明时序、双手或R2优势。先排除采集/动作进度混杂，再进行独立校准和物理在线评价。']
    (R/'EXPA_R4_CENSORING_AUDIT_ZH.md').write_text('\n'.join(text)+'\n')
    write(OUT/'AUDIT_PROGRESS.json',dict(status='COMPLETED_ACTUAL_COMMON_WINDOW_AUDIT',models=65,actual_predictions=len(allrows),report=str(R/'EXPA_R4_CENSORING_AUDIT_ZH.md')))
    print(dict(status='COMPLETED',models=65,actual_predictions=len(allrows),posthoc_length_accuracy=baselines[-1]['metrics']['accuracy']),flush=True)


if __name__=='__main__':main()
