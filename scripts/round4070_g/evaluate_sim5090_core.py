"""Episode-wide calibration and one frozen-cohort evaluation; never tune on Test.

An unknown reference side stays unknown. Resource-truncated/technical runs do
not enter this evaluator. Bootstrap units are matched physical families, not
frames or training seeds. No evaluation here certifies real early release.
"""
import json
from pathlib import Path
import numpy as np
import torch
from run_sim5090_v1 import read,write,sha
from sim5090_core_dataset import OUT
from train_sim5090_core import load,make,infer,response_fields
from sim5090_predictive_memory import joint_probabilities


def truth(labels):
    vals=list(labels.values())
    return 1 if 1 in vals else 0 if vals==[0,0]else None


def metrics(rows):
    counts={k:0 for k in ('TP','TN','FP','FN')};brier=[];known_choice=[]
    for r in rows:
        y=truth(r['labels'])
        if y is None:continue
        pred=int(r['decision']=='PASSABLE')
        counts[('TP'if pred else'FN')if y else('FP'if pred else'TN')]+=1
        brier.append((r['p_any_final']-y)**2)
        if pred and r['labels'][r['selected_side']]!=-1:known_choice.append(r['labels'][r['selected_side']]==1)
    tp,tn,fp,fn=(counts[k]for k in ('TP','TN','FP','FN'))
    div=lambda x,n:float(x/n)if n else None
    recall=div(tp,tp+fn);specificity=div(tn,tn+fp)
    return dict(**counts,n=tp+tn+fp+fn,accuracy=div(tp+tn,tp+tn+fp+fn),
        balanced_accuracy=None if recall is None or specificity is None else(recall+specificity)/2,
        precision=div(tp,tp+fp),recall=recall,F1=div(2*tp,2*tp+fp+fn),
        false_pass=div(fp,fp+tn),false_reject=div(fn,fn+tp),
        brier=float(np.mean(brier))if brier else None,
        side_selection_known_reference_n=len(known_choice),side_selection_accuracy=float(np.mean(known_choice))if known_choice else None,
        final_binary_decision_coverage=1. if brier else None,
        actual_passage_failure_rate=None,actual_early_release_not_evaluated=True)


def apply_threshold(rows,threshold):
    result=[]
    for r in rows:
        passes=[i for i,p in enumerate(r['prefix_probabilities'])if p['any']>=threshold]
        i=passes[0]if passes else len(r['prefix_probabilities'])-1;p=r['prefix_probabilities'][i]
        result.append(dict(**r,decision='PASSABLE'if passes else'BLOCKED',
            selected_side='left'if p['left']>p['right']else'right',
            decision_prefix_index=i,threshold=threshold,
            stop_reason='OFFLINE_PREFIX_THRESHOLD'if passes else'BUDGET_EXHAUSTED_BINARY_REJECT'))
    return result


def grouped_ci(rows,repeats=1000):
    groups=sorted({r['family']for r in rows});keys=('accuracy','balanced_accuracy','false_pass','false_reject','brier')
    if len(groups)<2:return dict(status='INSUFFICIENT_INDEPENDENT_FAMILIES',families=len(groups))
    rng=np.random.default_rng(50901);samples={k:[]for k in keys}
    for _ in range(repeats):
        draw=rng.choice(groups,len(groups),replace=True);m=metrics([r for g in draw for r in rows if r['family']==g])
        for k in keys:
            if m[k]is not None:samples[k].append(m[k])
    return dict(unit='matched_physical_family',families=len(groups),bootstrap_repeats=repeats,
        intervals_95={k:np.quantile(v,[.025,.975]).tolist()if v else None for k,v in samples.items()})


def evaluate(dest):
    dest=Path(dest)
    if(dest/'evaluation.json').exists():return read(dest/'evaluation.json')
    frozen=read(dest/'frozen_training_manifest.json');cohort=frozen['cohort']
    eligible=[e for e in cohort['episodes']if e.get('formal_eligible',False)and e['split']in('calibration','test')]
    support={s:{truth(e['labels'])for e in eligible if e['split']==s}for s in('calibration','test')}
    if any(v!={0,1}for v in support.values()):
        return dict(status='WAITING_FOR_DATA',reason='Independent Calibration and Test need both reference classes',confirmation_not_opened=True)
    data,names,groups=load(eligible);selected=read(dest/'selected_by_validation.json')['results'];all_results=[]
    for fit in selected:
        state=torch.load(fit['checkpoint'],weights_only=True,map_location='cpu');fields=response_fields(names)
        model=make(fit['method'],names,groups,state['mean'],state['std'],fields);model.load_state_dict(state['model']);model.eval();rows=[]
        if sha(fit['checkpoint'])!=fit['checkpoint_sha256']:raise ValueError('FROZEN_WEIGHT_CHANGED')
        with torch.no_grad():
            for r in data:
                logits,_,ids=infer(model,fit['method'],r,names,groups,state['mean'],state['std'],fit['seed']);p=joint_probabilities(logits)
                e=r['e'];rows.append(dict(episode_id=e['episode_id'],family=e['matched_family'],scene_id=e['scene_id'],split=e['split'],labels=e['labels'],
                    prefix_probabilities=[dict(left=float(a),right=float(b),any=float(c))for a,b,c in p],p_any_final=float(p[-1,2])))
        cal=[r for r in rows if r['split']=='calibration'];candidates=sorted(set([.5,1.000001]+[p['any']for r in cal for p in r['prefix_probabilities']]))
        choices=[]
        for threshold in candidates:
            m=metrics(apply_threshold(cal,threshold))
            if m['false_pass']is not None and m['false_pass']<=.05:choices.append((m['balanced_accuracy'], -threshold,threshold))
        threshold=max(choices)[2]
        predictions=apply_threshold(rows,threshold);test=[r for r in predictions if r['split']=='test']
        path=dest/f"{fit['method']}_seed{fit['seed']}_predictions.json";write(path,dict(rows=predictions,checkpoint_sha256=fit['checkpoint_sha256'],threshold_selected_using='Calibration episode-wide prefix opportunities; Test not used',empirical_calibration_only=True))
        all_results.append(dict(method=fit['method'],seed=fit['seed'],threshold=threshold,predictions=str(path),predictions_sha256=sha(path),
            calibration=metrics(apply_threshold(cal,threshold)),test=metrics(test),test_family_ci=grouped_ci(test),
            per_scene={s:metrics([r for r in test if r['scene_id']==s])for s in sorted({r['scene_id']for r in test})}))
    result=dict(status='COMPLETED',cohort_sha256=frozen['cohort_sha256'],results=all_results,confirmation_not_opened=True,
        early_stopping_physical_risk_not_certified=True,main_method_not_automatically_selected=True)
    write(dest/'evaluation.json',result);return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--training-dir',required=True);a=p.parse_args();torch.set_num_threads(1);print(json.dumps(evaluate(a.training_dir)))
