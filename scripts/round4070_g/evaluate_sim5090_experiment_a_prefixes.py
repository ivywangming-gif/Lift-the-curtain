"""Frozen fits on shared real Experiment A histories, CPU only, no fitting.

Protocol transfer is DEVELOPMENT only. This does not masquerade as the older
frozen Validation evaluation and never opens Test/Confirmation/Calibration.
"""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
from pathlib import Path
import numpy as np
import torch
from run_sim5090_core_v4_experiment_a import A,ROOT,queue,read,write,sha
from run_sim5090_core_v4_online import training_identity
from evaluate_sim5090_core_v4_frozen import restore_checkpoint,infer,prefix_row
from sim5090_core_rules import CoreRules,DEFAULT
from train_sim5090_core_v4 import load_histories,validate_cohort
from report_sim5090_experiment_a import csvout,R
from sim5090_core_v4_dataset import causal_history,raw_probe_return


def evaluate():
    cp=A/'COHORT_DEVELOPMENT.json';cohort=read(cp)
    episodes=[e for e in cohort['episodes']if e['split']in('train','validation')]
    # A clean early-stopped online history can be compared offline using an
    # independently established exact-configuration label. It is explicitly
    # model-stopped/truncated, never a full-budget capture or new training data.
    # Every frozen fit receives the identical actually available history.
    catalog=read(A/'CATALOG.json')['jobs']
    from run_sim5090_core_v4_experiment_a import REV
    from report_sim5090_experiment_a import analysis_family
    results={r['id']:r for r in read(A/'RESULTS.json')['rows']}
    existing={(e['physical_config_id'],e['label'])for e in episodes if e['label']>=0}
    for item in catalog:
        if item['role']!='online' or item['protocol_revision']!=REV or item['split']not in('train','validation'):continue
        row=results[item['id']];label={'P':1,'B':0}.get(row['label'],-1)
        if label<0 or (item['physical_config_id'],label)in existing or row['status']!='COMPLETED':continue
        if row.get('execution_status')!='DECISION_COMPLETE_AND_RETRACTED':continue
        history=causal_history(item,A/'histories')
        returned=raw_probe_return(Path(item['run']),history,quality_annotation_only=True)
        if not returned['valid'] or history.get('truncated_technical'):continue
        episodes.append(dict(episode_id=item['id'],split=item['split'],physical_config_id=item['physical_config_id'],
            physical_family=analysis_family(item),scene_id=item['scene_id'],label=label,history=history,
            label_evidence=dict(reason=row['reference_reason'],truth_from_model=False,raw_return=returned),
            protocol_revision=REV,formal_eligible=False,
            role='OFFLINE_SHARED_MODEL_STOPPED_PREFIX_NOT_FULL_BUDGET',
            model_conditioned_history_length=True,classification_training_eligible=False))
        existing.add((item['physical_config_id'],label))
    if not episodes:
        write(A/'PREFIX_EVALUATION_STATUS.json',dict(status='WAITING_FOR_ACTUAL_REFERENCE_HISTORIES',research_complete=False));return
    cohort=dict(cohort,episodes=episodes);cohort.pop('utc',None)
    validate_cohort(cohort,'exploratory')
    identity=queue.digest(cohort);directory=A/'frozen_prefixes'/identity
    directory.mkdir(exist_ok=True,parents=True)
    snapshot=directory/'cohort.json'
    if not snapshot.exists():write(snapshot,cohort)
    training,manifest_path,results_path,manifest,fits=training_identity()
    dest=directory/(sha(manifest_path)+'_predictions.json')
    if dest.exists():
        result=read(dest)
        csvout(R/'SHARED_HISTORY_FROZEN_PREFIX_PREDICTIONS.csv',result['predictions'])
        return result
    for name,digest in manifest['source_sha256'].items():
        if sha(ROOT/'scripts/round4070_g'/name)!=digest:raise ValueError('FROZEN_SOURCE_CHANGED:'+name)
    data,names,groups=load_histories(cohort,snapshot,'exploratory')
    if names!=manifest['feature_names']or groups!=manifest['feature_groups']:raise ValueError('INPUT_SCHEMA_CHANGED')
    predictions=[]
    torch.set_num_threads(1)
    for fit in fits['selected']:
        model,state=restore_checkpoint(fit,manifest)
        with torch.inference_mode():
            for row in data:
                elapsed=(row['t']-row['t'][0]).numpy();indices=[]
                for deadline in np.arange(.5,float(elapsed[-1])+1e-7,.5):
                    at=np.flatnonzero(elapsed<=deadline+1e-7)
                    if len(at):indices.append((float(deadline),int(at[-1]),False))
                indices.append((float(elapsed[-1]),len(elapsed)-1,True))
                for deadline,index,final in indices:
                    output=infer(model,state,prefix_row(row,index));p=float(output['p_trav'][0,-1])
                    e=row['e'];predictions.append(dict(episode_id=e['episode_id'],split=e['split'],physical_family=e['physical_family'],physical_config_id=e['physical_config_id'],scene_id=e['scene_id'],label=e['label'],method=fit['method'],seed=fit['seed'],checkpoint_sha256=fit['checkpoint_sha256'],history_sha256=e['history']['observations_sha256'],prefix_s=deadline,is_full_available_history=final,p_trav=p,diagnostic_prediction_0p5=int(p>=.5),scope='OFFLINE_PREFIX_REPLAY_PROTOCOL_TRANSFER_UNCALIBRATED',robot_control=False,model_conditioned_history_length=e.get('model_conditioned_history_length',False),role=e.get('role')))
    rule_rows=[]
    for row in data:
        for kind,window in [('E1',0.),('E2',.3)]:
            rule=CoreRules(names,kind,window,dict(DEFAULT));first_block=None;streak=0
            for index,(t,x,phase)in enumerate(zip(row['t'],row['x'],row['phase'])):
                event=rule.observe(float(t-row['t'][0]),x.numpy(),str(phase))
                blocked=all(v['state']=='BLOCKED_EVIDENCE'for v in event['votes'].values())and str(phase)=='ADVANCE'
                streak=streak+1 if blocked else 0
                if first_block is None and streak>=3:first_block=float(t-row['t'][0])
            final=rule.finalize()
            rule_rows.append(dict(episode_id=row['e']['episode_id'],method=kind,label=row['e']['label'],first_early_block_s=first_block,full_budget_decision=final['decision'],final_votes=final['votes'],scope='OFFLINE_RULE_REPLAY_NOT_PHYSICAL_CONTROL'))
    result=dict(status='ACTUAL_SHARED_PREFIX_EVALUATION_COMPLETE',scope='DEVELOPMENT_PROTOCOL_TRANSFER_ONLY',cohort_sha256=sha(snapshot),training_manifest_sha256=sha(manifest_path),histories=len(data),frozen_fits=len(fits['selected']),predictions=predictions,rules=rule_rows,test_calibration_confirmation_opened=False,normalization_refit=False,training_performed=False)
    write(dest,result);csvout(R/'SHARED_HISTORY_FROZEN_PREFIX_PREDICTIONS.csv',predictions)
    write(A/'PREFIX_EVALUATION_STATUS.json',dict(status=result['status'],output=str(dest),histories=len(data),frozen_fits=len(fits['selected']),utc=queue.now(),research_complete=False))
    return result


if __name__=='__main__':evaluate()
