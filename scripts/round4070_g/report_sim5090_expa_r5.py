"""R5 paired actual outcomes; missing/failed partners stay in common denominators."""
import csv,json
from pathlib import Path
from collections import Counter
import numpy as np
from run_sim5090_expa_r5 import D,R,SCENES,METHODS,read,write,queue

def optional(p):return read(p) if Path(p).is_file() else {}

def key(r):return (r['split'],r['index'],r['scene'],r.get('execution_revision','R5_BASE'))

def actual_rows(design_rows=None):
    design=design_rows if design_rows is not None else read(D/'PAIRED_EXPERIMENT_DESIGN.json')['configurations']
    if design_rows is None:
        for p in sorted((D/'supplements').glob('*.json')):design+=read(p)['configurations']
    cat=optional(D/'CATALOG.json').get('jobs',[])
    evidence={x['id']:x for x in optional(D/'REFERENCE_EVIDENCE.json').get('references',[])}
    jobs={(key(i['r5_design']),i['method']):i for i in cat}
    rows=[]
    for row in design:
        ref=jobs.get((key(row),'REFERENCE'),{});truth=evidence.get(ref.get('id'),{});label=truth.get('label',-1)
        for method in METHODS:
            item=jobs.get((key(row),method),{});run=Path(item['run']) if item else None
            raw=optional(run/'ordinary_skill_result.json') if run else {}
            trace=optional(run/'online_decision_trace.json') if run else {}
            decision=trace.get('committed_decision') or {};pred=decision.get('decision');source=decision.get('decision_source','NO_DECISION')
            valid=label in (0,1);correct=valid and pred==('PASSABLE' if label else 'BLOCKED')
            returned=False;proof=None;return_error=None
            if raw and not(raw.get('physical_error') or raw.get('technical_error') or raw.get('failures')):
                try:
                    from sim5090_core_v4_dataset import causal_history,raw_probe_return
                    from report_sim5090_experiment_a import rigid_return_audit
                    h=causal_history(item,D/'online_audits')
                    returned=(rigid_return_audit(run,h) if row['scene']=='S3' else raw_probe_return(run,h,True)).get('valid',False)
                    if label==1:
                        from sim5090_core_dataset import _passage_proof
                        proof=_passage_proof(run)
                except Exception as exc:return_error=str(exc)
            task_success=bool(correct and (proof if label==1 else returned))
            active=bool(label==0 and pred=='BLOCKED' and source=='EARLY_EVIDENCE_BLOCKED')
            timings=decision.get('control_timing') or {};stop=timings.get('t_actual_advance_stopped');commit=decision.get('simulation_time_s')
            rows.append(dict(split=row['split'],index=row['index'],scene=row['scene'],scene_id=row['scene_id'],method=method,
                execution_revision=row.get('execution_revision','R5_BASE'),repair_of_task=row.get('repair_of_task'),
                physical_family=ref.get('physical_family',row['outer']['family']+('' if row['scene'] in ('S1','S4','S5','S6') else '_'+row['scene'])),
                physical_config_id=ref.get('physical_config_id'),reference_id=ref.get('id'),reference_label=label,
                reference_reason=truth.get('reason','REFERENCE_NOT_RUN'),initialization_mode=row['mode'],
                id=item.get('id'),run=str(run) if run else None,executed=bool(raw),
                decision=pred,decision_source=source,correct_classification=bool(correct),task_success=task_success,
                return_success=bool(returned),full_passage_proof=proof,return_audit_error=return_error,
                active_correct_B=active,B_decision_s=decision.get('elapsed_probe_s') if label==0 and correct else None,
                actual_stop_delay_s=(stop-commit) if stop is not None and commit is not None else None,
                retract_complete_s=timings.get('t_retract_complete'),
                physical_error=raw.get('physical_error'),technical_error=raw.get('technical_error'),failures=raw.get('failures'),
                checkpoint=(trace.get('fit') or {}).get('checkpoint_sha256'),
                native_visual_frames=optional(run/'r5_execution_scope.json').get('actual_visual_frames') if run else None))
    return rows

def rate(n,d):return n/d if d else None

def metrics(rr):
    v=[r for r in rr if r['reference_label'] in (0,1)];p=[r for r in v if r['reference_label']==1];b=[r for r in v if r['reference_label']==0]
    classified=[r for r in v if r['decision'] in ('PASSABLE','BLOCKED')]
    pr=rate(sum(r['task_success'] for r in p),len(p));br=rate(sum(r['task_success'] for r in b),len(b))
    cp=rate(sum(r['correct_classification'] for r in p),len(p));cb=rate(sum(r['correct_classification'] for r in b),len(b))
    times=[r['B_decision_s'] for r in b if r['active_correct_B'] and r['B_decision_s'] is not None]
    scene_rates=[rate(sum(r['task_success'] for r in v if r['scene']==s),sum(r['scene']==s for r in v)) for s,_,_ in SCENES]
    return dict(valid_reference_denominator=len(v),unknown_reference=len(rr)-len(v),executed=sum(r['executed'] for r in v),
        P_count=len(p),B_count=len(b),P_task_success=pr,B_task_success=br,
        balanced_task_success=None if pr is None or br is None else (pr+br)/2,
        nine_scene_macro_success=float(np.mean(scene_rates)) if all(x is not None for x in scene_rates) else None,
        classification_accuracy=rate(sum(r['correct_classification'] for r in v),len(v)),
        balanced_accuracy=None if cp is None or cb is None else (cp+cb)/2,
        false_pass=rate(sum(r['decision']=='PASSABLE' for r in b),len(b)),
        false_reject=rate(sum(r['decision']=='BLOCKED' for r in p),len(p)),
        decision_coverage=rate(len(classified),len(v)),
        active_correct_B_rate=rate(sum(r['active_correct_B'] for r in b),len(b)),
        B_active_time_mean=float(np.mean(times)) if times else None,
        B_active_time_median=float(np.median(times)) if times else None,
        B_active_time_p90=float(np.percentile(times,90)) if times else None,
        B_active_time_p95=float(np.percentile(times,95)) if times else None,
        budget_fallback=rate(sum(r['decision_source']=='BUDGET_FALLBACK_BLOCKED' for r in v),len(v)),
        no_decision_including_not_run=rate(sum(r['decision'] not in ('PASSABLE','BLOCKED') for r in v),len(v)),
        failure_or_not_run=rate(sum(not r['task_success'] for r in v),len(v)),
        B_deadline_curve=[dict(deadline_s=float(t),correct_active_rate=rate(sum(r['active_correct_B'] and r['B_decision_s'] is not None and r['B_decision_s']<=t for r in b),len(b))) for t in np.arange(0,6.01,.25)])

def paired_interval(rows,split):
    rr=[r for r in rows if r['split']==split and r['reference_label']>=0]
    fam=sorted({r['physical_family'] for r in rr})
    if len(fam)<2 or not all(r['executed'] for r in rr):return dict(families=len(fam),difference_ci95=None,reason='INCOMPLETE_PAIRED_EXECUTION')
    rng=np.random.default_rng(50905);values=[];early_values=[];deadline_values=[]
    for _ in range(1000):
        sample=[r for f in rng.choice(fam,len(fam),replace=True) for r in rr if r['physical_family']==f]
        ms=[]
        for m in METHODS:
            mm=[r for r in sample if r['method']==m];p=[r for r in mm if r['reference_label']==1];b=[r for r in mm if r['reference_label']==0]
            ms.append((np.mean([r['task_success'] for r in p])+np.mean([r['task_success'] for r in b]))/2 if p and b else None)
        if None not in ms:values.append(ms[0]-ms[1])
        bs=[[r for r in sample if r['method']==m and r['reference_label']==0] for m in METHODS]
        if all(bs):
            early_values.append(float(np.mean([r['active_correct_B'] for r in bs[0]])-np.mean([r['active_correct_B'] for r in bs[1]])))
            def auc(b):return float(np.mean([max(0.,1.-r['B_decision_s']/6.) if r['active_correct_B'] and r['B_decision_s'] is not None else 0. for r in b]))
            deadline_values.append(auc(bs[0])-auc(bs[1]))
    return dict(families=len(fam),unit='paired matched outer physical family; TCN minus R2-M',
        valid_bootstraps=len(values),difference_ci95=np.percentile(values,[2.5,97.5]).tolist() if values else None,
        active_B_difference_ci95=np.percentile(early_values,[2.5,97.5]).tolist() if early_values else None,
        deadline_AUC_difference_ci95=np.percentile(deadline_values,[2.5,97.5]).tolist() if deadline_values else None)

def report():
    R.mkdir(parents=True,exist_ok=True);rows=actual_rows()
    write(D/'FULL_PAIRED_RESULT_MATRIX.json',dict(utc=queue.now(),rows=rows,missing_combinations_retained=True))
    flat=[{k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v) for k,v in r.items()} for r in rows]
    with (R/'EXPA_R5_FULL_PAIRED_RESULT_MATRIX.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    groups={sp:{m:metrics([r for r in rows if r['split']==sp and r['method']==m]) for m in METHODS} for sp in ('train','validation','calibration','test','confirmation')}
    scenes={s:{m:metrics([r for r in rows if r['scene']==s and r['method']==m]) for m in METHODS} for s,_,_ in SCENES}
    cis={sp:paired_interval(rows,sp) for sp in ('validation','test','confirmation')}
    summary=dict(utc=queue.now(),splits=groups,scenes=scenes,paired_uncertainty=cis,
        selection='NOT_YET_SUPPORTED',research_complete=False,reference_labels_independent=True,
        interpretation='Missing/no-decision executions remain task failures; false-pass/reject always accompanied by coverage; CI clusters physical families, not seeds')
    write(R/'EXPA_R5_ACTUAL_COMPARISON.json',summary)
    if any(r['decision'] for r in rows):
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(13,3.6))
        for ax,sp in zip(axes,('validation','test','confirmation')):
            for m in METHODS:
                curve=groups[sp][m]['B_deadline_curve']
                if groups[sp][m]['B_count']:ax.step([x['deadline_s'] for x in curve],[x['correct_active_rate'] for x in curve],where='post',label=m)
            ax.set(title=sp,xlabel='Committed BLOCKED deadline (s)',ylabel='All valid B references',ylim=(0,1.02));ax.grid(alpha=.2)
            if ax.lines:ax.legend()
        fig.tight_layout();fig.savefig(R/'EXPA_R5_B_CORRECT_BY_DEADLINE.png',dpi=160);plt.close(fig)
    return summary

def select_if_supported():
    """Validation-only selection, before opening new Test/Confirmation truth."""
    if (D/'METHOD_SELECTION.json').exists():return read(D/'METHOD_SELECTION.json')
    rows=actual_rows();v=[r for r in rows if r['split']=='validation' and r['reference_label']>=0]
    if not all(len({r['physical_config_id'] for r in v if r['scene']==s and r['method']==m})>=5 for s,_,_ in SCENES for m in METHODS):return None
    if not all(r['executed'] for r in v):return None
    ms={m:metrics([r for r in v if r['method']==m]) for m in METHODS};interval=paired_interval(rows,'validation');ci=interval['difference_ci95']
    if ci is None:return None
    acceptable=[m for m in METHODS if ms[m]['balanced_task_success']>=.8 and ms[m]['P_task_success']>=.8 and ms[m]['B_task_success']>=.8 and ms[m]['false_pass']<=.05]
    winner=None;reason=None
    if ci[0]>0 and METHODS[0] in acceptable:winner=METHODS[0];reason='VALIDATION_FAMILY_PAIRED_TASK_SUCCESS_ADVANTAGE'
    if ci[1]<0 and METHODS[1] in acceptable:winner=METHODS[1];reason='VALIDATION_FAMILY_PAIRED_TASK_SUCCESS_ADVANTAGE'
    if ci[0]>=-.05 and ci[1]<=.05 and len(acceptable)==2:
        active=interval.get('active_B_difference_ci95');auc=interval.get('deadline_AUC_difference_ci95')
        if active and active[0]>0:winner=METHODS[0];reason='TASK_EQUIVALENT_PAIRED_ACTIVE_B_ADVANTAGE'
        elif active and active[1]<0:winner=METHODS[1];reason='TASK_EQUIVALENT_PAIRED_ACTIVE_B_ADVANTAGE'
        elif active and auc and active[0]>=-.1 and active[1]<=.1:
            if auc[0]>.05:winner=METHODS[0];reason='TASK_EQUIVALENT_PAIRED_DEADLINE_AUC_ADVANTAGE'
            elif auc[1]<-.05:winner=METHODS[1];reason='TASK_EQUIVALENT_PAIRED_DEADLINE_AUC_ADVANTAGE'
            elif auc[0]>=-.05 and auc[1]<=.05:winner=METHODS[0];reason='TASK_AND_B_DEADLINE_EQUIVALENT_SIMPLER_FEEDFORWARD_DEPLOYMENT'
    if winner is None:return None
    result=dict(method=winner,stage='PROVISIONAL_FROZEN_BEFORE_TEST_CONFIRMATION',reason=reason,metrics=ms,
        paired_ci95=ci,test_or_confirmation_used=False,risk_below5_percent_certified=False,
        validation_ids=sorted(r['id'] for r in v),utc=queue.now())
    from run_sim5090_core_v4_experiment_a import immutable
    immutable(D/'METHOD_SELECTION.json',result);return result

if __name__=='__main__':
    print(json.dumps(report(),ensure_ascii=False))
