"""Versioned, causal E1/E2. Frozen historical E1 files/semantics are preserved.

These are uncalibrated engineering candidates until Train/Validation supports
selection. RESPONSIVE remains CONTINUE; only the complete budget can admit PASS.
"""
import argparse
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_core_dataset import OUT,REP

DEFAULT=dict(version='CORE_RULES_V1_UNCALIBRATED',instant_tracking_increase_rad=.045,
    load_increase_nm=4.,minimum_progress_m=.15,minimum_progress_ratio=.7,
    body_tilt_max=.12,windows_s=[.1,.3,.5],selection='Engineering initialization; NOT selected on Test; replace only using Train/Validation')

class CoreRules:
    def __init__(self,names,kind='E1',window=.3,thresholds=None):
        self.names=names;self.kind=kind;self.window=window;self.p=thresholds or DEFAULT;self.rows=[];self.times=[];self.last=[]
        self.i={n:i for i,n in enumerate(names)};self.baseline=None
    def observe(self,t,x,phase):
        x=np.asarray(x);self.rows.append(x);self.times.append(float(t));a=np.asarray(self.rows);tt=np.asarray(self.times)
        # Baseline is the first actual current sample, never a class-specific control.
        if self.baseline is None:self.baseline=x.copy()
        window=a[tt>=t-self.window]if self.kind=='E2'else a[-1:]
        votes={};score=[]
        for side in ('left','right'):
            arm=[i for i,n in enumerate(self.names)if n.startswith('tracking_error/'+side+'_')and any(k in n for k in ('shoulder','elbow','wrist'))]
            effort=[i for i,n in enumerate(self.names)if n.startswith('effort/'+side+'_')and any(k in n for k in ('shoulder','elbow','wrist'))]
            tracking=float(np.sqrt((window[:,arm]**2).mean()))
            baseline_tracking=float(np.sqrt((self.baseline[arm]**2).mean()))
            load=float(np.mean(np.linalg.norm(window[:,effort]-self.baseline[effort],axis=1)))
            progress=float(x[self.i[side+'/delta/x']]);vx=float(np.mean(window[:,self.i[side+'/velocity/x']]))
            # Reference progress is independently recorded FK target from the known reference.
            # Do not divide in HOLD or when no positive reference increment exists.
            refidx=self.i.get(side+'/reference_progress/x');ref=float(x[refidx])if refidx is not None else None
            ratio=None if phase!='ADVANCE'or ref is None or ref<=.005 else progress/ref
            resist=(tracking-baseline_tracking>self.p['instant_tracking_increase_rad']and load>self.p['load_increase_nm'])
            # Zero HOLD velocity by itself is deliberately not evidence of obstruction.
            blocked=phase=='ADVANCE'and resist and vx<.012 and ratio is not None and ratio<.5
            body=[self.i['body/projected_gravity_'+s]for s in ('x','y')]
            stable=float(np.linalg.norm(x[body]))<self.p['body_tilt_max']
            admissible=stable and not resist and progress>=self.p['minimum_progress_m']and(ref is not None and ref>.005 and progress/ref>=self.p['minimum_progress_ratio'])
            state='BLOCKED_EVIDENCE'if blocked else'RESPONSIVE_CONTINUE'if not resist else'HOLD_AND_REASSESS'
            votes[side]=dict(state=state,progress_m=progress,reference_progress_m=ref,progress_ratio=ratio,tracking_rms_rad=tracking,load_change_nm=load,velocity_mps=vx,admissible_at_full_budget=bool(admissible))
            score.append(progress-tracking)
        # Online output before completed bounded history is CONTINUE/HOLD, not a reference label.
        action='HOLD'if all(v['state']=='BLOCKED_EVIDENCE'for v in votes.values())else'CONTINUE'
        result=dict(time_s=float(t),phase=phase,action=action,votes=votes,candidate=('left','right')[int(np.argmax(score))])
        self.last=result;return result
    def finalize(self):
        r=dict(self.last);eligible=[s for s,v in r['votes'].items()if v['admissible_at_full_budget']]
        r['decision']='PASSABLE'if eligible else'BLOCKED';r['candidate']=max(eligible,key=lambda s:r['votes'][s]['progress_m'])if eligible else None
        r['binary_budget_mapping']='Lack of sufficient PASS evidence at budget -> BLOCKED; positive truth then counts FN'
        return r

def run():
    audit=read(OUT/'run_audit_v1.json');results=[]
    for row in audit['jobs']:
        if row['split'].lower()not in('train','validation'):continue
        if row.get('history')is None:continue
        meta=row['history'];path=ROOT/meta['observations_path']
        if sha(path)!=meta['observations_sha256']:raise ValueError('CORE_RULE_HISTORY_HASH_MISMATCH')
        with np.load(path,allow_pickle=False)as d:
            for kind,w in [('E1',0.),('E2',.1),('E2',.3),('E2',.5)]:
                rule=CoreRules(d['feature_names'].tolist(),kind,w)
                events=[rule.observe(t,x,str(p))for t,x,p in zip(d['timestamps'],d['observations'],d['phase'])]
                results.append(dict(run_id=row['id'],physical_status=row['status'],kind=kind,window_s=w,final=rule.finalize(),events=events,observation_sha256=meta['observations_sha256'],reference_truth_not_used=True,online_robot_control=False))
    write(OUT/'rules_initial_actual.json',dict(schema='CORE_RULES_INITIAL_ACTUAL',settings=DEFAULT,results=results,metrics_status='WAITING_FOR_INDEPENDENT_REFERENCE_LABELS_AND_VALIDATION',uncalibrated=True))
    cohort=read(OUT/'cohort_v1.json');truths={run:e['labels']for e in cohort['episodes']if e['split']=='train'for run in e['source_runs']}
    preliminary={}
    for kind,w in [('E1',0.),('E2',.1),('E2',.3),('E2',.5)]:
        counts={k:0 for k in('TP','TN','FP','FN')};errors=[]
        for r in results:
            if r['kind']!=kind or r['window_s']!=w or r['run_id']not in truths:continue
            labels=truths[r['run_id']];target=1 if 1 in labels.values()else 0 if set(labels.values())=={0}else None
            if target is None:continue
            pred=int(r['final']['decision']=='PASSABLE');key=('TP'if pred else'FN')if target else('FP'if pred else'TN');counts[key]+=1
            if pred!=target:errors.append(dict(run_id=r['run_id'],kind=key,side_labels=labels,actual_decision=r['final']['decision']))
        preliminary[f'{kind}_{w}s']=dict(**counts,errors=errors,scope='Train only; uncalibrated initial rules, not a method ranking')
    formal_truths={run:e['labels']for e in cohort['episodes']if e['split']=='train'and e.get('formal_eligible')for run in e['source_runs']}
    formal={}
    for kind,w in [('E1',0.),('E2',.1),('E2',.3),('E2',.5)]:
        counts={k:0 for k in('TP','TN','FP','FN')}
        for r in results:
            if r['kind']!=kind or r['window_s']!=w or r['run_id']not in formal_truths:continue
            labels=formal_truths[r['run_id']];y=1 if 1 in labels.values()else 0 if set(labels.values())=={0}else None
            if y is not None:
                pred=int(r['final']['decision']=='PASSABLE');counts[('TP'if pred else'FN')if y else('FP'if pred else'TN')]+=1
        formal[f'{kind}_{w}s']=counts
    scope=dict(cohort_sha256=sha(OUT/'cohort_v1.json'),all_train_reference_ids=sorted(truths),formal_train_reference_ids=sorted(formal_truths),pilot_reference_ids=sorted(set(truths)-set(formal_truths)),legacy_initial_check_includes_pilots=True)
    write(REP/'E1_E2_EXECUTION_STATUS.json',dict(status='COMPLETED_OFFLINE_INITIAL_RUN'if results else'WAITING_FOR_DATA',actual_histories=len({r['run_id']for r in results}),actual_rule_evaluations=len(results),train_reference_check=preliminary,formal_train_reference_check=formal,evaluation_scope=scope,trained_or_calibrated=False,online_robot_control=False,test_and_confirmation_not_opened=True))
    return results
if __name__=='__main__':run()
