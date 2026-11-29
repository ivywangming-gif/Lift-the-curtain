"""Calibrate an ENTIRE repeated-look rule on independent Calibration families.

Input probabilities must come from a frozen Y_now checkpoint; every evaluated
opportunity needs an actual same-prefix early-execution reference. Y_ref cannot
replace these outcomes. Family maxima handle repeated observations/repeats.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import beta
from run_sim5090_v1 import read,write,sha

GRID=(.5,.6,.7,.8,.9,.95,.975,1.000001)


def episode_decision(e,threshold,mode='fixed_probability'):
    opportunities=sorted(e['opportunities'],key=lambda o:o['time_s'])
    if mode=='fixed_budget':opportunities=opportunities[-1:]
    for look_index,o in enumerate(opportunities):
        p=np.asarray(o['probabilities_now'],float)
        if p.shape!=(2,) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid current probabilities')
        side=0 if p[0]>p[1] else 1  # Equal -> right; same for all methods.
        if mode=='r3' and not o.get('continue_cost_validated',False):raise ValueError('R3 online value not independently validated')
        if mode=='r3' and look_index<len(opportunities)-1 and o['continue_cost']<min(20*(1-p[side]),o['p_any_ref']):continue
        if p[side]<threshold or not o.get('protection_allows_attempt',False):continue
        if o.get('label_kind')!='Y_now' or o.get('truth_source')!='ACTUAL_INITIAL_STATE_PREFIX_REPLAY':
            raise ValueError('Cannot use Y_ref as Y_now')
        if o['labels_now'][side] not in (0,1):raise ValueError('Selected opportunity lacks actual Y_now; no negative imputation')
        return dict(decision='PASSABLE',side=side,time_s=o['time_s'],failed=o['labels_now'][side]==0)
    return dict(decision='BLOCKED',side=None,time_s=opportunities[-1]['time_s'] if opportunities else 0.,failed=False)


def evaluate(episodes,threshold,mode):
    rows=[]
    for e in episodes:
        d=episode_decision(e,threshold,mode);y=e.get('overall_reference',-1)
        rows.append(dict(episode_id=e['episode_id'],family=e['family'],group=e['group'],
            reference_truth=y,false_reject=y==1 and d['decision']=='BLOCKED',
            false_pass=y==0 and d['decision']=='PASSABLE',**d))
    released=[r for r in rows if r['decision']=='PASSABLE']
    families=sorted({r['family'] for r in rows});bad={f:any(r['failed'] for r in rows if r['family']==f) for f in families}
    return dict(rows=rows,n=len(rows),released=len(released),failures=sum(r['failed'] for r in rows),
        reference_labels_known=sum(r['reference_truth'] in (0,1) for r in rows),
        reference_truth_unknown=sum(r['reference_truth'] not in (0,1) for r in rows),
        actual_release_failure_rate=sum(r['failed'] for r in rows)/max(1,len(released)),
        false_pass=sum(r['false_pass'] for r in rows)/max(1,sum(r['reference_truth']==0 for r in rows)),
        false_reject=sum(r['false_reject'] for r in rows)/max(1,sum(r['reference_truth']==1 for r in rows)),
        coverage=1.,families=len(families),bad_families=sum(bad.values()))


def calibrate(episodes,mode='fixed_probability',target=.05,alpha=.05):
    if not episodes or any(e['split']!='calibration' for e in episodes):raise ValueError('Calibration families ONLY')
    choices=[]
    for threshold in GRID:
        metrics=evaluate(episodes,threshold,mode);n=metrics['families'];k=metrics['bad_families']
        # Finite-grid union bound; one Bernoulli MAX per independent family.
        upper=float(beta.ppf(1-alpha/len(GRID),k+1,n-k)) if k<n else 1.
        supported=upper<=target and metrics['released']>0
        # Pure software development may evaluate an empirical calibrated rule
        # under the unchanged independent physical supervisor. Do not turn a
        # wide interval into a formal 5% claim or silently demand that claim as
        # an authorization condition for protected virtual experiments.
        both_classes={e.get('overall_reference',-1) for e in episodes}=={0,1}
        eligible=bool(metrics['families']>=2 and both_classes and metrics['released']>0
            and metrics['false_pass']<=target and metrics['actual_release_failure_rate']<=target)
        choices.append(dict(threshold=threshold,metrics=metrics,family_risk_upper=upper,
            supported=supported,development_rule_eligible=eligible))
    supported=[c for c in choices if c['development_rule_eligible']]
    best=min(supported,key=lambda c:(c['metrics']['false_reject'],-c['metrics']['released'],c['threshold'])) if supported else choices[-1]
    return dict(mode=mode,threshold=best['threshold'],online_release_supported=bool(supported),
        risk_bound_supported=best['supported'],
        online_scope='BOUNDED_VIRTUAL_DEVELOPMENT_ONLY; independent physical supervisor remains mandatory',
        choices=choices,target=target,confidence=1-alpha,
        risk_unit='ANY bad release across all looks and repeats in one independent Calibration family',
        conditional_release_failure_claim=False,
        limitation='Family-level unconditional bad-release control does not guarantee the conditional release-failure target.',
        final_outputs=['PASSABLE','BLOCKED'],test_used=False,Y_ref_is_Y_now=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=('fixed_budget','fixed_probability','r3'),default='fixed_probability');a=p.parse_args()
    source=read(a.predictions)
    if source.get('probability_semantics')!='Y_now' or not source.get('frozen_checkpoint_sha256'):
        raise ValueError('Frozen actual early-execution probability registration required')
    # Filter BEFORE calibration; never inspect Test labels to choose the rule.
    cal=[e for e in source['episodes'] if e['split']=='calibration']
    if any(e['family'] in {c['family'] for c in cal} for e in source['episodes'] if e['split']!='calibration'):
        raise ValueError('Cross-role family leakage')
    result=calibrate(cal,a.mode);result['source_sha256']=sha(a.predictions)
    result['frozen_checkpoint_sha256']=source['frozen_checkpoint_sha256'];write(a.output,result)


if __name__=='__main__':main()
