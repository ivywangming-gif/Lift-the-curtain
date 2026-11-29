"""Frozen E1 raw-rule audit on the SAME current legal V5 prefixes.

RESPONSIVE remains cautious exploration. This file intentionally does not turn
it into a probability or pretend that an online release adapter was validated.
"""
import csv
import numpy as np
from run_sim5090_v1 import ROOT,read,sha,write
from if_else_baseline import Reference,load_thresholds,feature_indices,_single_features,classify
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
from collision_clearance import _rotations


def audit(data,out):
    old=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'
    frozen=read(old/'e1_adapter_diagnostic01.json')
    for run,digest in frozen['reference_hashes'].items():
        if sha(old/'g1'/run/'synchronized_bilateral_diagnostic.npz')!=digest:raise ValueError('Frozen E1 EMPTY bytes changed')
    refs={s:Reference(s,tuple(frozen['reference_hashes']),v['progress_m'],np.array(v['effort_mean']),v['tracking_rms']) for s,v in frozen['references'].items()}
    thresholds=load_thresholds(ROOT/'configs/proprioceptive_thresholds.json');rows=[]
    from train_sim5090_v5_formal import prefix_ids
    for r in data:
        source=ROOT/r['episode']['reference_branches'][r['branch']]
        with np.load(source/'synchronized_bilateral_diagnostic.npz',allow_pickle=False) as f:
            raw={k:f[k] for k in ('q','qdot','q_cmd','pd_effort_proxy','root','hand_pos','hand_vel','physics_time_s')}
        # The exported observation timestamps are exact source samples.
        start=int(np.searchsorted(raw['physics_time_s'],float(r['t'][0])-1e-7))
        rotation,_=_rotations(raw['root'][start:start+1,3:],1e-4);rotation=rotation[0]
        for cutoff in prefix_ids(r['t']):
            end=float(r['t'][cutoff]);ids=np.flatnonzero((raw['physics_time_s']>=max(float(r['t'][0]),end-2.)-1e-7)&(raw['physics_time_s']<=end+1e-7))
            if len(ids)<2:continue
            # Strict native clock tolerance: avoid a floating rounding boundary
            # adding a 2.005-second frozen E1 window.
            while raw['physics_time_s'][ids[-1]]-raw['physics_time_s'][ids[0]]>2.+1e-9:ids=ids[1:]
            columns=[];names=[]
            for key,prefix in (('q','q'),('q_cmd','q_cmd'),('pd_effort_proxy','effort')):
                columns.append(raw[key][ids]);names.extend(prefix+'/'+n for n in OFFICIAL_POLICY_JOINT_ORDER)
            for side,hand in (('left',0),('right',1)):
                delta=(raw['hand_pos'][ids,hand]-raw['hand_pos'][start,hand])@rotation
                vel=raw['hand_vel'][ids,hand]@rotation
                columns.extend((delta[:,0:1],vel[:,0:1]));names.extend((side+'_hand_delta_initial_b/x',side+'_hand_velocity_initial_b/x'))
            x=np.concatenate(columns,-1);indices=feature_indices(names)
            for side in ('left','right'):
                features=_single_features(x,raw['physics_time_s'][ids],side,indices,thresholds,refs[side])
                decision=classify(features,thresholds)
                rows.append(dict(episode_id=r['episode']['episode_id'],scene_id=r['episode']['scene_id'],branch=r['branch'],
                    side=side,split=r['episode']['split'],legal_cutoff_s=end,reference_truth=r['episode']['labels'][side],
                    raw_rule=decision,exploration_action='CONTINUE' if decision=='RESPONSIVE' else 'RETRACT_OR_REPOSITION',
                    **features))
    with (out/'M0_E1_RAW_RULE_AUDIT.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['episode_id']);w.writeheader();w.writerows(rows)
    write(out/'M0_OPERATIONAL_STATUS.json',dict(frozen_rule_unchanged=True,raw_prefix_rows=len(rows),
        responsive_is_passable=False,operational_comparison='PENDING_VALIDATED_CAUTION_AND_CANDIDATE_EXECUTION_ADAPTER',
        no_fake_all_pass_or_all_reject_score=True,threshold_sha256=sha(ROOT/'configs/proprioceptive_thresholds.json'),
        reference_sha256=sha(old/'e1_adapter_diagnostic01.json')))
