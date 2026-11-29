from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/round4070_g'))
import copy
import numpy as np
import torch
import pytest
from sim5090_v5_mechanisms import (fit_free_response,ResidualInputMemory,
    prefix_similarity,consistency_loss,matched_history_pairs)
from calibrate_sim5090_v5_episode_risk import calibrate,episode_decision

NAMES=['q/left_elbow_joint','q/right_elbow_joint','imu/x','v5_phase/CENTRAL_PROBE','candidate/side']
GROUPS=['left','right','body','action','action']


def row(scene='BI_A03_EMPTY_CONTROL',split='train',group='g',family='f'):
    return dict(episode=dict(episode_id=group,scene_id=scene,split=split,group=group,matched_family=family),
        branch='right',x=torch.randn(40,5),t=torch.arange(40,dtype=torch.float64)*.05)


def test_a11_train_empty_only_and_causal_streaming():
    torch.manual_seed(5);r=row();held=row(split='test');held['x'][:]=10000
    free=fit_free_response([r],NAMES,GROUPS,[0,1,2]);other=fit_free_response([r,held],NAMES,GROUPS,[0,1,2])
    torch.testing.assert_close(free['weight'],other['weight'])
    m=ResidualInputMemory(NAMES,GROUPS,torch.zeros(5),torch.ones(5),free).eval()
    x=r['x'][None];changed=x.clone();changed[:,20:]=1000
    with torch.no_grad():
        out=m(x,torch.tensor([40]))['probabilities']
        torch.testing.assert_close(out[:,:20],m(changed,torch.tensor([40]))['probabilities'][:,:20])
        state=None;ys=[]
        for i in range(40):
            y,state=m.step(x[:,i],state);ys.append(y['probabilities'])
        torch.testing.assert_close(out,torch.cat(ys,1),atol=1e-6,rtol=1e-5)
    with pytest.raises(ValueError):fit_free_response([held],NAMES,GROUPS,[0])


def test_a12_causal_divergence_mask_never_reactivates_and_backward():
    from sim5090_predictive_memory_v5 import PhasePredictiveMemory
    a=row('BI_A01_BASIC_CLOTH');b=copy.deepcopy(a);b['episode']['scene_id']='BI_B_WALL_08CM'
    b['episode']['group']='wall';b['x'][20,0]+=20
    weights=prefix_similarity(a,b,torch.ones(5),NAMES,GROUPS)
    assert torch.all(weights[:20]==1) and torch.all(weights[20:]==0)
    changed=copy.deepcopy(b);changed['x'][30:]=999
    torch.testing.assert_close(weights[:20],prefix_similarity(a,changed,torch.ones(5),NAMES,GROUPS)[:20])
    m=PhasePredictiveMemory(NAMES,GROUPS)
    loss,info=consistency_loss(m,a,b,torch.ones(5),NAMES,GROUPS);loss.backward()
    assert np.isfinite(float(loss.detach())) and info['active_frames']==20
    assert matched_history_pairs([a,b])
    b['episode']['split']='calibration';assert not matched_history_pairs([a,b])


def episode():
    def look(t,p,label):return dict(time_s=t,probabilities_now=[0.,p],labels_now=[-1,label],
        label_kind='Y_now',truth_source='ACTUAL_INITIAL_STATE_PREFIX_REPLAY',protection_allows_attempt=True)
    return dict(episode_id='e',family='f',group='g',split='calibration',overall_reference=1,
        opportunities=[look(2,.8,0),look(6,.99,1)])


def test_whole_episode_calibration_does_not_treat_later_success_as_early_success():
    e=episode();assert episode_decision(e,.7)['failed']
    assert not episode_decision(e,.95)['failed']
    cal=calibrate([e]);assert not cal['online_release_supported'] and cal['threshold']>1
    assert cal['choices'][0]['metrics']['actual_release_failure_rate']==1.
    assert episode_decision(e,cal['threshold'])['decision']=='BLOCKED'
    e['split']='test'
    with pytest.raises(ValueError):calibrate([e])


def test_yref_and_unknown_are_rejected_as_current_release_truth():
    e=episode();e['opportunities'][0]['label_kind']='Y_ref'
    with pytest.raises(ValueError,match='Y_ref'):episode_decision(e,.7)
    e=episode();e['opportunities'][0]['labels_now'][1]=-1
    with pytest.raises(ValueError,match='lacks actual Y_now'):episode_decision(e,.7)


def test_e1_tie_prefers_right_and_never_invents_a_pass():
    from sim5090_v5_e1_online import select_candidate
    assert select_candidate({})=='right'
    assert select_candidate({'left':dict(rule='RESPONSIVE'),'right':dict(rule='BLOCKED')})=='left'
    assert select_candidate({},['left','right']) is None


def test_timeout_is_unlabelled_and_opening_precedes_body_advance():
    from sim5090_natural_v5_policy import ReferencePolicy
    p=ReferencePolicy(5.4,1.2);p.transition('PASSAGE',0,'fixture',0)
    args=(np.array([4.9,-.25,.74]),np.array([[5.3,.1,1.],[5.3,-.6,1.]]),np.array([0.,0.]),
        np.zeros(14),np.zeros(14),lambda x,v:(x,v),np.zeros(14),lambda x,u:u,False,0.,0.,0.)
    assert p.step(1,*args)[1] is None
    p.step(36,*args);assert p.reference_success is None and 'UNVALIDATED' in p.reference_reason


def test_opening_proxy_does_not_silently_disable_all_body_advance():
    from sim5090_natural_v5_policy import ReferencePolicy
    p=ReferencePolicy(5.4,1.2);p.transition('PASSAGE',0,'fixture',0)
    hands=np.array([[5.3,-.03,1.15],[5.3,-.47,1.13]])  # actual 0.44m separation
    args=(np.array([4.9,-.25,.74]),hands,np.array([0.,0.]),np.zeros(14),np.zeros(14),
        lambda x,v:(x,v),np.zeros(14),lambda x,u:u,False,0.,0.,0.)
    _,command,_=p.step(8,*args)
    assert command is not None and command[1]<=.12


def test_empty_only_does_not_unlock_mass_collection():
    from sim5090_v5_readiness import readiness
    completed=[dict(scene_id='BI_A03_EMPTY_CONTROL',status='REFERENCE_AUDITED',side_label=1,seed=31)]
    result=readiness(completed)
    assert not result['scale_allowed'] and 'ordinary_cloth_reproducible_pass' in result['blocking']


def test_development_calibration_reports_uncertainty_without_claiming_risk_guarantee():
    first=episode();second=copy.deepcopy(first);second.update(family='f2',group='g2',episode_id='e2',overall_reference=0)
    for look in second['opportunities']:look.update(probabilities_now=[0.,.1],labels_now=[-1,0])
    result=calibrate([first,second])
    assert result['online_release_supported'] and not result['risk_bound_supported']
    assert 'DEVELOPMENT_ONLY' in result['online_scope']
    assert not result['conditional_release_failure_claim']


def test_model_direction_uses_observed_scores_and_never_retries_same_candidate():
    from sim5090_natural_v5_policy import ReferencePolicy
    p=ReferencePolicy(5.4,1.2,decision_mode='model');p.episode_started=0
    p.model_side_scores=[.9,.1]
    args=(np.array([4.7,0,.74]),np.array([[5.1,.13,1.],[5.1,-.13,1.]]),np.array([-.1,-.1]),
        np.zeros(14),np.zeros(14),lambda x,v:(x,v),np.zeros(14),lambda x,u:u,False,0.,0.,0.)
    p.transition('UNLOAD',0,'fixture',0);p.step(10,*args);assert p.side=='left'
    p.attempted=['left'];p.transition('UNLOAD',0,'fixture',0);p.step(10,*args);assert p.side=='right'
    p.attempted=['left','right'];p.transition('UNLOAD',0,'fixture',0);p.step(10,*args);assert p.phase=='RETREAT'


def test_readiness_requires_current_executor_and_repeated_real_curtain_pass():
    from sim5090_v5_readiness import readiness
    from sim5090_natural_v5_policy import PROTOCOL
    def result(scene,label,seed=31):return dict(scene_id=scene,side_label=label,seed=seed,status='REFERENCE_AUDITED',protocol_revision=PROTOCOL['id'])
    rows=[result('BI_A03_EMPTY_CONTROL',1),result('BI_A02_RIGID_BOARD',0),result('BI_A01_BASIC_CLOTH',1)]
    assert not readiness(rows)['scale_allowed']
    rows.append(result('BI_A01_BASIC_CLOTH',1,32));assert readiness(rows)['scale_allowed']
    rows[-1]['protocol_revision']='OLD_EXECUTOR';assert not readiness(rows)['scale_allowed']


def test_a12_command_divergence_disables_matching_without_unpairing_feedback():
    a=row('BI_A01_BASIC_CLOTH');b=copy.deepcopy(a)
    b['x'][10,4]+=100
    weight=prefix_similarity(a,b,torch.ones(5),NAMES,GROUPS)
    assert (weight[:10]==1).all() and (weight[10:]==0).all()


def test_passage_has_the_same_original_native_speed_protection_as_probe():
    from sim5090_natural_v5_policy import hand_speed_violation
    for phase in ('SIDE_PROBE','PASSAGE'):
        assert hand_speed_violation(phase,[0.,0.],np.array([[.2102,0,0],[0,0,0]]))
        assert hand_speed_violation(phase,[0.,0.],np.array([[0,.5396,0],[0,0,0]]))
        assert not hand_speed_violation(phase,[0.,0.],np.array([[.19,.1,0],[0,0,0]]))
