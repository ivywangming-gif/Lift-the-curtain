from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/round4070_g'))
import numpy as np
import torch
import pytest
from sim5090_natural_v5_policy import ReferencePolicy,final_navigation_decision,candidate_offset
from sim5090_predictive_memory_v5 import PhasePredictiveMemory,planned_response_mask


def test_binary_navigation_budget_counts_uncertainty_as_rejection():
    for p in ([.99,.99],[.5,.5],[.01,.01]):
        result=final_navigation_decision(p,[False,False],False)
        assert result['action']=='BLOCKED' and result['final']
    assert final_navigation_decision([.99,.2],[True,False],False)['action']=='PASSABLE'
    assert final_navigation_decision([.8,.2],[False,False],True)['action']=='CONTINUE'
    assert candidate_offset(.50) is None


def test_unload_requires_actual_withdrawal_before_lateral_motion():
    p=ReferencePolicy(5.4,1.2);p.transition('UNLOAD',0,'test',0)
    def call(depth,tracking):
        return p.step(10,np.array([4.7,0,.8]),np.array([[5.4,.1,1],[5.4,-.1,1]]),
            np.array([depth,depth]),np.zeros(14),np.zeros(14),lambda x,v:(x,v),
            np.zeros(14),lambda x,u:u,False,tracking,0.,0.,step=2000)
    call(-.01,.01);assert p.phase=='UNLOAD'
    call(-.1,.2);assert p.phase=='UNLOAD'
    call(-.1,.01);assert p.phase=='REPOSITION'
    assert p.reference_success is None


@pytest.mark.parametrize('memory,prediction',[(False,False),(True,False),(False,True),(True,True)])
def test_v5_phase_memory_streaming_padding_and_future(memory,prediction):
    names=['q/left_elbow_joint','q/right_elbow_joint','imu/x','v5_phase/CENTRAL_PROBE','candidate/side']
    groups=['left','right','body','action','action'];torch.manual_seed(3)
    m=PhasePredictiveMemory(names,groups,memory=memory,prediction=prediction,response_indices=[0,1]).eval()
    x=torch.randn(2,29,5);length=torch.tensor([29,13])
    with torch.no_grad():
        out=m(x,length);changed=x.clone();changed[:,12:]=100
        torch.testing.assert_close(out['probabilities'][:,:12],m(changed,length)['probabilities'][:,:12])
        single=m(x[1:2,:13],torch.tensor([13]));torch.testing.assert_close(out['final_probabilities'][1],single['final_probabilities'][0])
        state=None;rows=[]
        for t in range(29):
            y,state=m.step(x[:,t],state);rows.append(y['probabilities'])
        torch.testing.assert_close(out['probabilities'][out['valid']],torch.cat(rows,1)[out['valid']],atol=1e-6,rtol=1e-5)


def test_response_plan_does_not_cross_intervening_phase_changes():
    t=torch.arange(20,dtype=torch.float64)*.05;phase=torch.zeros(20,dtype=torch.long);phase[4:8]=1
    mask=planned_response_mask(t,phase,torch.ones(20,3,dtype=torch.bool))
    assert not mask[0,2] and mask[9,0]


def test_formal_split_rejects_matched_family_leakage():
    from train_sim5090_v5_formal import split_integrity
    cohort=dict(episodes=[dict(episode_id='a',group='a',matched_family='outer1',split='train'),
                          dict(episode_id='b',group='b',matched_family='outer1',split='test')])
    with pytest.raises(ValueError,match='matched_family'):split_integrity(cohort)


@pytest.mark.parametrize('method',['M2','M3','JOINT_TIME_SHUFFLE','REPOSITION_RESET'])
def test_formal_prefix_paths_never_consume_later_frames(method):
    from train_sim5090_v5_formal import make_model,forward
    names=['q/left_elbow_joint','q/right_elbow_joint','imu/x','v5_phase/REPOSITION','candidate/side']
    groups=['left','right','body','action','action'];torch.manual_seed(71)
    model=make_model(method,names,groups,torch.zeros(5),torch.ones(5),[0,1]).eval()
    x=torch.randn(140,5);x[:,3]=0;x[112:,3]=1
    row=dict(x=x,t=torch.arange(140,dtype=torch.float64)*.05)
    with torch.no_grad():
        original=forward(model,method,row)[0][0]
        changed=x.clone();changed[105:]=100
        other=forward(model,method,dict(x=changed,t=row['t']))[0][0]
        short=forward(model,method,dict(x=x[:101],t=row['t'][:101]))[0][0]
        torch.testing.assert_close(original,other,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(original,short,atol=1e-6,rtol=1e-5)


def test_wrong_side_failure_is_reported_separately_from_binary_confusion():
    from train_sim5090_v5_formal import risk_metrics
    result=risk_metrics([dict(truth=1,decision='PASSABLE',selected_side_truth=0),
                         dict(truth=1,decision='BLOCKED',selected_side_truth=1)])
    assert result['TP']==1 and result['FN']==1 and result['FP']==0
    assert result['selected_side_failures']==1 and result['binary_coverage']==1.


def test_effective_groups_ignore_aliases_and_keep_wall_mirror_families_together():
    import copy
    from sim5090_v5_grouping import identity
    base=dict(scene_config=dict(scene_id='original',geometry=dict(kind='surface',columns=25,center_y_m=0.),
        physics=dict(density_kg_m3=240.),topology=dict(kind='LEFT_EDGE'),sheets=[]))
    alias=copy.deepcopy(base);alias['scene_config']['scene_id']='different_alias'
    assert identity(base)==identity(alias)
    wall=copy.deepcopy(base);wall['scene_config']['wall']=dict(initial_gap_m=.02)
    assert identity(base)['group']!=identity(wall)['group']
    assert identity(base)['matched_family']==identity(wall)['matched_family']
    mirror=copy.deepcopy(base);mirror['scene_config']['topology']['kind']='RIGHT_EDGE'
    assert identity(base)['matched_family']==identity(mirror)['matched_family']
    assert identity(base)['split']==identity(wall)['split']==identity(mirror)['split']


def test_new_response_and_memory_heads_receive_finite_gradients():
    names=['q/left_elbow_joint','q/right_elbow_joint','imu/x','v5_phase/CENTRAL_PROBE','candidate/side']
    model=PhasePredictiveMemory(names,['left','right','body','action','action'],memory=True,prediction=True,response_indices=[0,1])
    x=torch.randn(1,61,5);out=model(x,torch.tensor([61]))
    loss=out['joint_logits'].square().mean()+out['response'].square().mean();loss.backward()
    assert torch.isfinite(model.stage_memory.q.weight.grad).all()
    assert torch.isfinite(model.plan_response[-1].weight.grad).all()


def test_recovery_tracks_fixed_selected_lateral_target():
    p=ReferencePolicy(5.4,1.2);p.transition('RETREAT',0,'test',0);targets=[]
    def walk(target,speed):targets.append(target);return None
    p.step(1,np.array([5.1,-.34,.8]),np.array([[5.4,-.2,1],[5.4,-.4,1]]),
        np.zeros(2),np.zeros(14),np.zeros(14),walk,np.zeros(14),lambda x,u:u,False,.01,0.,0.,step=200)
    assert targets[0][1]==p.y and targets[0][1]!=-.34
