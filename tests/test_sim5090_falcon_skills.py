"""Meaningful boundaries of the independent FALCON skill experiment."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/round4070_g'))
from sim5090_falcon_skill_model import FalconSkillActor, candidate_offset, freeze_locomotion_actor


def test_rgbd_command_expansion_preserves_frozen_actor_before_learning():
    from sim5090_falcon_skill_model import expand_condition_input
    torch.manual_seed(102)
    actor=FalconSkillActor();obs=torch.randn(6,575)
    with torch.no_grad():expected=actor(obs).clone()
    expand_condition_input(actor,21)
    with torch.no_grad():actual=actor(torch.cat((obs,torch.randn(6,21)),1))
    torch.testing.assert_close(actual,expected,atol=1e-7,rtol=1e-6)


def test_stage2_requires_actual_capability_not_successful_process(tmp_path,monkeypatch):
    import json
    import run_sim5090_falcon_skill_queue as queue
    monkeypatch.setattr(queue,'OUT',tmp_path)
    path=tmp_path/'queue'/'heldout';path.mkdir(parents=True)
    records=[dict(id='heldout',status='COMPLETED')]
    (path/'foundation_metrics.json').write_text(json.dumps(dict(all_profiles_pass=False,rows=[dict(foundation_gate=False)])))
    assert not queue.foundation_gate(['heldout'],records)[0]
    (path/'foundation_metrics.json').write_text(json.dumps(dict(all_profiles_pass=True,rows=[dict(foundation_gate=True)])))
    assert queue.foundation_gate(['heldout'],records)[0]
    assert not queue.foundation_gate(['absent'],records)[0]


def test_contact_readiness_does_not_relabel_quality_or_open_stage2(tmp_path,monkeypatch):
    import json
    import run_sim5090_falcon_skill_queue as queue
    monkeypatch.setattr(queue,'OUT',tmp_path)
    p=tmp_path/'queue'/'evaluation';p.mkdir(parents=True)
    result=dict(all_profiles_pass=False,rows=[dict(foundation_gate=False,checks=dict(completed=True,reach=True,unwanted_motion=False))])
    (p/'foundation_metrics.json').write_text(json.dumps(result))
    (p/'hand_motion_audit.json').write_text(json.dumps(dict(every_physics_step=True,peaks_per_env_norm_and_world_x_mps=[[.49,.27]])))
    completed=[dict(id='evaluation',status='COMPLETED')]
    assert queue.foundation_gate(['evaluation'],completed,contact_evaluation_only=True)[0]
    assert not queue.foundation_gate(['evaluation'],completed)[0]
    assert json.loads((p/'foundation_metrics.json').read_text())==result
    result['rows'][0]['checks']['reach']=False
    (p/'foundation_metrics.json').write_text(json.dumps(result))
    assert not queue.foundation_gate(['evaluation'],completed,contact_evaluation_only=True)[0]


def test_oversized_ppo_step_restores_actor_and_adam_before_native_rollout():
    from sim5090_falcon_skill_model import bounded_actor_step
    torch.manual_seed(7)
    actor=FalconSkillActor()
    optimizer=torch.optim.Adam(actor.parameters(),lr=1.)
    observations=torch.randn(4,575)*.1
    old=actor.distribution(observations)
    mean,std=old.loc.detach().clone(),old.scale.detach().clone()
    before={k:v.clone() for k,v in actor.state_dict().items()}
    actor(observations).square().mean().backward()
    rejected,proposed,retained=bounded_actor_step(actor,optimizer,observations,mean,std)
    assert rejected and proposed>.02 and retained==pytest.approx(0.)
    assert not optimizer.state
    assert all(torch.equal(actor.state_dict()[k],v) for k,v in before.items())
    optimizer.param_groups[0]['lr']=1.e-7
    optimizer.zero_grad()
    actor(observations).square().mean().backward()
    rejected,proposed,retained=bounded_actor_step(actor,optimizer,observations,mean,std)
    assert not rejected and retained<=.02
    assert optimizer.state
    assert any(not torch.equal(actor.state_dict()[k],v) for k,v in before.items())
from lift_curtain.control.falcon_contract import OnnxReferencePolicy


def test_official_actor_parity_and_deployment_upper_mask():
    path = ROOT/'external_inputs/falcon/g1_29dof.onnx'
    if not path.exists():
        pytest.skip('External frozen actor is not checked into Git')
    actor, audit = FalconSkillActor.warm_start(path, 'cpu')
    assert audit['raw_two_branch_max_abs_error'] < 2.e-5
    assert audit['original_optimizer_restored'] is False
    observations = np.random.default_rng(10).normal(0, .1, (7, 575)).astype(np.float32)
    expected = np.concatenate([OnnxReferencePolicy(path)(x[None]) for x in observations])
    with torch.no_grad():
        actual = actor(torch.from_numpy(observations)).numpy()
    np.testing.assert_allclose(actual[:, :15], expected[:, :15], atol=2.e-5)
    np.testing.assert_array_equal(actual[:, 15:], 0.)


def test_candidate_is_geometric_not_step_count_or_label():
    assert candidate_offset(1.2, .5, .05) == pytest.approx(.3)
    with pytest.raises(ValueError, match='GEOMETRICALLY_INFEASIBLE'):
        candidate_offset(.5, .5, .05)


def test_ground_guard_uses_link_frame_and_analytic_curved_support():
    from types import SimpleNamespace
    from sim5090_falcon_skills import NativeSkills
    env=NativeSkills.__new__(NativeSkills)
    env.torch=torch
    env.robot=SimpleNamespace(data=SimpleNamespace(
        body_link_quat_w=torch.tensor([[[1.,0.,0.,0.],[1.,0.,0.,0.]]]),
        body_link_pos_w=torch.tensor([[[0.,0.,.1],[0.,0.,.1]]])))
    env.ground_vertices=torch.tensor([[0.,0.,-.02]])
    env.ground_vertex_body=torch.tensor([0])
    env.ground_centers=torch.zeros((2,3))
    env.ground_center_body=torch.tensor([0,1])
    env.ground_axes=torch.tensor([[0.,0.,1.],[1.,0.,0.]])
    env.ground_radii=torch.tensor([.05,.02])
    env.ground_half_heights=torch.tensor([0.,.08])
    assert env.ground_support().item()==pytest.approx(.05)
    env.robot.data.body_link_quat_w[0,1]=torch.tensor([2**-.5,0.,2**-.5,0.])
    assert env.ground_support().item()==pytest.approx(.02,abs=1.e-6)


def test_upper_only_finetuning_retains_deployed_lower_actor_exactly():
    actor=FalconSkillActor(); frozen=FalconSkillActor()
    with torch.no_grad():
        for parameter in actor.parameters():parameter.add_(.125)
    original={k:v.clone() for k,v in frozen.lower_body.state_dict().items()}
    trainable=freeze_locomotion_actor(actor,frozen)
    assert len(trainable)==len(tuple(actor.upper_body.parameters()))
    assert all(not p.requires_grad for p in actor.lower_body.parameters())
    assert not actor.log_std.requires_grad
    assert all(torch.equal(actor.lower_body.state_dict()[k],v) for k,v in original.items())
    before={k:v.clone() for k,v in actor.lower_body.state_dict().items()}
    optim=torch.optim.Adam(trainable,lr=1.e-3)
    x=torch.randn(4,575); loss=actor(x)[:,15:].square().mean()
    loss.backward();optim.step()
    assert all(torch.equal(actor.lower_body.state_dict()[k],v) for k,v in before.items())


def test_official_upper_actor_is_available_without_modifying_the_onnx():
    path=ROOT/'external_inputs/falcon/g1_29dof.onnx'
    if not path.exists():pytest.skip('External actor absent')
    model,audit=FalconSkillActor.warm_start(path,'cpu',zero_upper=False)
    obs=np.zeros((1,575),np.float32)
    with torch.no_grad():actual=model(torch.from_numpy(obs)).numpy()
    np.testing.assert_allclose(actual,OnnxReferencePolicy(path)(obs),atol=2.e-5)
    assert np.max(np.abs(actual[:,15:]))>.01


def test_empty_terminal_selection_never_resets_live_cloth():
    from sim5090_falcon_cloth_skills import ClothSkills
    task=ClothSkills.__new__(ClothSkills)
    # An empty env selection must return before touching any native object.
    task.reset(torch.tensor([],dtype=torch.long))


def test_lateral_goal_feedback_keeps_longitudinal_station_without_step_count():
    from types import SimpleNamespace
    from sim5090_falcon_skills import NativeSkills
    env=NativeSkills.__new__(NativeSkills)
    env.torch=torch;env.device='cpu';env.n=1
    env.args=SimpleNamespace(goal_feedback=True,goal_integral_feedback=False,episode_s=60,lateral_goal=.2,command_speed_scale=1.)
    env.age=torch.tensor([1550]);env.upper=torch.zeros((1,14));env.pitches=torch.tensor([-1.25])
    env.origins=torch.zeros((1,3));env.last_command=torch.zeros((1,3))
    env.lateral_started=torch.zeros(1,dtype=torch.bool);env.lateral_start_x=torch.zeros(1)
    env.robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[2.,0.,.75]]),
        root_quat_w=torch.tensor([[1.,0.,0.,0.]])))
    first=env.commands();assert first[0,1]>0;assert first[0,0]==0
    env.robot.data.root_pos_w[0,0]=2.1
    second=env.commands();assert second[0,0]<0
    env.robot.data.root_pos_w[0,0]=2.;env.robot.data.root_pos_w[0,1]=.2
    for _ in range(25):last=env.commands()
    assert last[0,:2].abs().max()==0


def test_metric_revision_does_not_abort_independent_queue_export(tmp_path):
    import csv
    from run_sim5090_falcon_skill_queue import write_comparison_csv
    path=tmp_path/'comparison.csv'
    write_comparison_csv(path,[dict(job='old',gate=False),
        dict(job='new',gate=True,lateral_max_x_drift_m=.02,goal_motion_gate=True)])
    with path.open() as handle:rows=list(csv.DictReader(handle))
    assert rows[0]['lateral_max_x_drift_m']==''
    assert rows[1]['goal_motion_gate']=='True'


def test_goal_integral_is_bounded_and_arrival_stops_without_fixed_steps():
    from types import SimpleNamespace
    from sim5090_falcon_skills import NativeSkills
    env=NativeSkills.__new__(NativeSkills)
    env.torch=torch;env.device='cpu';env.n=1
    env.args=SimpleNamespace(goal_feedback=True,goal_integral_feedback=True,
        episode_s=60,lateral_goal=.2,command_speed_scale=.7)
    env.age=torch.tensor([1550]);env.upper=torch.zeros((1,14));env.pitches=torch.tensor([-1.25])
    env.origins=torch.zeros((1,3));env.last_command=torch.zeros((1,3))
    env.lateral_started=torch.zeros(1,dtype=torch.bool);env.lateral_start_x=torch.zeros(1)
    env.goal_integral=torch.zeros((1,2));env.goal_reached=torch.zeros(1,dtype=torch.bool)
    env.robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[2.,0.,.75]]),
        root_quat_w=torch.tensor([[1.,0.,0.,0.]])))
    for _ in range(100):command=env.commands()
    assert env.goal_integral.abs().max()<=.25
    assert command[:,:2].abs().max()<=.08*.7+1e-7
    env.robot.data.root_pos_w[0,1]=.2
    env.robot.data.root_quat_w[0]=torch.tensor([.99875,0.,0.,.04998])
    for _ in range(25):command=env.commands()
    assert env.goal_reached.item()
    assert command.abs().max()==0
    assert env.walk.item()==0
    env.robot.data.root_pos_w[0,1]=.12
    assert env.commands()[0,1]>0
    assert not env.goal_reached.item()


def test_standing_initialization_uses_current_legal_frame_and_keeps_live_history():
    from types import SimpleNamespace
    from sim5090_falcon_skills import NativeSkills
    from lift_curtain.control.falcon_contract import build_frame
    env=NativeSkills.__new__(NativeSkills)
    env.torch=torch;env.device='cpu';env.n=2
    env.previous_action=torch.randn(2,29)*.02
    env.command=torch.tensor([[.03,0.,0.],[0.,-.04,0.]])
    env.heights=torch.tensor([.8,.8]);env.walk=torch.ones(2)
    env.upper=torch.randn(2,14)*.03;env.default=torch.zeros(29)
    env.to_official=list(range(29));env.commands=lambda:None
    data=SimpleNamespace(root_ang_vel_b=torch.randn(2,3)*.03,
        joint_pos=torch.randn(2,29)*.1,joint_vel=torch.randn(2,29)*.2,
        projected_gravity_b=torch.tensor([[0.,0.,-1.],[0.,0.,-1.]]))
    env.robot=SimpleNamespace(data=data)
    env.history=torch.randn(2,5,115);old=env.history.clone()
    env.warm_history_pending=torch.tensor([True,False])
    actual=env.observation().reshape(2,5,115)
    expected=build_frame(dict(actions=env.previous_action[0].numpy(),
        base_ang_vel=data.root_ang_vel_b[0].numpy(),command_ang_vel=np.zeros(1),
        command_base_height=np.array([.8]),command_lin_vel=np.array([.03,0.]),
        command_stand=np.ones(1),command_waist_dofs=np.zeros(3),
        dof_pos=data.joint_pos[0].numpy(),dof_vel=data.joint_vel[0].numpy(),
        projected_gravity=data.projected_gravity_b[0].numpy(),ref_upper_dof_pos=env.upper[0].numpy()))
    np.testing.assert_allclose(actual[0].numpy(),np.tile(expected,(5,1)),atol=1e-6)
    torch.testing.assert_close(actual[1,:4],old[1,1:])
    assert not env.warm_history_pending.any()


def test_opening_reference_is_mirrored_and_preserves_slow_task_reference():
    from types import SimpleNamespace
    from sim5090_falcon_skills import NativeSkills
    env=NativeSkills.__new__(NativeSkills)
    env.torch=torch;env.device='cpu';env.n=2
    env.args=SimpleNamespace(arm_task='mirrored_opening',goal_feedback=False,
        goal_integral_feedback=False,episode_s=60,lateral_goal=.2,command_speed_scale=.7)
    env.age=torch.tensor([500,500]);env.upper=torch.zeros((2,14));env.pitches=torch.tensor([-1.,-1.])
    env.origins=torch.zeros((2,3));env.last_command=torch.zeros((2,3))
    env.robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros((2,3)),
        root_quat_w=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]])))
    for _ in range(450):
        before=env.upper.clone();env.commands()
        assert (env.upper-before).abs().max()<=.0030001
    assert env.upper[0,0].item()==pytest.approx(-1.2)
    assert env.upper[1,7].item()==pytest.approx(-1.2)
    assert env.upper[0,7].item()==pytest.approx(-.9)
    assert env.upper[1,0].item()==pytest.approx(-.9)
    assert env.upper[0,1].item()==pytest.approx(.65)
    assert env.upper[1,8].item()==pytest.approx(-.65)
