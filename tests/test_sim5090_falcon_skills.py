"""Meaningful boundaries of the independent FALCON skill experiment."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/round4070_g'))
from sim5090_falcon_skill_model import FalconSkillActor, candidate_offset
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
