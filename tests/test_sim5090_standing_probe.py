"""Pure CPU regressions for standing probe decisions; no Kit or native assets.

The real public capture/command/step methods run against encoder, image and
physics-step stubs. No policy, renderer, model loader or simulator is created.
"""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/round4070_g'))
import sim5090_standing_probe as probe
from sim5090_rgbd_validation import RGBDValidationSkills


class EncoderKinematics:
    """Two stationary palms in pelvis coordinates; no world pose input."""
    def pose(self, link, joints):
        transform = np.eye(4)
        transform[:3, 3] = [.4, .2 if link.startswith('left') else -.2, .35]
        return transform


class CPUStandingProbe(probe.StandingProbeSkills):
    def __init__(self):
        # Deliberately bypass native construction while exercising real methods.
        self.torch, self.device, self.n = torch, 'cpu', 1
        self.dt, self.elapsed = .005, 4000  # 20s, after seven seconds of approach
        self.phase, self.phase_entered = 'approach', 13.
        self.ready, self.vision_enabled, self.rgbd_enabled = True, True, True
        self.isolated_contact = False
        self.args = SimpleNamespace(standing_test='contact', episode_s=42., run_root=Path('/unused'))
        self.protocol = {}
        self.initial_reference, self.end_reference = torch.zeros(14), torch.full((14,), .3)
        self.upper = torch.zeros(1, 14)
        self.reference_local = torch.zeros(1, 2, 3)
        self.last_command = torch.zeros(1, 3)
        self.target, self.elim = torch.zeros(1, 29), torch.ones(29)
        self.to_official = list(range(29))
        self.robot = SimpleNamespace(joint_names=[f'joint_{i}' for i in range(29)], data=SimpleNamespace(
            joint_pos=torch.zeros(1, 29), applied_torque=torch.zeros(1, 29)))
        self.kinematics = EncoderKinematics()
        self.tip_offsets = torch.zeros(2, 3)
        self.odom = SimpleNamespace(pose=np.eye(4), uncertainty_m=.005)
        self.filtered_velocity = np.zeros(2)
        self.latest_vision_valid = True
        self.vision_goal = dict(gap_each_m=np.array([.6, .6]), normal=np.array([-1., 0., 0.]),
            point=np.array([1., 0., .35]), wall_time_s=99.9, sim_time_s=20., capture_odometry=np.eye(4))
        self.last_vision_step, self.last_vision_wall = self.elapsed, 99.9
        self.last_capture, self.last_capture_wall = self.elapsed, 100.
        self.visual_records = []
        self.initial_visible_plane_odom = None
        self.guidance = SimpleNamespace(live=None)
        self.frontal_observation = None
        self.dock_events, self.dock_decisions, self.stop_info, self.episode_results = [], [], {}, []
        self.motor_baseline = np.zeros(2)
        self.stable_duration, self.fresh_duration, self.approach_resumes = 0., 0., 0
        self.test_error = self.probe_origin = self.probe_end_reference = self.blocked_upper = None
        self.blocked_each = np.zeros(2, dtype=bool)
        self.budget_stop_each = np.zeros(2, dtype=bool)
        self.response_duration = np.zeros(2)
        self.age = torch.tensor([1000])
        self.terminal = False

    def _fk(self, reference):
        # Reward-reference bookkeeping is unrelated to the decisions tested.
        return np.array([[.4, .2, .35], [.4, -.2, .35]])


@pytest.fixture
def task(monkeypatch):
    monkeypatch.setattr(probe.time, 'monotonic', lambda: 100.)
    monkeypatch.setattr(probe, 'write', lambda *args, **kwargs: None)
    return CPUStandingProbe()


def supply_frame(monkeypatch, task, *, valid=True, mask_side='both', stamp=99.9):
    """Render-free sensor producer; real surface fit and capture postprocessing.

    A flat depth patch reaches image borders, so full curtain edges cannot be
    extracted. Frontal docking must use the local plane rather than edge valid.
    """
    h, w, focal = 80, 100, 100.
    depth = np.ones((h, w))
    intrinsic = np.array([[focal, 0., w/2], [0., focal, h/2], [0., 0., 1.]])
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]
    extrinsic[2, 3] = .35
    mask = np.full((h, w), valid, dtype=bool)
    if mask_side == 'left':
        mask[:, 60:] = False
    elif mask_side == 'right':
        mask[:, :40] = False

    def capture_sensor_only(self):
        assert self is task
        self.guidance.live = SimpleNamespace(valid=False, left_robot_m=None, right_robot_m=None)
        self.observe_surface(depth, intrinsic, extrinsic, mask)
        self.visual_records.append(dict(wall_time_s=stamp, valid=False))
        self.last_capture, self.last_capture_wall = self.elapsed, stamp
    monkeypatch.setattr(RGBDValidationSkills, 'capture', capture_sensor_only)
    task.capture()


def test_latest_invalid_frame_stops_despite_recent_previous_valid_goal(task, monkeypatch):
    # Establish that the same legal feedback and fresh old goal permit movement.
    assert task.docking_commands()[0, 0] > 0
    task.last_command[:] = torch.tensor([[.22, .03, .05]])
    supply_frame(monkeypatch, task, valid=False)
    # Old goal remains under 0.30s: the new failure must override it immediately.
    assert task.vision_goal['wall_time_s'] == 99.9
    assert not task.latest_vision_valid
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert not task.walk.any() and task.phase == 'brake'
    assert task.test_error is None


def test_encoder_retreat_preserves_quiet_pd_support_bias(task,monkeypatch):
    import sim5090_standing_retract
    monkeypatch.setattr(sim5090_standing_retract,'retreat_increment',lambda *args:(np.zeros(7),np.array([.4,.2,.35])))
    task.protocol=dict(controlled_load_release=True,encoder_cartesian_retract=True)
    task.phase='retract';task.args.upper_target_rate=.15;task.args.upper_residual_bound=.2
    task.current_policy_action=torch.zeros(1,29)
    task.encoder_quiet_pd_bias=torch.full((14,),.03)
    task.target[:,15:]=.03
    result=task.constrain_upper_targets(torch.zeros(1,29))
    assert torch.allclose(result[0,15:],torch.full((14,),.03))


def test_blocked_hand_pd_target_unloads_despite_actor_residual_change(task):
    task.protocol['controlled_load_release']=True
    task.phase='extend';task.blocked_each[:]=[True,False]
    task.blocked_upper=task.upper[0].clone()
    task.current_policy_action=torch.full((1,29),.48)
    task.args.upper_residual_bound=.12
    task.target[0,15:22]=.25
    proposal=task.target.clone();proposal[0,15:]=.255
    result=task.constrain_upper_targets(proposal)
    assert torch.all(result[0,15:22]<task.target[0,15:22])
    assert torch.max(abs(result[0,15:22]-task.target[0,15:22]))<=.001201
    assert torch.all(result[0,22:]==.255)  # Free side retains its own proposal.
    task.phase='retract'
    assert torch.equal(task.constrain_upper_targets(proposal.clone()),proposal)


def test_new_brake_gets_its_own_timeout_after_long_approach(task):
    task.robot.data.applied_torque.fill_(.8)  # legal motor feedback requests stop
    task.filtered_velocity[:] = [.1, 0.]  # not yet settled
    assert task.elapsed*task.dt-task.phase_entered > 6
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert task.phase == 'brake' and task.test_error is None
    assert task.phase_entered == pytest.approx(20.)
    # Still moving after six seconds in brake should eventually fail.
    task.elapsed += 1204
    task.last_capture = task.elapsed
    task.docking_commands()
    assert task.phase == 'aborted' and task.test_error == 'STOP_NOT_SETTLED'


@pytest.mark.parametrize('mask_side', ['left', 'right', 'both'])
def test_local_surface_supports_docking_without_full_edges(task, monkeypatch, mask_side):
    supply_frame(monkeypatch, task, mask_side=mask_side)
    assert not task.guidance.live.valid
    assert task.guidance.live.left_robot_m is None and task.guidance.live.right_robot_m is None
    assert task.latest_vision_valid and task.visual_records[-1]['docking_surface_fresh']
    np.testing.assert_allclose(task.vision_goal['gap_each_m'], [.6, .6], atol=1e-12)
    point = task.frontal_observation['point']
    assert point[0] == pytest.approx(1.)
    np.testing.assert_allclose(task.frontal_observation['normal'], [-1., 0., 0.], atol=1e-12)
    np.testing.assert_array_equal(task.vision_goal['point'], point)
    np.testing.assert_array_equal(task.initial_visible_plane_odom['point'], point)
    assert task.docking_commands()[0, 0] > 0


def test_capture_older_than_point_three_seconds_cannot_keep_walking(task, monkeypatch):
    supply_frame(monkeypatch, task, stamp=99.69)
    assert not task.latest_vision_valid
    task.last_command.fill_(.1)
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert task.phase == 'brake'


def test_plane_propagation_detects_current_near_gap_without_a_new_frame(task):
    # The old plane was 0.6m ahead of palms. Legal odometry now places the
    # robot 0.55m farther forward: only 0.05m remains, requiring braking.
    task.odom.pose[0, 3] = .55
    task.last_vision_step -= 4
    task.filtered_velocity[:] = [.1,0.]
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert task.phase == 'brake'
    assert task.dock_events[-1]['reason'] == 'PREDICTED_BRAKING_DISTANCE'
    # Propagation must not overwrite the original capture-frame measurement.
    np.testing.assert_array_equal(task.vision_goal['point'], [1., 0., .35])


def test_stationary_probe_with_invalid_vision_uses_motor_stop_then_retract(task):
    task.phase, task.phase_entered = 'extend', 18.
    task.upper.fill_(.02)
    task.latest_vision_valid = False
    before = task.upper.clone()
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert task.phase == 'extend' and torch.all(task.upper > before)
    assert not task.walk.any()
    # One hand freezes at its response point while its free counterpart keeps
    # exploring. Both stopping remains a valid bounded termination condition.
    task.robot.data.applied_torque[0, 15:22] = .8
    for _ in range(4):
        task.elapsed += 4  # one 50Hz command interval
        task.last_capture = task.elapsed
        assert torch.count_nonzero(task.docking_commands()) == 0
        assert task.phase == 'extend'
    before_stop = task.upper.clone()
    task.elapsed += 4
    task.last_capture = task.elapsed
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert task.phase == 'extend' and task.blocked_each.tolist() == [True, False]
    assert task.upper[0,:7].tolist() == before_stop[0,:7].tolist()
    assert not torch.equal(task.upper[0,7:],before_stop[0,7:])
    task.robot.data.applied_torque[0, 22:29] = .8
    for _ in range(5):
        task.elapsed += 4
        task.last_capture = task.elapsed
        task.docking_commands()
    assert task.phase == 'hold' and task.blocked_each.tolist() == [True, True]
    before_stop = task.upper.clone()
    task.elapsed += 44  # bounded hold, then start withdrawing
    task.last_capture = task.elapsed
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert task.phase == 'retract'
    task.elapsed += 200
    task.last_capture = task.elapsed
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert torch.all(task.upper < before_stop)
    assert torch.max(before_stop-task.upper) <= .003001


def test_isolated_e4_allows_bounded_extension_without_fresh_vision(task):
    task.protocol['isolated_stationary_contact'] = True
    task.isolated_contact = True
    task.vision_enabled = task.rgbd_enabled = False
    task.phase, task.phase_entered = 'settle', 0.
    task.latest_vision_valid, task.vision_goal = False, None
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert task.phase == 'extend'
    assert task.dock_events[-1]['reason'] == 'ISOLATED_STANDING_CONTACT_NOT_DOCK_CERTIFICATION'
    task.elapsed += 200
    task.last_capture = task.elapsed
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert task.upper.max() > 0 and task.phase == 'extend'
    assert task.test_error is None


def test_isolated_contact_transition_does_not_require_rgbd_or_odometry(task):
    task.protocol['isolated_stationary_contact'] = True
    task.isolated_contact = True
    task.vision_enabled = task.rgbd_enabled = False
    task.odom = None
    task.phase, task.phase_entered = 'settle', 0.
    task.elapsed = 2800
    assert torch.count_nonzero(task.docking_commands()) == 0
    assert task.phase == 'extend'
    assert task.dock_events[-1]['odometry'] is None


def test_episode_deadline_records_incomplete_instead_of_a_success(task, monkeypatch):
    def finished_physics_interval(self, action, training=False):
        # Only native physics is stubbed; execute the real standing timeout.
        return torch.zeros(1), torch.tensor([True]), torch.tensor([False]), ['']
    monkeypatch.setattr(probe.FoundationSkills, 'step', finished_physics_interval)
    task.elapsed, task.phase = 8400, 'extend'  # configured 42s deadline
    _, done, bad, _ = task.step(torch.zeros(1, 29))
    assert done.item() and not bad.item()
    assert task.phase == 'aborted' and task.terminal
    result = task.episode_results[-1]
    assert result['completed_motion_program'] is False
    assert result['technical_failure'] == 'STANDING_PROGRAM_TIME_BUDGET'
