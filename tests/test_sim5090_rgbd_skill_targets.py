"""CPU-only contracts for Stage2. No Kit, scene truth, model downloads or training."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lift_curtain.perception.rgbd_skill_targets import (
    GroundedMask, ProprioceptiveOdometry, RGBDGuidance, body_candidate,
    extract_edges, save_rgbd_evidence, transform_edges,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/sim5090_skills/rgbd_sim_replaceable_v1.json'
sys.path.insert(0, str(ROOT/'scripts/round4070_g'))


def frame(plane_x=1., slope=0.):
    """Analytic tilted vertical plane, independent of any simulator geometry."""
    h, w, f = 120, 200, 120.
    y, x = np.mgrid[:h, :w]
    k = np.array([[f, 0., w/2], [0., f, h/2], [0., 0., 1.]])
    # Robot y = -(u-cx)*depth/f; plane x = plane_x+slope*y.
    depth = plane_x/(1+slope*(x-w/2)/f)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    mask = (x >= 25) & (x <= 175) & (y >= 15) & (y <= 105)
    rgb[mask] = [160, 70, 100]
    transform = np.eye(4)
    transform[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]
    transform[:3, 3] = [0., 0., .37]
    return rgb, depth, k, transform, mask


def config():
    return json.loads(CONFIG.read_text())


def observed(side='right', **kwargs):
    guidance = RGBDGuidance(config(), side)
    images = frame(**kwargs)
    visual = guidance.observe(*images, np.eye(4), stamp=10., now=10.01)
    assert visual.valid, visual.reason
    return guidance, images


@pytest.mark.parametrize('slope', [0., .2, -.2])
def test_axial_backprojection_fits_known_plane_and_signed_edges(slope):
    rgb, depth, k, t, mask = frame(slope=slope)
    visual = extract_edges(rgb, depth, k, t, mask, stamp=10., now=10.02)
    assert visual.valid
    assert visual.left_robot_m[1] > .5
    assert visual.right_robot_m[1] < -.5
    assert visual.width_m > 1.15
    normal = np.array([-1., slope, 0.]); normal /= np.linalg.norm(normal)
    np.testing.assert_allclose(visual.plane_normal_robot, normal, atol=.003)
    for point in [visual.left_robot_m, visual.right_robot_m]:
        assert point[0] == pytest.approx(1+slope*point[1], abs=.003)
    assert visual.latency_s == pytest.approx(.02)


@pytest.mark.parametrize('bad', ['empty', 'nan', 'zero', 'inf', 'far', 'holes', 'clip', 'line', 'shape', 'intrinsics', 'extrinsics', 'future'])
def test_invalid_or_occluded_images_fail_closed(bad):
    rgb, depth, k, t, mask = frame()
    stamp = 10.
    if bad == 'empty': mask[:] = False
    elif bad == 'nan': depth[mask] = np.nan
    elif bad == 'zero': depth[mask] = 0
    elif bad == 'inf': depth[mask] = np.inf
    elif bad == 'far': depth[mask] = 100
    elif bad == 'holes': mask[:, 70:130] = False
    elif bad == 'clip': mask[20:100, :30] = True
    elif bad == 'line': mask[:] = False; mask[50, 25:176] = True
    elif bad == 'shape': depth = depth[:-1]
    elif bad == 'intrinsics': k[0, 0] = 0
    elif bad == 'extrinsics': t[0, 0] = 3
    elif bad == 'future': stamp = 11.
    result = extract_edges(rgb, depth, k, t, mask, stamp=stamp, now=10.01)
    assert not result.valid, bad


def test_finite_depth_occluder_is_not_a_flat_curtain():
    rgb, depth, k, t, mask = frame()
    depth[20:100, 60:140] = .3
    assert not extract_edges(rgb, depth, k, t, mask).valid


@pytest.mark.parametrize('side,sign,hand', [('left', 1, 0), ('right', -1, 1)])
def test_body_goal_reserves_body_margin_and_only_possible_hand_targets(side, sign, hand):
    guide, _ = observed(side)
    condition = guide.condition(np.eye(4), now=10.03)
    assert condition.shape == (21,) and condition[19] == 1
    assert condition[0] == sign
    assert condition[1] == pytest.approx(.6, abs=.01)
    assert sign*condition[2] > .05
    boundary = guide.initial_boundary
    assert condition[2]-.76/2 >= boundary.right_robot_m[1]+.05+condition[20]-.001
    assert condition[2]+.76/2 <= boundary.left_robot_m[1]-.05-condition[20]+.001
    targets = condition[10:16].reshape(2, 3)
    assert targets[hand, 0] > .9
    assert np.count_nonzero(targets[1-hand]) == 0
    relative = targets[hand]-condition[1:4]
    bounds = np.array(config()['hand_reach_bounds_root_m'])[hand]
    assert np.all(relative >= bounds[0]+condition[20])
    assert np.all(relative <= bounds[1]-condition[20])


def test_reach_boxes_are_necessary_check_and_reject_impossible_standoff():
    guide, _ = observed()
    with pytest.raises(ValueError, match='HAND_TARGET_UNREACHABLE'):
        body_candidate(guide.live, .76, .05, 'right', stand_off=.8)
    with pytest.raises(ValueError, match='GEOMETRICALLY_INFEASIBLE'):
        body_candidate(guide.live, 2., .05, 'right')
    with pytest.raises(ValueError, match='INVALID_SIDE'):
        body_candidate(guide.live, .76, .05, 'center')
    guide.live.uncertainty_m = .15
    assert not guide.condition(np.eye(4), now=10.05).any()


def test_latency_inference_time_staleness_and_odometry_uncertainty_gate():
    guide, images = observed()
    assert guide.condition(np.eye(4), now=10.02)[19] == 1
    assert not guide.condition(np.eye(4), now=10.301).any()
    assert guide.reason == 'STALE_RGBD_TARGET'
    assert not guide.condition(np.eye(4), now=10.03, odometry_uncertainty=.2).any()
    slow = RGBDGuidance(config(), 'right')
    slow.observe(*images, np.eye(4), stamp=10., now=11.)
    assert slow.initial_boundary is None
    assert not slow.condition(np.eye(4), now=11.).any()


def test_initial_boundary_frozen_in_odometry_while_live_edge_deforms():
    guide, images = observed()
    original = copy.deepcopy(guide.initial_boundary)
    pose = np.eye(4); pose[:3, 3] = [.12, -.04, 0.]
    before = guide.condition(pose, now=10.02)
    assert before[1] == pytest.approx(.48, abs=.01)
    assert before[7] == pytest.approx(guide.live.right_robot_m[0]-.12)
    # Curtain pushed forward; first extent must not follow the new image plane.
    deformed = list(frame(plane_x=1.15))
    deformed[-1][:, :35] = False
    deformed[-1][:, 166:] = False  # maintain the same physical panel width
    guide.observe(*deformed, pose, stamp=10.04, now=10.05)
    after = guide.condition(pose, now=10.06)
    assert after[1] > before[1]+.1
    np.testing.assert_array_equal(guide.initial_boundary.left_robot_m, original.left_robot_m)
    np.testing.assert_array_equal(guide.initial_boundary.right_robot_m, original.right_robot_m)
    # New episode creates its own extent, with no stale prior boundary.
    fresh = RGBDGuidance(config(), 'right')
    assert fresh.initial_boundary is None and not fresh.condition(pose, now=10.06).any()


def test_rotated_translated_frame_roundtrip_and_stationary_foot_odometry():
    guide, _ = observed()
    t = np.eye(4); a = .12
    t[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    t[:3, 3] = [.2, -.1, 0.]
    roundtrip = transform_edges(transform_edges(guide.live, t), np.linalg.inv(t))
    np.testing.assert_allclose(roundtrip.left_robot_m, guide.live.left_robot_m, atol=1e-10)
    odom = ProprioceptiveOdometry()
    feet = np.array([[0., .1, -.8], [0., -.1, -.8]])
    odom.update(feet, 0., .02)
    feet[:, 0] -= .03
    assert odom.update(feet, 0., .02)[0, 3] == pytest.approx(.03)
    # Pure yaw with stationary feet produces no translation.
    previous = odom.pose.copy()
    odom.update(feet @ t[:3, :3], a/.02, .02)
    np.testing.assert_allclose(odom.pose[:3, 3], previous[:3, 3], atol=1e-10)
    with pytest.raises(ValueError): odom.update(feet*np.nan, 0., .02)


def test_sensor_evidence_retains_exact_depth_invalids_and_calibration(tmp_path):
    rgb, depth, k, t, mask = frame()
    depth[0, 0] = np.nan; depth[0, 1] = np.inf
    path = save_rgbd_evidence(tmp_path, 7, rgb, depth, k, t, mask, capture_monotonic_s=10.)
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved['rgb'], rgb)
        np.testing.assert_array_equal(saved['depth_m'], depth)
        np.testing.assert_array_equal(saved['intrinsic'], k)
        np.testing.assert_array_equal(saved['camera_to_robot'], t)
        assert saved['capture_monotonic_s'] == 10.
    assert (tmp_path/'00000007_rgb.png').is_file()
    assert (tmp_path/'00000007_depth_mm.png').is_file()


def test_missing_models_do_not_import_transformers_or_attempt_download(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('No import needed when local weights are absent')
    monkeypatch.setattr('lift_curtain.perception.rgbd_skill_targets.importlib.import_module', forbidden)
    mask = GroundedMask()
    report = mask.preflight()
    assert not report['ready'] and report['missing_local_weights'] == ['grounding_dino', 'sam']
    with pytest.raises(RuntimeError, match='VISION_UNAVAILABLE'):
        mask(*frame()[:2])


def test_preflight_reports_chained_dependency_error_and_overlay_hash(tmp_path, monkeypatch):
    (tmp_path/'backend.so').write_bytes(b'fake overlay only')
    seen = []
    def failing_import(name):
        seen.append(sys.path[0])
        try:
            raise OSError('libtorchaudio.so: CUDA version mismatch')
        except OSError as cause:
            raise ModuleNotFoundError('GroundingDinoProcessor backend failed') from cause
    monkeypatch.setattr('lift_curtain.perception.rgbd_skill_targets.importlib.import_module', failing_import)
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    result = GroundedMask(str(tmp_path), str(tmp_path), str(tmp_path)).preflight(probe_dependencies=True)
    assert not result['ready'] and result['dependency_probe'] == 'FAILED'
    assert seen == [str(tmp_path)]
    assert len(result['overlay_sha256']) == 64
    assert 'OSError' in result['error'] and 'CUDA version mismatch' in result['error']


def test_hidden_scene_parameters_are_rejected_at_the_actor_command_boundary():
    guide, images = observed()
    expected = guide.condition(np.eye(4), now=10.02)
    # Neither cloth nodes, material, hidden walls nor robot world poses can be
    # passed to the public producer. The same rendered evidence is all it sees.
    for name, hidden in [('cloth_nodes', np.zeros((900, 3))), ('hidden_wall', .5),
                         ('root_pos_w', np.array([42., 9., 1.])), ('material', 'rigid')]:
        with pytest.raises(TypeError):
            guide.observe(*images, np.eye(4), stamp=10., now=10.01, **{name: hidden})
        np.testing.assert_array_equal(guide.condition(np.eye(4), now=10.02), expected)


def test_existing_input_expansion_keeps_both_actors_and_575d_history_exact():
    import torch
    from sim5090_falcon_skill_model import FalconSkillActor, expand_condition_input
    actor = FalconSkillActor().eval()
    history = torch.randn(2, 575)
    with torch.no_grad(): expected = actor(history)
    old = {name: branch[0].weight.clone() for name, branch in [('lower', actor.lower_body), ('upper', actor.upper_body)]}
    expand_condition_input(actor, 21)
    for name, branch in [('lower', actor.lower_body), ('upper', actor.upper_body)]:
        torch.testing.assert_close(branch[0].weight[:, :575], old[name], rtol=0, atol=0)
        assert torch.count_nonzero(branch[0].weight[:, 575:]) == 0
    with torch.no_grad(): actual = actor(torch.cat([history, torch.randn(2, 21)], dim=1))
    # Wider GEMM can change accumulation order; retained weights are bitwise.
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


def test_stage2_entry_refuses_missing_stage1_before_constructing_native_task():
    from sim5090_falcon_rgbd_skills import RGBDClothSkills
    with pytest.raises(RuntimeError, match='STAGE1_NOT_VALIDATED'):
        RGBDClothSkills(SimpleNamespace(rgbd_config=CONFIG))


def test_public_commands_advance_bank_reference_and_halt_stale_vision(monkeypatch):
    import torch
    import sim5090_falcon_rgbd_skills as entry
    guide, _ = observed()
    class NoSceneData:
        def __getattr__(self, name):
            raise AssertionError('Actor guidance accessed unavailable hidden state: '+name)
    class CPUCommandTask(entry.RGBDClothSkills):
        def __init__(self):
            self.torch, self.device, self.n = torch, 'cpu', 1
            self.camera_config = config()
            self.args = SimpleNamespace(command_speed_scale=1.)
            self.approach_reference = np.array([-.8, .3, 0., .3, 0., 0., 0., -.8, -.3, 0., .3, 0., 0., 0.])
            self.upper = torch.zeros(1, 14)
            self.condition = None
            self.guidance, self.odometry = guide, ProprioceptiveOdometry()
            self.elapsed, self.last_rgb_step, self.last_odom_step, self.dt = 0, 0, 0, .005
            self.last_command = torch.zeros(1, 3)
            self.visual_records = []
            self.robot = SimpleNamespace(data=NoSceneData())
    task = CPUCommandTask()
    monkeypatch.setattr(entry.time, 'monotonic', lambda: 10.02)
    for _ in range(300):
        old = task.upper.clone()
        command = task.commands()
        assert torch.max(torch.abs(task.upper-old)) <= .0030001
    np.testing.assert_allclose(task.upper[0], task.approach_reference, atol=1e-7)
    assert command[0, 0] > 0 and command[0, 1] < 0
    # On timeout the previously moving body command is cleared immediately.
    monkeypatch.setattr(entry.time, 'monotonic', lambda: 10.4)
    assert not task.commands().any()
    assert not task.walk.any() and not task.condition.any()


def clipped_frame(side):
    """Extend only the selected image side to simulate a crop, not a true edge."""
    rgb, depth, k, t, mask = frame()
    if side in ('left', 'both'):
        mask[15:106, :25] = True  # image left = robot left for this camera
    if side in ('right', 'both'):
        mask[15:106, 176:] = True
    rgb[mask] = [160, 70, 100]
    return rgb, depth, k, t, mask


@pytest.mark.parametrize('clipped_side', ['left', 'right', 'both'])
def test_initial_clipped_frame_cannot_initialize_boundary(clipped_side):
    guide = RGBDGuidance(config(), 'right')
    visual = guide.observe(*clipped_frame(clipped_side), np.eye(4), stamp=10., now=10.01)
    assert not visual.valid and guide.initial_boundary is None
    assert not guide.condition(np.eye(4), now=10.02).any()


@pytest.mark.parametrize('operation_side,opposite', [('left', 'right'), ('right', 'left')])
def test_opposite_crop_after_initialization_is_valid_but_never_an_edge(operation_side, opposite):
    guide, _ = observed(operation_side)
    original = copy.deepcopy(guide.initial_boundary)
    images = clipped_frame(opposite)
    # The default public extractor still rejects lateral crops.
    assert not extract_edges(*images).valid
    visual = guide.observe(*images, np.eye(4), stamp=10.04, now=10.05)
    assert visual.valid
    assert getattr(visual, operation_side+'_visible')
    assert not getattr(visual, opposite+'_visible')
    assert getattr(visual, opposite+'_robot_m') is None
    assert visual.width_m is None  # crop width is not obstacle width
    condition = guide.condition(np.eye(4), now=10.06)
    assert condition[19] == 1 and np.isfinite(condition).all()
    missing_slice = slice(4, 7) if opposite == 'left' else slice(7, 10)
    visible_slice = slice(4, 7) if operation_side == 'left' else slice(7, 10)
    np.testing.assert_array_equal(condition[missing_slice], np.zeros(3))
    assert np.linalg.norm(condition[visible_slice]) > .5
    np.testing.assert_array_equal(guide.initial_boundary.left_robot_m, original.left_robot_m)
    np.testing.assert_array_equal(guide.initial_boundary.right_robot_m, original.right_robot_m)
    # A transform must preserve absence, not turn the zero actor sentinel into
    # a fictitious edge translated by robot odometry.
    moved = np.eye(4); moved[:3, 3] = [.05, .02, 0.]
    transformed = transform_edges(visual, moved)
    assert getattr(transformed, opposite+'_robot_m') is None
    shifted_condition = guide.condition(moved, now=10.06)
    assert shifted_condition[19] == 1
    np.testing.assert_array_equal(shifted_condition[missing_slice], np.zeros(3))


@pytest.mark.parametrize('operation_side', ['left', 'right'])
def test_requested_operation_edge_crop_after_initialization_stops_guidance(operation_side):
    guide, _ = observed(operation_side)
    original = copy.deepcopy(guide.initial_boundary)
    visual = guide.observe(*clipped_frame(operation_side), np.eye(4), stamp=10.04, now=10.05)
    assert not visual.valid  # a visible plane is insufficient without the operation edge
    assert not guide.condition(np.eye(4), now=10.06).any()
    assert guide.reason == 'OPERATION_EDGE_NOT_VISIBLE'
    np.testing.assert_array_equal(guide.initial_boundary.left_robot_m, original.left_robot_m)
    np.testing.assert_array_equal(guide.initial_boundary.right_robot_m, original.right_robot_m)


def test_partial_extraction_never_allows_both_cropped_edges_or_initial_candidate():
    assert not extract_edges(*clipped_frame('both'), allow_partial=True).valid
    partial = extract_edges(*clipped_frame('left'), allow_partial=True)
    assert partial.valid and not partial.left_visible and partial.right_visible
    with pytest.raises(ValueError, match='INITIAL_BOUNDARY_REQUIRES_BOTH_EDGES'):
        body_candidate(partial, .76, .05, 'right')


def test_partial_visibility_labels_follow_robot_axes_not_image_column_names():
    rgb, depth, k, t, mask = clipped_frame('left')
    t[:3, :2] *= -1  # optical frame rolled 180 degrees; forward unchanged
    visual = extract_edges(rgb, depth, k, t, mask, allow_partial=True)
    assert visual.valid and visual.left_visible and not visual.right_visible
    assert visual.left_robot_m is not None and visual.right_robot_m is None
