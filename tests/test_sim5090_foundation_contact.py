"""Offline contact evidence and legal-feedback boundaries; never starts Kit."""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/round4070_g'))
from sim5090_falcon_foundation_contact import (
    ContactProgram, FoundationContactSkills, contact_asset, motor_response,
    nominal_reference, summarize_contact,
)
from sim5090_falcon_foundation import FoundationSkills
from sim5090_falcon_cloth_skills import ClothSkills
from sim5090_falcon_skills import NativeSkills


def test_explicit_mro_reuses_native_step_without_stage2_commands_or_reward():
    assert FoundationContactSkills.__mro__[:4] == (
        FoundationContactSkills, FoundationSkills, ClothSkills, NativeSkills)
    assert FoundationContactSkills.commands is not ClothSkills.commands
    assert FoundationContactSkills.task_reward is not ClothSkills.task_reward
    assert FoundationContactSkills.task_safety is not ClothSkills.task_safety


def test_nominal_selection_ignores_varied_xz_and_row_order():
    def ref(x, z, gap=.4):
        return dict(requested_gap_m=gap, expected_palm_centroid_root_m=[
            [x, gap/2, z], [x, -gap/2, z]])
    rows = [ref(.37, .34), ref(.43, .40), ref(.4, .37, .3), ref(.4, .37)]
    assert nominal_reference(dict(references=rows)) == 3
    with pytest.raises(ValueError, match='Missing nominal'):
        nominal_reference(dict(references=rows[:-1]))


@pytest.mark.parametrize('kind,density,geometry', [
    ('normal', 250, 'surface'), ('heavy', 500, 'surface'), ('rigid', 250, 'rigid_board')])
def test_scene_copy_preserves_source_and_only_heavy_mass_changes(kind, density, geometry):
    import json
    path = ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs/BI_A01_BASIC_CLOTH.json'
    source = json.loads(path.read_text())
    before = copy.deepcopy(source)
    result = contact_asset(source, kind, .72)
    assert source == before
    assert result['scene_config']['physics']['density_kg_m3'] == density
    assert result['scene_config']['geometry']['kind'] == geometry
    assert result['scene_config']['geometry']['center_x_m'] == .72
    assert result['physical_config_id'] != source['physical_config_id']
    result['scene_config']['topology']['kind'] = 'changed'
    assert source == before


@pytest.mark.parametrize('scene_id,gap', [
    ('BI_B_WALL_NOWALL', None), ('BI_B_WALL_02CM', .02), ('BI_B_WALL_04CM', .04),
    ('BI_B_WALL_06CM', .06), ('BI_B_WALL_08CM', .08)])
def test_matched_hidden_wall_scene_clone_preserves_gap_and_source(scene_id,gap):
    import json
    path=ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs'/f'{scene_id}.json'
    source=json.loads(path.read_text());before=copy.deepcopy(source)
    result=contact_asset(source,'normal',.72)
    assert source==before
    assert result['scene_id']==scene_id
    assert result['scene_config']['geometry']['center_x_m']==.72
    assert result['scene_config']['wall'] is None if gap is None else result['scene_config']['wall']['initial_gap_m']==gap
    assert result['physical_config_id']!=source['physical_config_id']


def test_hidden_wall_clone_rejects_unmatched_cloth_physics():
    import json
    path=ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs/BI_B_WALL_04CM.json'
    source=json.loads(path.read_text());source['scene_config']['physics']['density_kg_m3']=300
    with pytest.raises(ValueError,match='preserve the ordinary cloth'):
        contact_asset(source,'normal',.72)


def test_motor_stop_is_sustained_and_body_retreat_is_bounded():
    p = ContactProgram(phase='probe', forward_origin=1.)
    for n in range(19):
        p.advance((n+1)*.005, 1.02, True, .005)
    assert p.phase == 'probe'
    p.advance(.10, 1.02, True, .005)
    assert p.phase == 'contact_hold'
    assert p.speed(1.02, 1) == 0
    p.advance(1.11, 1.02, False, .005)
    assert p.phase == 'stop'
    p.advance(2.12, 1.02, False, .005)
    assert p.phase == 'retract'
    assert p.speed(1.02, 1) == -.020
    assert p.speed(.95, 1) == 0
    p.advance(2.5, .95, False, .005)
    assert p.phase == 'post_retract'


def test_no_motor_response_cannot_make_budget_stop_a_contact_success():
    p = ContactProgram(phase='probe', forward_origin=0)
    assert p.speed(0, 1) == .025
    assert p.speed(.12, 1) == 0
    p.advance(.005, .12, False, .005)
    assert p.stop_reason == 'PROBE_DISTANCE_OR_TIME_BOUND'
    assert not motor_response([.04, .04], [.2, .2], np.array([.04, .04]), np.array([.2, .2]))
    assert motor_response([.13, .04], [.2, .2], np.array([.04, .04]), np.array([.2, .2]))


LIMITS = dict(pelvis_p10_min_m=.73, height_rmse_max_m=.065, knee_p95_max_rad=1.45,
              gap_rmse_max_m=.07, hand_position_rmse_max_m=.1,
              hand_forward_p10_min_m=.3, stop_drift_max_m=.06)


def example_rows():
    rows = []
    for phase, count in [('initial_hold', 400), ('no_contact_control', 100), ('probe', 400),
                         ('contact_hold', 200), ('stop', 200), ('retract', 600), ('post_retract', 600)]:
        for i in range(count):
            root = np.zeros(13)
            root[2], root[3] = .75, 1
            root[0] = (.02*i/(count-1) if phase == 'probe' else
                       -.06*i/(count-1) if phase == 'retract' else 0)
            local = np.array([[.4, .2, .37], [.4, -.2, .37]])
            responding = phase in ('probe', 'contact_hold')
            rows.append(dict(step=len(rows)+1, time_s=(len(rows)+1)*.005, phase=phase,
                root=root, palm=local+root[None, :3], palm_velocity=np.zeros((2, 3)),
                local_palm=local, tracking_error_m=0., gap_m=.4,
                error_each=np.full(2, .08 if responding else .04),
                effort_each=np.full(2, .24 if responding else .2), command=np.zeros(3),
                tilt=.03, knees=np.ones(2), height_error_m=0.,
                audit_separation_m=-.001 if responding else .03,
                cloth_dx_m=.03 if responding else 0., cloth_speed_max_mps=.1,
                palm_node_distance_m=.04))
    return rows


def test_real_response_safe_withdrawal_and_recovery_are_all_required():
    rows = example_rows()
    p = ContactProgram(phase='complete')
    result = summarize_contact(rows, p, 'normal', LIMITS, False, [])
    assert result['capabilities_passed'] is True
    assert summarize_contact(rows, p, 'heavy', LIMITS, True, [])['capabilities_passed'] is False
    assert summarize_contact([], p, 'normal', LIMITS, False, [])['capabilities_passed'] is False
    # Mere cloth deformation cannot replace actual motor response.
    for r in rows:
        r['error_each'][:] = .04
        r['effort_each'][:] = .2
    assert summarize_contact(rows, p, 'normal', LIMITS, False, [])['capabilities_passed'] is False


def test_rigid_requires_actual_board_hand_report_and_control_must_be_separate():
    rows = example_rows()
    p = ContactProgram(phase='complete')
    assert not summarize_contact(rows, p, 'rigid', LIMITS, False, [])['capabilities_passed']
    report = dict(step=next(r['step'] for r in rows if r['phase'] == 'probe'), separation_m=0.)
    assert summarize_contact(rows, p, 'rigid', LIMITS, False, [report])['capabilities_passed']
    for r in rows:
        if r['phase'] == 'no_contact_control':
            r['audit_separation_m'] = 0.
    assert not summarize_contact(rows, p, 'rigid', LIMITS, False, [report])['capabilities_passed']


def test_stationary_retract_and_missing_recovery_fail_closed():
    rows = example_rows()
    for r in rows:
        if r['phase'] == 'retract':
            r['root'][0] = 0
            r['palm'][:, 0] = .4
    result = summarize_contact(rows, ContactProgram(phase='complete'), 'normal', LIMITS, False, [])
    assert not result['checks']['actual_retract']
    assert not result['capabilities_passed']
    result = summarize_contact([r for r in example_rows() if r['phase'] != 'post_retract'],
                               ContactProgram(phase='complete'), 'normal', LIMITS, False, [])
    assert not result['checks']['post_retract_stability']
    assert not result['capabilities_passed']


def test_unreleased_contact_and_nonfinite_raw_cannot_pass():
    rows = example_rows()
    p = ContactProgram(phase='complete')
    for r in rows:
        if r['phase'] == 'post_retract':
            r['audit_separation_m'] = 0.
    assert not summarize_contact(rows, p, 'normal', LIMITS, False, [])['checks']['released_after_retract']
    rows = example_rows()
    rows[0]['effort_each'][0] = np.nan
    result = summarize_contact(rows, p, 'normal', LIMITS, False, [])
    assert not result['checks']['finite_samples']
    assert not result['capabilities_passed']
