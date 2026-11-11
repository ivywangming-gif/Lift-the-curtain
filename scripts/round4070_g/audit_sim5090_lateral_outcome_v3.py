"""Keep existing physical gates; certify only the executed finite-wall corridor."""
from pathlib import Path
import shutil

import numpy as np

import audit_sim5090_paired_outcome as paired
from audit_sim5090_cloth import bind_library
from collision_clearance import _rotations
from physics_wall_evidence import validate_wall_snapshot
from run_sim5090_v1 import read, sha
from sim5090_followup import LIBRARY, ACTION


def audit(run):
    original = paired.audit(run)
    source = run/'lateral_wall_dr_v3.json'
    dr = read(source)
    if dr['id']!='SIM5090_LATERAL_WALL_V3' or dr['frozen_probe_and_followup_changed']:
        raise ValueError('Unsupported lateral-wall source contract')
    wrapper = run/'source_snapshot/sim5090_g1_lateral_wall_v3.py'
    if sha(wrapper)!=dr['source_sha256']:
        raise ValueError('Lateral-wall entry source changed')
    side = read(run/'followup_action_frozen.json')['candidate_side']
    evidence = read(run/'g_wall_collision_evidence.json')
    wall = validate_wall_snapshot(evidence,evidence['expected_wall_evaluation_only'])
    center,size = np.asarray(wall['center_xyz']),np.asarray(wall['size_xyz'])
    low,high = center-size/2,center+size/2
    if abs(center[1]-dr['center_y_m'])>1e-6 or abs(size[1]-dr['width_m'])>1e-6:
        raise ValueError('Actual native wall does not match the recorded DR')
    with np.load(run/'followup_synchronized_bilateral.npz',allow_pickle=False) as raw:
        a = {k:raw[k] for k in raw.files}
    witness = bind_library(run,LIBRARY)['action_witness']
    rotations,_ = _rotations(a['body_quat'][:,witness['body_index']],1e-4)
    points = a['body_pos'][:,witness['body_index']]+np.einsum('nij,j->ni',rotations,
        np.asarray(witness['point_body_m']))
    aligned = a['step']*.005>=dr['negative_certificate_alignment_seconds']
    ymin,ymax = dr['negative_certificate_corridors_y_m'][side]
    zmin,zmax = ACTION['exact_witness_bounds_m']['z']
    physical = {k:v for k,v in original['checks'].items() if k!='actual_all_body_clearance'}
    # These are sufficient negative-certificate conditions, never a passage label
    # inferred from hand displacement or failure to finish the controller.
    checks = dict(all_physical_checks=all(physical.values()),
        actual_contact_stop=read(run/'followup_result.json').get('contact_stop')=='FOLLOWUP_NATIVE_OBSTACLE_CONTACT_STOP',
        actual_native_contacts=bool(read(run/'followup_native_contacts.json')),
        actual_advance_executed=bool((aligned&(a['velocity_command'][:,0]>.01)).any()),
        exact_native_interior_witness=witness['actual_inner_ball_radius_m']>=.006,
        selected_corridor_covered=bool(low[1]+.005<ymin and ymax<high[1]-.005),
        full_z_tube_covered=bool(low[2]+.005<zmin and zmax<high[2]-.005),
        prealignment_before_wall=bool(np.all(points[~aligned,0]<low[0]+.005)),
        actual_aligned_witness_in_corridor=bool(aligned.any() and np.all(
            (points[aligned,1]>=ymin)&(points[aligned,1]<=ymax))),
        actual_witness_in_z_tube=bool(np.all((points[:,2]>=zmin)&(points[:,2]<=zmax))),
        all_ticks_recorded=bool(np.all(np.diff(a['step'])==1)),
        exact_witness_x_step_bound=bool(np.max(abs(np.diff(points[:,0])))<=ACTION['max_root_step_x_m']),
        wall_eroded_thickness_exceeds_step=bool(size[0]-.010>ACTION['max_root_step_x_m']),
        entry_before_wall=bool(points[0,0]<=low[0]+.005),
        completion_implies_crossing=bool(read(run/'followup_action_frozen.json')['candidate_plane_x_m']+.106>low[0]+.005))
    required = {k:v for k,v in checks.items() if k not in ('actual_contact_stop','actual_native_contacts')}
    blocked = all(required.values())
    passed = all(original['checks'].values())
    if blocked and passed:
        raise ValueError('Contradictory full-body passage and selected-corridor blockage')
    label = 'PASSABLE' if passed else 'BLOCKED' if blocked else 'LABEL_UNKNOWN'
    labels = dict(left='LABEL_UNKNOWN',right='LABEL_UNKNOWN',overall='LABEL_UNKNOWN')
    labels[side] = label
    if passed:
        labels['overall'] = 'PASSABLE'
    archive = run/'audit_sources'/(sha(paired.__file__)+'.py')
    if not archive.exists():
        shutil.copyfile(paired.__file__,archive)
    sources = dict(original['source_hashes'])
    sources.update({str(p.relative_to(run)):sha(p) for p in (source,wrapper,archive)})
    return dict(original,schema='round4070-g.sim5090.candidate-corridor-outcome.v3',
        labels=labels,independently_validated_candidate_outcome=label!='LABEL_UNKNOWN',
        blocking_proof=dict(status='VERIFIED' if blocked else 'NOT_VERIFIED',checks=checks,required_checks=required,
            corridor_y_m=[ymin,ymax],scope='Executed selected candidate corridor after alignment, '
                'exact native interior witness and complete 200Hz path; direct contact is '
                'recorded but is not needed for the native closed-corridor geometric certificate; '
                'not a claim about other routes or unrestricted navigation.'),
        source_hashes=sources,auditor_sha256=sha(__file__),
        underlying_paired_auditor_sha256=sha(paired.__file__),
        scope='Unchanged V3.5 candidate action and physical gates. PASS requires actual full-body '
            'clearance. Finite-wall BLOCKED requires the independently checked sufficient corridor '
            'certificate; controller failure remains UNKNOWN. New-run V3 evidence '
            'only; frozen and prior outcome records are not rewritten.')
