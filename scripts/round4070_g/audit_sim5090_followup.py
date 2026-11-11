"""Independently replay candidate outcome gates; UNKNOWN never means BLOCKED."""
import argparse
from pathlib import Path
import sys

import numpy as np

from run_sim5090_v1 import ROOT,read,sha,write
sys.path.insert(0,str(ROOT))
from sim5090_followup import ACTION,LIBRARY
from audit_sim5090_cloth import bind_library,prepared_parts
from collision_clearance import actual_collider_min_world_x,_rotations
from lift_curtain.control.falcon_contract import JOINT_POS_LOWER,JOINT_POS_UPPER,JOINT_VELOCITY_LIMIT,JOINT_EFFORT_LIMIT


def audit(run):
    frozen = read(run/'followup_action_frozen.json')
    for key,value in ACTION.items():
        if frozen.get(key) != value:
            raise ValueError('Follow-up contract changed: '+key)
    source = run/'source_snapshot/sim5090_followup.py'
    limits = run/'source_snapshot/falcon_contract.py'
    if (sha(source) != frozen['source_sha256'] or sha(LIBRARY) != frozen['native_library_sha256']
            or sha(limits)!=frozen['limits_source_sha256']):
        raise ValueError('Follow-up source/library bytes mismatch')
    audit_sources = [source,limits,run/'asset_evidence.json',run/'native_body_inventory.json',run/'run_config.json',
        run/'summary.json',run/'followup_action_frozen.json',run/'followup_result.json',run/'followup_native_contacts.json']
    library = bind_library(run,LIBRARY)
    config = read(run/'run_config.json')
    summary = read(run/'summary.json')
    result = read(run/'followup_result.json')
    paths = [run/n for n in ('synchronized_bilateral_diagnostic.npz','followup_synchronized_bilateral.npz')]
    arrays = []
    for path in paths:
        with np.load(path,allow_pickle=False) as raw:
            arrays.append({k:raw[k] for k in raw.files})
    probe,a = arrays
    checks = dict(
        probe_complete=bool(summary.get('retract_return_verified') and not summary.get('hard_stop')
            and 'post_retract_stand' in summary.get('phases',[])),
        action_completed_without_technical_stop=result.get('hard_stop') is None and result.get('settle_completed') is True,
        native_contact_depth_clear=all(c['minimum_separation_m']>=-.005 for c in read(run/'followup_native_contacts.json')),
        actual_clocks_contiguous=bool(all(len(v['q'])>=2 and np.allclose(np.diff(v['physics_time_s']),.005,rtol=0,atol=1e-7) for v in arrays)
            and abs(a['physics_time_s'][0]-probe['physics_time_s'][-1]-.005)<1e-7),
        finite=all(np.isfinite(v[k]).all() for v in arrays for k in ('q','qdot','q_cmd','pd_effort_proxy','body_pos','body_quat','root')),
        joint_limits=all(np.all(v['q']>=JOINT_POS_LOWER-.005) and np.all(v['q']<=JOINT_POS_UPPER+.005) for v in arrays),
        velocity_limits=all(np.all(abs(v['qdot'])<=JOINT_VELOCITY_LIMIT+.01) for v in arrays),
        pd_proxy_limits=all(np.all(abs(v['pd_effort_proxy'])<=JOINT_EFFORT_LIMIT+.01) for v in arrays),
        settled_speed=bool(np.linalg.norm(a['base_lin_vel_b'][-1,:2])<=ACTION['final_planar_speed_max_mps']),
        settled_tilt=bool(np.arccos(np.clip(-a['projected_gravity_b'][-1,2],-1,1))<=ACTION['final_tilt_max_rad']),
    )
    parts = [dict(p,geometry=g) for p,g in prepared_parts(library)]
    support = actual_collider_min_world_x(parts,a['body_pos'][-1],a['body_quat'][-1],
        expected_body_indices=library['expected_collision_body_indices'])
    checks['actual_all_body_clearance'] = bool(support['min_world_x_m']>=frozen['candidate_plane_x_m']+.10)
    if (run/'synchronized_cloth_diagnostic.npz').exists():
        for name in ('probe_cloth_audit_v3.json','followup_cloth_audit_v3.json'):
            path = run/name
            checks[name] = bool(path.exists() and read(path)['status']=='DISCRETE_200HZ_5MM_CLEAR')
            if path.exists():
                audit_sources.append(path)
                audit_sources += [run/n for n in read(path)['source_hashes']]
                for src,digest in read(path)['source_hashes'].items():
                    if sha(run/src)!=digest:
                        raise ValueError('Independent cloth audit source changed')
    blocking = None
    wall_path = run/'g_wall_collision_evidence.json'
    if wall_path.exists():
        from physics_wall_evidence import validate_wall_snapshot
        evidence = read(wall_path)
        adapter = read(run/'wall_capture_adapter.json')
        archive = run/'source_snapshot/physics_wall_evidence_bimanual.py'
        if (sha(archive)!=adapter['adapted_source_sha256'] or evidence['source_sha256']!=sha(archive)
                or evidence['native_binding_sha256']!=library['runtime_physx_binding']['module_sha256']):
            raise ValueError('Actual native wall query source/binary changed')
        audit_sources += [wall_path,run/'wall_capture_adapter.json',archive]
        wall = validate_wall_snapshot(evidence,evidence['expected_wall_evaluation_only'])
        center,size = np.asarray(wall['center_xyz']),np.asarray(wall['size_xyz'])
        low,high = center-size/2,center+size/2
        w = library['action_witness']
        rotations,_ = _rotations(a['body_quat'][:,w['body_index']],1e-4)
        points = a['body_pos'][:,w['body_index']]+np.einsum('nij,j->ni',rotations,np.asarray(w['point_body_m']))
        tube = ACTION['exact_witness_bounds_m']
        physical_checks = {k:v for k,v in checks.items() if k!='actual_all_body_clearance'}
        proof_checks = dict(
            all_physical_checks=all(physical_checks.values()),
            actual_contact_stop=result.get('contact_stop')=='FOLLOWUP_NATIVE_OBSTACLE_CONTACT_STOP',
            actual_contact_samples=bool(read(run/'followup_native_contacts.json')),
            actual_advance_executed=bool(((a['velocity_command'][:,0]>0.01)
                &(a['step']*.005>=ACTION['lateral_duration_s'])).any()),
            exact_native_interior_witness=w['actual_inner_ball_radius_m']>=.006,
            y_covered=bool(low[1]+.005<tube['y'][0] and tube['y'][1]<high[1]-.005),
            z_covered=bool(low[2]+.005<tube['z'][0] and tube['z'][1]<high[2]-.005),
            actual_witness_stays_in_tube=bool(np.all((points[:,1]>=tube['y'][0])&(points[:,1]<=tube['y'][1])
                &(points[:,2]>=tube['z'][0])&(points[:,2]<=tube['z'][1]))),
            all_actual_ticks_recorded=bool(np.all(np.diff(a['step'])==1)),
            actual_witness_step_bound=bool(np.max(abs(np.diff(points[:,0])))<=ACTION['max_root_step_x_m']),
            wall_eroded_width_exceeds_step=bool(high[0]-low[0]-.010>ACTION['max_root_step_x_m']),
            entry_before_wall=bool(points[0,0]<=low[0]+.005),
            completion_implies_crossing=bool(frozen['candidate_plane_x_m']+.10+.006>low[0]+.005))
        blocking = dict(status='VERIFIED' if all(proof_checks.values()) else 'NOT_VERIFIED',checks=proof_checks,
            scope='Executed selected-side action and exact native interior witness in a fixed finite wall spanning '
                  'the entire frozen witness tube; no valid <=20mm discrete step can skip its >20mm eroded thickness. '
                  'Contact refusal by itself is not the proof.',wall_source_sha256=sha(wall_path),
            maximum_actual_witness_step_x_m=float(np.max(abs(np.diff(points[:,0])))))
    status = 'PASSABLE' if all(checks.values()) else 'BLOCKED' if blocking and blocking['status']=='VERIFIED' else 'LABEL_UNKNOWN'
    side = frozen['candidate_side']
    labels = {'left':'LABEL_UNKNOWN','right':'LABEL_UNKNOWN','overall':status if status=='PASSABLE' else 'LABEL_UNKNOWN'}
    labels[side] = status
    return dict(schema='round4070-g.sim5090.independent-outcome.v3',labels=labels,
        learning_admitted=False,pilot=True,fully_labeled_left_and_right=False,
        independently_validated_candidate_outcome=status in ('PASSABLE','BLOCKED'),checks=checks,blocking_proof=blocking,
        final_actual_collider_min_x_m=support['min_world_x_m'],candidate_threshold_x_m=frozen['candidate_plane_x_m']+.10,
        source_hashes={p.relative_to(run).as_posix():sha(p) for p in paths+audit_sources},
        native_library_sha256=sha(LIBRARY),
        auditor_sha256=sha(__file__),
        reason='Executed candidate action plus complete native-geometry clearance/recovery' if status=='PASSABLE'
            else 'Executed candidate action plus native fixed-wall interior-witness blocking proof' if status=='BLOCKED'
            else 'Failed/unavailable technical or outcome evidence; no blocking proof, therefore UNKNOWN',
        scope='One preselected side after one genuinely synchronous bilateral probe; opposite side remains UNKNOWN. '
              'Pilot outcomes are not counted as fully labeled M0-M6 training episodes.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    args = parser.parse_args()
    output = args.run/'episode_labels_v3_audit.json'
    if output.exists():
        raise FileExistsError('Never replace independent outcome evidence')
    import shutil
    archive = args.run/'audit_sources'/(sha(__file__)+'.py')
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        shutil.copyfile(__file__,archive)
    result = audit(args.run.resolve())
    write(output,result)
    print(result)


if __name__=='__main__':
    main()
