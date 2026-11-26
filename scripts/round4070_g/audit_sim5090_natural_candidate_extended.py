"""Independently verify a recorded natural-motion candidate outcome.

Controller refusal is never BLOCKED. A whole-body passage requires sampled
native collider/cloth clearance; a refusal needs a verified static-wall proof
covering the complete frozen witness tube. UNKNOWN stays UNKNOWN.
"""
import argparse
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from run_sim5090_v1 import read,sha,write
from sim5090_natural_candidate_extended import ACTION,load_prepared
from audit_sim5090_cloth import bind_library,prepared_parts,audit as audit_cloth
from collision_clearance import actual_collider_min_world_x
from lift_curtain.control.falcon_contract import JOINT_KP,JOINT_KD,JOINT_POS_LOWER,JOINT_POS_UPPER,JOINT_VELOCITY_LIMIT,JOINT_EFFORT_LIMIT,ISAACLAB_TO_OFFICIAL


def alias(source,target):
    if target.exists():
        if sha(source)!=sha(target):raise ValueError("Derived audit alias differs")
    else:os.link(source,target)


def audit(run,prepared_path):
    prepared,parent,snapshot=load_prepared(prepared_path)
    summary=read(run/'summary.json')
    if not (run/'candidate_bilateral.npz').exists():
        return dict(status='LABEL_UNKNOWN',reason='No complete candidate physical record',labels={read(run/'execution_config.json')['side']:'LABEL_UNKNOWN'},formal_episode=False)
    frozen=read(run/'candidate_action.json')
    if any(frozen.get(k)!=v for k,v in ACTION.items()):raise ValueError('Candidate action changed')
    worker=run/'sim5090_natural_candidate_extended.py'
    if sha(worker)!=frozen['worker_sha256']:raise ValueError('Archived worker bytes changed')
    with np.load(run/'candidate_bilateral.npz',allow_pickle=False) as archive:a={k:archive[k] for k in archive.files}
    restore=read(run/'state_restore.json')
    library_path=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
    library=bind_library(run,library_path)
    if sha(library_path)!=frozen['library_sha256']:raise ValueError('Native collision library changed')
    parts=[dict(part,geometry=geometry) for part,geometry in prepared_parts(library)]
    mapping=np.asarray(ISAACLAB_TO_OFFICIAL)
    previous=np.vstack((snapshot['previous_target_isaac'][mapping],a['q_cmd'][:-1]))
    calculated_pd=JOINT_KP*(previous-a['q'])-JOINT_KD*a['qdot']
    phase=a['phase'];advance=phase=='CANDIDATE_ADVANCE';w=a['witness_pos']
    checks=dict(explicit_restore=restore['status']=='EXPLICIT_STATE_MATCHED' and all(restore['checks'].values()),
        first_q=bool(np.max(abs(a['q'][0]-snapshot['q_isaac'][mapping]))<=1e-6),
        first_qdot=bool(np.max(abs(a['qdot'][0]-snapshot['qdot_isaac'][mapping]))<=1e-6),
        first_root_pose=bool(np.max(abs(a['root'][0]-snapshot['root_state_w'][:7]))<=1e-5),
        first_body_positions=bool(np.max(abs(a['body_pos'][0]-snapshot['body_pos']))<=1e-5),
        finite=all(np.isfinite(a[k]).all() for k in ('q','qdot','q_cmd','pd_effort_proxy','body_pos','body_quat','root','witness_pos')),
        complete_200hz_clock=bool(len(a['step'])>=2 and np.array_equal(a['step'],np.arange(len(a['step']))) and np.allclose(np.diff(a['physics_time_s']),.005,rtol=0,atol=1e-7)),
        no_technical_stop=summary.get('hard_stop') is None and summary.get('status')=='EXECUTED_PENDING_INDEPENDENT_AUDIT',
        settled=summary.get('settle_completed') is True,
        position_limits=bool(np.all(a['q']>=JOINT_POS_LOWER-.005) and np.all(a['q']<=JOINT_POS_UPPER+.005)),
        command_limits=bool(np.all(a['q_cmd']>=JOINT_POS_LOWER-.005) and np.all(a['q_cmd']<=JOINT_POS_UPPER+.005)),
        velocity_limits=bool(np.all(abs(a['qdot'])<=JOINT_VELOCITY_LIMIT+.01)),
        effort_proxy_recalculation=bool(np.max(abs(calculated_pd-a['pd_effort_proxy']))<=1e-4),
        effort_proxy_limits=bool(np.all(abs(a['pd_effort_proxy'])<=JOINT_EFFORT_LIMIT+.01)),
        final_speed=bool(np.linalg.norm(a['base_lin_vel_b'][-1,:2])<=.06),
        final_tilt=bool(np.arccos(np.clip(-a['projected_gravity_b'][-1,2],-1,1))<=.12),
        explicit_stand_during_settle=bool(np.all(a['policy_walk_flag'][np.isin(phase,ACTION['explicit_stand_phases'])]==0.)
            and np.all(a['velocity_command'][np.isin(phase,ACTION['explicit_stand_phases'])]==0.)),
        rigid_contacts_within_5mm=all(row['minimum_separation_m']>=-.005 for row in read(run/'candidate_contacts.json')),
        original_usd_unchanged=sha(parent/'g1_safety_scene.usd')==prepared['source_sha256']['g1_safety_scene.usd'])
    support=actual_collider_min_world_x(parts,a['body_pos'][-1],a['body_quat'][-1],expected_body_indices=library['expected_collision_body_indices'])
    passed_clearance=bool(support['min_world_x_m']>=frozen['candidate_plane_x_m']+.10 and np.any(phase=='CANDIDATE_CLEARANCE_SETTLE'))
    cloth_result=None
    if (run/'candidate_cloth.npz').exists():
        with np.load(run/'candidate_cloth.npz',allow_pickle=False) as archive:
            cloth={k:archive[k] for k in archive.files}
        checks['cloth_same_tick_complete']=np.array_equal(cloth['step'],a['step'])
        checks['cloth_explicit_initial_position']=bool(np.max(abs(cloth['positions'][0]-snapshot['cloth_positions']))<=1e-6)
        checks['cloth_explicit_initial_velocity']=bool(np.max(abs(cloth['velocities'][0]-snapshot['cloth_velocities']))<=1e-6)
        # Reuse the unmodified native geometry verifier on explicit derived
        # aliases. These are in this NEW branch directory, never original raw.
        alias(run/'candidate_bilateral.npz',run/'followup_synchronized_bilateral.npz')
        alias(run/'candidate_cloth.npz',run/'followup_synchronized_cloth.npz')
        audit_path=run/'candidate_cloth_independent_audit.json'
        cloth_result=read(audit_path) if audit_path.exists() else audit_cloth(run,library_path,followup=True)
        if not audit_path.exists():write(audit_path,cloth_result)
        for name,digest in cloth_result['source_hashes'].items():
            if sha(run/name)!=digest:raise ValueError('Cloth audit source changed')
        checks['independent_200hz_cloth_clearance']=cloth_result['status']=='DISCRETE_200HZ_5MM_CLEAR'
    proof=None
    wall_path=run/'g_wall_collision_evidence.json'
    if wall_path.exists():
        from physics_wall_evidence import validate_wall_snapshot
        evidence=read(wall_path);adapter=read(run/'wall_capture_adapter.json')
        if sha(run/'source_snapshot/physics_wall_evidence_bimanual.py')!=adapter['adapted_source_sha256']:
            raise ValueError('Native wall query archive differs')
        wall=validate_wall_snapshot(evidence,evidence['expected_wall_evaluation_only'])
        center,size=np.asarray(wall['center_xyz']),np.asarray(wall['size_xyz']);low,high=center-size/2,center+size/2
        witness=library['action_witness']
        proof_checks=dict(actual_candidate_advance=bool(np.any(advance & (a['velocity_command'][:,0]>.01))),
            actual_forward_motion=bool(a['root'][:,0].max()-a['root'][0,0]>=.005),
            exact_native_interior_witness=witness['actual_inner_ball_radius_m']>=.006,
            full_y_tube_covered=bool(low[1]+.005<-.35 and .35<high[1]-.005),
            full_z_tube_covered=bool(low[2]+.005<.45 and 1.25<high[2]-.005),
            actual_witness_in_tube=bool(np.all((w[:,1]>=-.35)&(w[:,1]<=.35)&(w[:,2]>=.45)&(w[:,2]<=1.25))),
            recorded_witness_step_bound=bool(np.max(abs(np.diff(w[:,0])))<=.020),
            eroded_wall_thickness_exceeds_step=bool(high[0]-low[0]-.010>.020),
            initial_witness_before_wall=bool(w[0,0]<=low[0]+.005),
            successful_clearance_would_cross_wall=bool(frozen['candidate_plane_x_m']+.10+.006>low[0]+.005))
        proof=dict(status='VERIFIED' if all(checks.values()) and all(proof_checks.values()) else 'NOT_VERIFIED',checks=proof_checks,
            scope='Actual bounded candidate attempt plus static native wall spanning the entire exact interior-witness tube. Neither probe response nor refusal alone assigns BLOCKED.')
    passable=all(checks.values()) and passed_clearance
    blocked=proof is not None and proof['status']=='VERIFIED'
    if passable and blocked:raise ValueError('Contradictory whole-body clearance and blocking proof')
    status='PASSABLE' if passable else 'BLOCKED' if blocked else 'LABEL_UNKNOWN'
    sources=['candidate_bilateral.npz','candidate_action.json','candidate_events.json','candidate_contacts.json','summary.json','state_restore.json','execution_config.json',worker.name]
    if (run/'candidate_cloth.npz').exists():sources.extend(['candidate_cloth.npz','candidate_cloth_independent_audit.json'])
    return dict(schema='SIM5090_NATURAL_CANDIDATE_INDEPENDENT_AUDIT_V1',status=status,candidate_side=frozen['candidate_side'],
        labels={frozen['candidate_side']:status},checks=checks,actual_all_body_clearance=passed_clearance,
        final_native_collider_min_x_m=support['min_world_x_m'],blocking_proof=proof,formal_episode=False,
        original_prefix_exclusive_step=prepared['first_decision_control_step'],source_run=prepared['source_run'],
        source_sha256={name:sha(run/name) for name in sources},auditor_sha256=sha(__file__),
        scope='Independent candidate physical outcome from explicitly restored natural probe state. Paired episode admission and grouped split remain separate. Solver warm starts/internal RNG are not serialized. Sampled geometry is not a continuous-time guarantee.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True,type=Path);parser.add_argument('--prepared',required=True,type=Path)
    args=parser.parse_args();target=args.run/'candidate_outcome_audit.json'
    if target.exists():raise FileExistsError('Outcome audit is append-only')
    result=audit(args.run.resolve(),args.prepared.resolve());write(target,result)
    shutil.copyfile(__file__,args.run/Path(__file__).name)
    print('NATURAL_CANDIDATE_AUDIT',result['status'],{k:v for k,v in result.get('checks',{}).items() if not v},flush=True)
