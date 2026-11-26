"""Versioned global static-wall certificate after an executed mechanical STOP.

No original label is rewritten. Refusal alone is insufficient: this requires
real hand/wall force, coordinated bounded withdrawal and a native fixed wall
covering every admissible exact interior-witness path of BOTH candidates.
It does not claim candidate alignment or asymmetric evidence occurred.
"""
from pathlib import Path
import shlex
import sys

import numpy as np

from run_sim5090_v1 import ROOT, read, sha, write
from audit_sim5090_cloth import bind_library
from physics_wall_evidence import validate_wall_snapshot
from sim5090_g1_continuous_v3 import quaternion_matrix_wxyz

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'


def certify(run):
    prior=read(run/'candidate_outcome_audit.json')
    for name,digest in prior['source_sha256'].items():
        if sha(run/name)!=digest:raise ValueError('Original candidate audit input changed')
    if not all(prior['checks'].values()):raise ValueError('Failed physical check cannot receive this certificate')
    evidence=read(run/'g_wall_collision_evidence.json')
    wall=validate_wall_snapshot(evidence,evidence['expected_wall_evaluation_only'])
    low=np.asarray(wall['center_xyz'])-np.asarray(wall['size_xyz'])/2
    high=np.asarray(wall['center_xyz'])+np.asarray(wall['size_xyz'])/2
    library_path=OUT.parent/'sim5090_v2/native_calibration01/native_collision_library_5090.json'
    library=bind_library(run,library_path)
    with np.load(run/'candidate_bilateral.npz') as archive:a={k:archive[k] for k in archive.files}
    contacts=read(run/'candidate_contacts.json');events=read(run/'candidate_events.json')
    mechanical=[r for r in contacts if r['body'].endswith('rubber_hand') and r['normal_force_n']>5.]
    stop_events=[r for r in events if r['phase']=='COORDINATED_STOP_RETRACT']
    first_contact=min((r['step'] for r in mechanical),default=-1)
    stop_step=stop_events[0]['step'] if stop_events else -2
    names=read(run/'asset_evidence.json')['body_names']
    hand_ids=[names.index(side+'_rubber_hand') for side in ('left','right')]
    def local_hands(index):
        return (a['body_pos'][index,hand_ids]-a['root'][index,:3])@quaternion_matrix_wxyz(a['root'][index,3:7])
    backward=local_hands(0)[:,0]-local_hands(-1)[:,0]
    speed=np.linalg.norm(a['base_lin_vel_b'][:,:2],axis=1)
    tilt=np.arccos(np.clip(-a['projected_gravity_b'][:,2],-1,1))
    stable=(speed<=.06)&(tilt<=.12)
    tail=len(stable)-1
    while tail>0 and stable[tail-1]:tail-=1
    proof=prior['blocking_proof']['checks'];w=a['witness_pos']
    checks=dict(native_wall_geometry_validated=True,
        all_original_physical_checks=all(prior['checks'].values()),
        original_tube_proof_except_advance=all(v for k,v in proof.items() if k!='actual_candidate_advance'),
        measured_mechanical_hand_wall_contact=bool(mechanical),
        stop_on_actual_contact_same_sample=first_contact>=0 and first_contact==stop_step,
        stop_has_zero_command_before_next_step=stop_step>=0 and bool(np.all(a['velocity_command'][stop_step]==0.)),
        stop_is_explicit_stand=stop_step>=0 and a['policy_walk_flag'][stop_step]==0.,
        both_arm_command_targets_retracted=bool(np.max(abs(a['q_cmd'][-1,15:]))<=1e-6),
        both_actual_hands_withdrawn=bool(np.all(backward>=.05)),
        terminal_tracking_error=bool(np.max(abs(a['q_cmd'][-1,15:]-a['q'][-1,15:]))<=.15),
        independently_measured_stable_half_second=bool(stable[-1] and (len(stable)-1-tail)*.005>=.5),
        full_native_wall_y_coverage=bool(low[1]+.005<-.35 and high[1]-.005>.35),
        full_native_wall_z_coverage=bool(low[2]+.005<.45 and high[2]-.005>1.25),
        exact_native_interior_ball=library['action_witness']['actual_inner_ball_radius_m']>=.006,
        all_recorded_witnesses_in_tube=bool(np.all((abs(w[:,1])<=.35)&(w[:,2]>=.45)&(w[:,2]<=1.25))),
        no_discrete_witness_jump=bool(np.max(abs(np.diff(w[:,0])))<=.020),
        eroded_wall_wider_than_witness_step=bool(high[0]-low[0]-.010>.020))
    checks={key:bool(value) for key,value in checks.items()}
    return dict(schema='SIM5090_NATIVE_GLOBAL_WALL_STOP_CERTIFICATE_V1',status='BLOCKED' if all(checks.values()) else 'LABEL_UNKNOWN',
        checks=checks,both_actual_hand_withdrawal_m=backward.tolist(),measured_mechanical_contact_samples=len(mechanical),
        peak_measured_hand_wall_force_n=max((r['normal_force_n'] for r in mechanical),default=0.),
        exact_scope='Both candidate corridors share a native verified static wall covering the entire admissible witness tube; real mechanical contact caused same-step STOP and bilateral withdrawal. No side-aligned advance is claimed. A safe refusal without this complete wall proof remains UNKNOWN.',
        original_audit_status_preserved=prior['status'],former_advance_requirement=proof['actual_candidate_advance'],
        original_audit_sha256=sha(run/'candidate_outcome_audit.json'),auditor_sha256=sha(__file__),
        source_sha256={n:sha(run/n) for n in ('candidate_bilateral.npz','candidate_contacts.json','candidate_events.json','g_wall_collision_evidence.json','native_body_inventory.json')},
        frozen_E1_and_V5_V6_semantics_changed=False,scope_limit='Standing bounded candidate tube, not arbitrary crawling or detour paths. Discrete recorded checks do not establish a continuous-time guarantee.')


def main():
    source=OUT/'continuations/v4_6_wall_adapter_retry/state.json';state=read(source);cohort=[]
    for row in state['cohort']:
        if row['scene_id']!='BI_A02_RIGID_BOARD':continue
        labels=dict(row['labels']);certificates={}
        for side in ('left','right'):
            run=ROOT/row['actual_candidate_branches'][side];path=run/'candidate_wall_stop_certificate_v1.json'
            result=read(path) if path.exists() else certify(run)
            if result['auditor_sha256']!=sha(__file__):raise ValueError('Existing certificate uses different source')
            if not path.exists():write(path,result)
            labels[side]=result['status'];certificates[side]=str(path.relative_to(ROOT))
        labels['overall']='BLOCKED' if labels['left']==labels['right']=='BLOCKED' else 'LABEL_UNKNOWN'
        cohort.append(dict(row,labels=labels,outcome_supervision_eligible=labels['overall']=='BLOCKED',
            fully_labeled_bimanual=labels['overall']=='BLOCKED',training_admitted=False,
            label_evidence_revision='SIM5090_NATIVE_GLOBAL_WALL_STOP_CERTIFICATE_V1',new_certificates=certificates))
    folder=OUT/'continuations/v4_8_native_wall_stop_certificate';folder.mkdir(parents=True,exist_ok=True)
    write(folder/'state.json',dict(schema='SIM5090_NATURAL_OUTCOME_REGRESSION_STATE_V1',status='NATIVE_GLOBAL_WALL_CERTIFICATES_RECORDED',
        completed=[],cohort=cohort,extra_physics_launches=0,research_complete=False,original_paired_state_sha256=sha(source),
        exact_resume_command=shlex.join([sys.executable,str(Path(__file__).resolve())])))
    print('ACTUAL_NATIVE_WALL_CERTIFICATES',[(r['scene_id'],r['labels']) for r in cohort])


if __name__=='__main__':main()
