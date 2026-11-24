"""Verify explicit-state candidate branches without retiming recorded physics."""
import argparse
from pathlib import Path
import shutil

import numpy as np

import audit_sim5090_followup as base_auditor
from audit_sim5090_wall_outcome_v4 import BASE_SHA
from lift_curtain.control.falcon_contract import ISAACLAB_TO_OFFICIAL
from run_sim5090_v1 import read,sha,write


def audit(run):
    if sha(base_auditor.__file__)!=BASE_SHA:
        raise ValueError('Underlying physics verifier changed')
    base = base_auditor.audit(run)
    restore_path = run/'state_restore_v1.json'
    restore = read(restore_path)
    snapshot_path = run/'paired_explicit_state_v1.npz'
    wrapper = run/'source_snapshot/sim5090_g1_paired_v3.py'
    if (restore['status']!='EXPLICIT_STATE_MATCHED' or not all(restore['checks'].values())
            or sha(snapshot_path)!=restore['shared_probe_snapshot_sha256']
            or sha(wrapper)!=restore['source_sha256']):
        raise ValueError('Explicit-state restoration evidence failed or changed')
    with np.load(snapshot_path,allow_pickle=False) as raw:
        snapshot = {k:raw[k] for k in raw.files}
    with np.load(run/'followup_synchronized_bilateral.npz',allow_pickle=False) as raw:
        actual = {k:raw[k] for k in raw.files}
    with np.load(run/'shared_probe_terminal_body.npz',allow_pickle=False) as raw:
        shared = {k:raw[k][:1] for k in ('q','qdot','root','body_pos','body_quat','physics_time_s')}
    mapping = np.array(ISAACLAB_TO_OFFICIAL)
    checks = {k:v for k,v in base['checks'].items() if k!='actual_clocks_contiguous'}
    checks.update(actual_branch_clock=bool(np.allclose(np.diff(actual['physics_time_s']),.005,rtol=0,atol=1e-7)
        and abs(actual['physics_time_s'][0]-restore['actual_branch_start_physics_time_s'])<1e-7),
        shared_terminal_clock=bool(abs(shared['physics_time_s'][0]-snapshot['physics_time_s'])<1e-7),
        restored_q=bool(np.max(abs(actual['q'][0]-snapshot['q'][0,mapping]))<=1e-6),
        restored_qdot=bool(np.max(abs(actual['qdot'][0]-snapshot['qdot'][0,mapping]))<=1e-6),
        restored_root=bool(np.max(abs(actual['root'][0,:3]-snapshot['root'][0,:3]))<=1e-5),
        restored_all_body_positions=bool(np.max(abs(actual['body_pos'][0]-snapshot['body_link_pose'][0,:,:3]))<=1e-5),
        shared_terminal_body_positions=bool(np.max(abs(shared['body_pos'][0]-snapshot['body_link_pose'][0,:,:3]))<=1e-5),
        shared_terminal_q=bool(np.max(abs(shared['q'][0]-snapshot['q'][0,mapping]))<=1e-6))
    a,b = actual['body_quat'][0],snapshot['body_link_pose'][0,:,3:]
    checks['restored_all_body_quaternions'] = bool(np.minimum(abs(a-b).max(-1),abs(a+b).max(-1)).max()<=1e-5)
    sources = dict(base['source_hashes'])
    extras = [restore_path,snapshot_path,wrapper,run/'shared_probe_terminal_body.npz']
    if 'cloth_positions' in snapshot:
        with np.load(run/'followup_synchronized_cloth.npz',allow_pickle=False) as raw:
            checks['restored_cloth_positions'] = bool(np.max(abs(raw['positions'][0]-snapshot['cloth_positions'][0]))<=1e-6)
            checks['restored_cloth_velocities'] = bool(np.max(abs(raw['velocities'][0]-snapshot['cloth_velocities'][0]))<=1e-6)
    wall_cloth = run/'static_wall_cloth_audit_v1.json'
    if (run/'g_wall_collision_evidence.json').exists() and 'cloth_positions' in snapshot:
        static = read(wall_cloth)
        checks['actual_static_wall_cloth'] = static['status']=='DISCRETE_200HZ_5MM_CLEAR' and len(static['phases'])==2
        extras.append(wall_cloth)
        for name,digest in static['source_hashes'].items():
            if sha(run/name)!=digest:
                raise ValueError('Static-wall/cloth source changed')
            sources[name] = digest
        archived = run/'audit_sources'/(static['auditor_sha256']+'.py')
        if sha(archived)!=static['auditor_sha256']:
            raise ValueError('Static-wall auditor archive changed')
        extras.append(archived)
    physical = {k:v for k,v in checks.items() if k!='actual_all_body_clearance'}
    proof = base.get('blocking_proof')
    blocked = False
    if proof:
        proof_checks = {k:v for k,v in proof['checks'].items()
            if k not in ('all_physical_checks','actual_contact_stop','actual_contact_samples')}
        blocked = all(proof_checks.values()) and all(physical.values())
        proof = dict(proof,required_full_tube_checks=proof_checks,
            status='VERIFIED' if blocked else 'NOT_VERIFIED')
    if blocked and checks['actual_all_body_clearance']:
        raise ValueError('Contradictory actual passage and native full-tube obstruction')
    status = 'PASSABLE' if all(checks.values()) else 'BLOCKED' if blocked else 'LABEL_UNKNOWN'
    side = read(run/'followup_action_frozen.json')['candidate_side']
    labels = dict(left='LABEL_UNKNOWN',right='LABEL_UNKNOWN',overall='LABEL_UNKNOWN')
    labels[side] = status
    labels['overall'] = 'PASSABLE' if status=='PASSABLE' else 'LABEL_UNKNOWN'
    sources.update({str(p.relative_to(run)):sha(p) for p in extras})
    return dict(schema='round4070-g.sim5090.v3-explicit-branch-outcome.v1',labels=labels,checks=checks,
        independently_validated_candidate_outcome=status!='LABEL_UNKNOWN',blocking_proof=proof,
        source_hashes=sources,native_library_sha256=base['native_library_sha256'],auditor_sha256=sha(__file__),
        underlying_auditor_sha256=BASE_SHA,
        scope='Actual explicitly restored branch with native clock unchanged. Shared probe terminal state '
            'and each branch start are checked against the same explicit snapshot. Unexposed solver state '
            'is not claimed identical; physical failures remain UNKNOWN. Native full-tube proof is required for BLOCKED.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    target = run/'episode_labels_paired_audit_v1.json'
    if target.exists():
        raise FileExistsError('Append-only branch outcome')
    archive = run/'audit_sources'/(sha(__file__)+'.py')
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        shutil.copyfile(__file__,archive)
    result = audit(run)
    write(target,result)
    print(result['labels'],{k:v for k,v in result['checks'].items() if not v})


if __name__=='__main__':
    main()
