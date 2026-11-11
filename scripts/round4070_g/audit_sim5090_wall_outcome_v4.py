"""Independent full-tube native-wall proof after an actual bounded action.

An exact, fixed wall spanning every legal witness position rules out a legal
crossing even when cloth prevents the robot from touching that wall. This
proof does not use material identity, hand mobility or controller failure as
the truth label. V3 files remain unchanged.
"""
import argparse
from pathlib import Path
import shutil

import audit_sim5090_followup as base_auditor
from run_sim5090_v1 import read, sha, write

BASE_SHA = 'ef89fa4e2038c6239389f45395086c747652653e6a99cd906118d993293848f7'


def audit(run):
    if sha(base_auditor.__file__)!=BASE_SHA:
        raise ValueError('Versioned underlying physical verifier changed')
    base = base_auditor.audit(run)
    static_path = run/'static_wall_cloth_audit_v1.json'
    static = read(static_path)
    if static['status']!='DISCRETE_200HZ_5MM_CLEAR' or len(static['phases'])!=2:
        raise ValueError('Complete actual cloth/static-wall checks are required')
    for name,digest in static['source_hashes'].items():
        if sha(run/name)!=digest:
            raise ValueError('Changed actual static-wall/cloth evidence')
    static_archive = run/'audit_sources'/(static['auditor_sha256']+'.py')
    if sha(static_archive)!=static['auditor_sha256']:
        raise ValueError('Static-wall auditor archive changed')
    proof = base.get('blocking_proof')
    if not proof:
        raise ValueError('No native fixed-wall geometric proof')
    required = {k:v for k,v in proof['checks'].items()
        if k not in ('actual_contact_stop','actual_contact_samples')}
    physical = {k:v for k,v in base['checks'].items() if k!='actual_all_body_clearance'}
    verified = all(required.values()) and all(physical.values())
    if verified and base['checks']['actual_all_body_clearance']:
        raise ValueError('Contradiction between actual crossing and full-tube wall proof')
    side = read(run/'followup_action_frozen.json')['candidate_side']
    labels = dict(left='LABEL_UNKNOWN',right='LABEL_UNKNOWN',overall='LABEL_UNKNOWN')
    labels[side] = 'BLOCKED' if verified else 'LABEL_UNKNOWN'
    sources = dict(base['source_hashes'])
    sources.update(static['source_hashes'])
    sources[static_path.name] = sha(static_path)
    sources[str(static_archive.relative_to(run))] = sha(static_archive)
    base_archive = run/'audit_sources'/(BASE_SHA+'.py')
    if not base_archive.exists():
        shutil.copyfile(base_auditor.__file__,base_archive)
    sources[str(base_archive.relative_to(run))] = sha(base_archive)
    return dict(schema='round4070-g.sim5090.full-tube-wall-outcome.v4',labels=labels,
        independently_validated_candidate_outcome=verified,learning_admitted=False,pilot=True,
        checks=physical,blocking_proof=dict(proof,required_full_tube_checks=required,
            status='VERIFIED' if verified else 'NOT_VERIFIED'),
        native_library_sha256=base['native_library_sha256'],source_hashes=sources,
        auditor_sha256=sha(__file__),underlying_auditor_sha256=BASE_SHA,
        label_contract='SIM5090_SELECTED_CANDIDATE_FULL_TUBE_BLOCKAGE_V4',
        reason='Executed bounded selected-side action, verified recovery and exact native fixed wall '
            'spanning the complete frozen witness tube; legal step bound cannot skip its eroded thickness',
        scope='Selected side only. Direct wall contact is recorded when present but is not required by '
            'this independently verified geometric impossibility proof. No conclusion about paths outside '
            'the frozen action tube. Opposite side/overall remain UNKNOWN. V3 history is preserved.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    target = run/'episode_labels_v4_audit.json'
    if target.exists():
        raise FileExistsError('Never replace an independent outcome version')
    archive = run/'audit_sources'/(sha(__file__)+'.py')
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        shutil.copyfile(__file__,archive)
    result = audit(run)
    write(target,result)
    print(result['labels'],result['blocking_proof']['status'])


if __name__=='__main__':
    main()
