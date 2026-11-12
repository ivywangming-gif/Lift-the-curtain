"""Unchanged finite corridor physics certificate, explicit new rigid adapter provenance."""
import argparse
from pathlib import Path
import shutil

import audit_sim5090_paired_run as parent
import audit_sim5090_lateral_outcome_v3 as lateral
from run_sim5090_v1 import read,sha,write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    run = parser.parse_args().run.resolve()
    target = run/'episode_labels_paired_v1.json'
    if target.exists():
        raise FileExistsError('Never replace independent labels')
    fixture = read(run/'recovery_rigid_v1.json')
    if fixture['id']!='SIM5090_FINITE_RIGID_RECOVERY_V1' or fixture['frozen_controller_changed']:
        raise ValueError('Unsupported rigid fixture protocol')
    wrapper = run/'source_snapshot/sim5090_g1_rigid_recovery_v1.py'
    profiles = run/'source_snapshot/sim5090_rigid_recovery_profiles_v1.py'
    if sha(wrapper)!=fixture['source_sha256'] or sha(profiles)!=fixture['profiles_sha256']:
        raise ValueError('Rigid fixture source mismatch')
    parent.outcome_auditor = lateral
    archive = run/'audit_sources'
    archive.mkdir(exist_ok=True)
    for source in (Path(__file__),Path(parent.__file__)):
        dest = archive/(sha(source)+'.py')
        if not dest.exists():
            shutil.copyfile(source,dest)
    result = parent.audit(run)
    result.update(schema='round4070-g.sim5090.finite-rigid-shared-probe.v1',
        auditor_sha256=sha(__file__),underlying_paired_auditor_sha256=sha(parent.__file__),
        underlying_finite_corridor_auditor_sha256=sha(lateral.__file__),
        physical_acceptance_changed=False,
        scope='New A02 finite rigid fixtures only. Actual all-body clearance or the unchanged '
            'exact native interior-witness/candidate-corridor certificate. All joint, stability, '
            'native collision, restore and recovery checks retained; no cloth is present. '
            'The original B-family lateral builder is not used to author this geometry.')
    for path in (run/'recovery_fixture_v1.json',run/'recovery_rigid_v1.json',run/'effective_scene.json',
            wrapper,profiles,archive/(sha(parent.__file__)+'.py')):
        result['source_hashes'][str(path.relative_to(run))] = sha(path)
    write(target,result)
    print('FINITE_RIGID_LABELS',result['labels'],result['fully_labeled_left_right_overall'],flush=True)


if __name__=='__main__':
    main()
