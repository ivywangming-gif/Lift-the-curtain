"""Unchanged paired/native certificate with explicit V2 fixture provenance."""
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
    if fixture['id']!='SIM5090_FINITE_RIGID_RECOVERY_V2' or fixture['frozen_controller_changed']:
        raise ValueError('Unsupported rigid fixture protocol')
    sources = {
        'sim5090_g1_rigid_recovery_v2.py':'source_sha256',
        'sim5090_rigid_recovery_profiles_v2.py':'profiles_sha256',
        'sim5090_g1_rigid_recovery_v1.py':'native_authoring_source_sha256'}
    archived = [run/'source_snapshot'/name for name in sources]
    if any(sha(path)!=fixture[sources[path.name]] for path in archived):
        raise ValueError('V2 rigid fixture source mismatch')
    archive = run/'audit_sources'
    archive.mkdir(exist_ok=True)
    for source in (Path(__file__),Path(parent.__file__)):
        destination = archive/(sha(source)+'.py')
        if not destination.exists():
            shutil.copyfile(source,destination)
    parent.outcome_auditor = lateral
    result = parent.audit(run)
    result.update(schema='round4070-g.sim5090.finite-rigid-shared-probe.v2',
        auditor_sha256=sha(__file__),underlying_paired_auditor_sha256=sha(parent.__file__),
        underlying_finite_corridor_auditor_sha256=sha(lateral.__file__),
        physical_acceptance_changed=False,
        scope='V2 closer A02 fixtures; unchanged actual all-body clearance/native blocking '
            'certificate, joint, collision, stability, restore and recovery checks. '
            'Physical validity does not establish observability from the frozen probe.')
    for path in archived+[run/'recovery_fixture_v1.json',run/'recovery_rigid_v1.json',
            run/'effective_scene.json',archive/(sha(parent.__file__)+'.py')]:
        result['source_hashes'][str(path.relative_to(run))] = sha(path)
    write(target,result)
    print('FINITE_RIGID_V2_LABELS',result['labels'],result['fully_labeled_left_right_overall'],flush=True)


if __name__=='__main__':
    main()
