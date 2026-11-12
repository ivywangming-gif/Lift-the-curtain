"""Reuse unchanged physical outcome tests, adding new fixture source provenance."""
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
        raise FileExistsError('Do not replace independent labels')
    fixture = read(run/'recovery_fixture_v1.json')
    wrapper = run/'source_snapshot/sim5090_g1_recovery_v1.py'
    profiles = run/'source_snapshot/sim5090_recovery_profiles_v1.py'
    if (fixture['frozen_controller_changed'] or sha(wrapper)!=fixture['source_sha256']
            or sha(profiles)!=fixture['profiles_sha256']):
        raise ValueError('New fixture provenance mismatch')
    if fixture['fixture']['kind']=='lateral':
        parent.outcome_auditor = lateral
    archive = run/'audit_sources'
    archive.mkdir(exist_ok=True)
    sources = [Path(__file__),Path(parent.__file__)]
    for source in sources:
        destination = archive/(sha(source)+'.py')
        if not destination.exists():
            shutil.copyfile(source,destination)
    result = parent.audit(run)
    result.update(schema='round4070-g.sim5090.recovery-label-provenance.v1',
        auditor_sha256=sha(__file__),underlying_paired_auditor_sha256=sha(parent.__file__),
        physical_acceptance_changed=False)
    for path in (run/'recovery_fixture_v1.json',run/'effective_scene.json',wrapper,profiles,
            archive/(sha(parent.__file__)+'.py')):
        result['source_hashes'][str(path.relative_to(run))] = sha(path)
    write(target,result)
    print('RECOVERY_LABELS',result['labels'],result['fully_labeled_left_right_overall'],flush=True)


if __name__=='__main__':
    main()
