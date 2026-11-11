"""Reuse paired cloth/static/restore audits with versioned lateral-wall outcomes."""
import argparse
from pathlib import Path
import shutil

import audit_sim5090_lateral_outcome_v3 as lateral
import audit_sim5090_paired_run as parent
from run_sim5090_v1 import read,sha,write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if not (run/'lateral_wall_dr_v3.json').exists():
        raise ValueError('Use only new recorded lateral-wall runs')
    target = run/'episode_labels_paired_v1.json'
    if target.exists():
        raise FileExistsError('Never replace a prior outcome')
    archive = run/'audit_sources'
    archive.mkdir(exist_ok=True)
    for source in (__file__,parent.__file__):
        destination = archive/(sha(source)+'.py')
        if not destination.exists():
            shutil.copyfile(source,destination)
    parent.outcome_auditor = lateral
    result = parent.audit(run)
    result.update(schema='round4070-g.sim5090.lateral-shared-probe-labels.v3',
        auditor_sha256=sha(__file__),
        underlying_paired_auditor_sha256=sha(parent.__file__),
        label_contract='Unchanged frozen V3.5 left/right actions; actual positive clearance or '
            'sufficient native negative certificate restricted to the executed candidate corridor',
        scope='New lateral-wall evidence only; same observation and action, one shared probe, '
            'two actual branches. No prior label or frozen record is rewritten.')
    for p in (run/'lateral_wall_dr_v3.json',archive/(sha(parent.__file__)+'.py')):
        result['source_hashes'][str(p.relative_to(run))] = sha(p)
    write(target,result)
    print('LATERAL_PAIRED_LABELS',result['labels'],result['fully_labeled_left_right_overall'])


if __name__=='__main__':
    main()
