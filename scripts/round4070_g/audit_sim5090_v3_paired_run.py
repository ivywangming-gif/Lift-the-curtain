"""Audit a shared bilateral probe once and both actual candidate branches."""
import argparse
import os
from pathlib import Path
import shutil

import audit_sim5090_cloth as cloth_auditor
import audit_sim5090_static_cloth as static_auditor
import audit_sim5090_v3_paired_outcome as outcome_auditor
from run_sim5090_v1 import ROOT,read,sha,write


def saved_audit(module,run,name,**kwargs):
    path = run/name
    if path.exists():
        return read(path)
    archive = run/'audit_sources'/(sha(module.__file__)+'.py')
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        shutil.copyfile(module.__file__,archive)
    result = module.audit(run,**kwargs)
    write(path,result)
    return result


def audit(run):
    from sim5090_followup import LIBRARY
    execution = read(run/'paired_execution.json')
    labels = dict(left='LABEL_UNKNOWN',right='LABEL_UNKNOWN',overall='LABEL_UNKNOWN')
    sources = {p.name:sha(p) for p in (run/'run_config.json',run/'summary.json',
        run/'synchronized_bilateral_diagnostic.npz',run/'paired_explicit_state_v1.npz',
        run/'paired_execution.json',run/'paired_contract_v1.json')}
    details = {}
    left_probe = None
    for side in ('left','right'):
        branch = run/'candidate_branches'/side
        result = execution['branches'].get(side,{})
        if not result or result.get('hard_stop') or not result.get('settle_completed'):
            details[side] = dict(status='LABEL_UNKNOWN',reason=result.get('hard_stop') or 'Branch not completed')
            continue
        if (branch/'synchronized_cloth_diagnostic.npz').exists():
            probe_path = branch/'probe_cloth_audit_v3.json'
            if not probe_path.exists() and left_probe is not None:
                shared = read(left_probe)
                if not all(sha(branch/name)==digest for name,digest in shared['source_hashes'].items()):
                    raise ValueError('Shared probe audit reuse requires byte-identical raw source files')
                os.link(left_probe,probe_path)
            probe = saved_audit(cloth_auditor,branch,probe_path.name,library_path=LIBRARY,
                terminal_reference='shared_probe_terminal_body.npz')
            if left_probe is None:
                left_probe = probe_path
            followup = saved_audit(cloth_auditor,branch,'followup_cloth_audit_v3.json',
                library_path=LIBRARY,followup=True)
            if (probe['status']!='DISCRETE_200HZ_5MM_CLEAR'
                    or followup['status']!='DISCRETE_200HZ_5MM_CLEAR'):
                details[side] = dict(status='LABEL_UNKNOWN',reason='Independent cloth geometry failed')
                continue
            if (branch/'g_wall_collision_evidence.json').exists():
                static = saved_audit(static_auditor,branch,'static_wall_cloth_audit_v1.json')
                if static['status']!='DISCRETE_200HZ_5MM_CLEAR':
                    details[side] = dict(status='LABEL_UNKNOWN',reason='Independent cloth/static-wall geometry failed')
                    continue
        outcome = saved_audit(outcome_auditor,branch,'episode_labels_paired_audit_v1.json')
        for name,digest in outcome['source_hashes'].items():
            if sha(branch/name)!=digest:
                raise ValueError('Changed branch evidence: '+name)
            sources[str((branch/name).relative_to(run))] = digest
        label_path = branch/'episode_labels_paired_audit_v1.json'
        archive = branch/'audit_sources'/(outcome['auditor_sha256']+'.py')
        if sha(archive)!=outcome['auditor_sha256']:
            raise ValueError('Candidate verifier exact bytes unavailable')
        for path in (label_path,archive):
            sources[str(path.relative_to(run))] = sha(path)
        labels[side] = outcome['labels'][side]
        details[side] = dict(status=labels[side],outcome_sha256=sha(label_path),
            failed_checks={k:v for k,v in outcome['checks'].items() if not v})
    if 'PASSABLE' in (labels['left'],labels['right']):
        labels['overall'] = 'PASSABLE'
    elif labels['left']==labels['right']=='BLOCKED':
        labels['overall'] = 'BLOCKED'
    return dict(schema='round4070-g.sim5090.v3-shared-probe-labels.v1',labels=labels,details=details,
        episode_count=1,actual_candidate_branches=len(execution['branches']),
        probe_is_genuinely_synchronous_bilateral=True,
        fully_labeled_left_right_overall=all(v!='LABEL_UNKNOWN' for v in labels.values()),
        source_hashes=sources,auditor_sha256=sha(__file__),
        scope='One actual bilateral probe, explicit-state-restored left/right action branches and independent '
            'physical outcomes. No stitching of independent probes. UNKNOWN is masked, not BLOCKED. '
            'Native internal solver/warm-start state is not serialized; each actual branch must pass all physics gates.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    target = run/'episode_labels_paired_v1.json'
    if target.exists():
        raise FileExistsError('Append-only shared-probe labels')
    archive = run/'audit_sources'/(sha(__file__)+'.py')
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        shutil.copyfile(__file__,archive)
    result = audit(run)
    write(target,result)
    print('PAIRED_LABELS',result['labels'],result['fully_labeled_left_right_overall'])


if __name__=='__main__':
    main()
