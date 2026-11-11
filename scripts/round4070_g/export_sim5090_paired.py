"""Export one causal bilateral history with independently verified branch labels."""
import argparse
from pathlib import Path

import numpy as np

from admit_sim5090_candidates import canonical_physical_group
from run_sim5090_v1 import ROOT, read, sha, write
from sim5090_observation import CONTRACT, observe


def validate(run):
    path = run/'episode_labels_paired_v1.json'
    outcome = read(path)
    if sha(run/'audit_sources'/(outcome['auditor_sha256']+'.py')) != outcome['auditor_sha256']:
        raise ValueError('Shared outcome auditor archive changed')
    sources = dict(outcome['source_hashes'])
    for side in ('left', 'right'):
        branch = run/'candidate_branches'/side
        if outcome['labels'][side] not in ('PASSABLE', 'BLOCKED'):
            continue
        label_path = branch/'episode_labels_paired_audit_v1.json'
        label = read(label_path)
        if not label['independently_validated_candidate_outcome']:
            raise ValueError('Candidate outcome is not independently verified')
        for audit_path in branch.glob('*cloth_audit_v*.json'):
            audit = read(audit_path)
            if audit['status'] != 'DISCRETE_200HZ_5MM_CLEAR':
                raise ValueError('Cloth geometry is not verified')
            for name, digest in audit['source_hashes'].items():
                sources[str((branch/name).relative_to(run))] = digest
            archive = (ROOT/audit['auditor_archive'] if 'auditor_archive' in audit else
                branch/'audit_sources'/(audit['auditor_sha256']+'.py'))
            if sha(archive) != audit['auditor_sha256']:
                raise ValueError('Cloth auditor archive changed')
        action = read(branch/'followup_action_frozen.json')
        library = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
        if sha(library) != action['native_library_sha256']:
            raise ValueError('Native collision library changed')
    if read(run/'run_config.json').get('zero_initial_cloth_velocity'):
        initialization = read(run/'cloth_initial_velocity_v1.json')
        raw_path = run/'cloth_initial_velocity_v1.npz'
        if (not initialization['positions_unchanged'] or initialization['maximum_node_speed_after_mps'] != 0.
                or sha(raw_path) != initialization['raw_sha256']):
            raise ValueError('Explicit initial cloth state failed')
        for p in (raw_path, run/'cloth_initial_velocity_v1.json'):
            sources[p.name] = sha(p)
    for name, digest in sources.items():
        if sha(run/name) != digest:
            raise ValueError('Changed independent evidence: '+name)
    adapter = Path(__file__).with_name('sim5090_observation.py')
    contract = ROOT/'research/round4070_comprehensive_traversability/sim5090_v2/COMMON_OBSERVATION_CONTRACT_V1.json'
    if sha(adapter) != read(contract)['adapter_sha256']:
        raise ValueError('Frozen common observation adapter changed')
    if sha(Path(__file__).with_name('if_else_baseline.py')) != '7c264b68f74df161e3d317ed858acba0f91daef888da9c25f7600414d62fefb2':
        raise ValueError('Frozen E1 changed')
    if sha(ROOT/'configs/proprioceptive_thresholds.json') != '7970fff8fafbf17a947585c4dfeee235a6807be88d048d3df17c329c5dd3ddf7':
        raise ValueError('Frozen E1 thresholds changed')
    return outcome, sources


def export(run, target):
    outcome, sources = validate(run)
    if not any(v in ('PASSABLE', 'BLOCKED') for v in outcome['labels'].values()):
        raise ValueError('No independently verified target')
    with np.load(run/'synchronized_bilateral_diagnostic.npz', allow_pickle=False) as raw:
        observation = observe({k:raw[k] for k in raw.files}, [s['phase'] for s in read(run/'steps.json')])
    target.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(target/'observations.npz', **observation)
    metadata = dict(schema='round4070-g.sim5090.shared-probe-supervision.v1', run_id=run.name,
        raw_run=str(run.relative_to(ROOT)), episode_count=1,
        labels=outcome['labels'], label_validity={k:v in ('PASSABLE','BLOCKED') for k,v in outcome['labels'].items()},
        fully_labeled_left_right_overall=outcome['fully_labeled_left_right_overall'],
        physical_configuration_group=canonical_physical_group(run),
        physical_group_contract='SIM5090_PHYSICAL_FIELDS_ONLY_V1',
        initial_condition_seed=read(run/'run_config.json')['seed'],
        probe_is_genuinely_synchronous_bilateral=True, actual_candidate_branches=outcome['actual_candidate_branches'],
        observation_contract=CONTRACT, adapter_sha256=sha(Path(__file__).with_name('sim5090_observation.py')),
        independent_outcome_sha256=sha(run/'episode_labels_paired_v1.json'),
        exporter_sha256=sha(__file__), observations_sha256=sha(target/'observations.npz'),
        sample_count=len(observation['timestamps']), actual_history_s=float(np.ptp(observation['timestamps'])),
        source_first_index=int(observation['source_indices'][0]), source_last_index=int(observation['source_indices'][-1]),
        independently_verified_source_hashes=sources,
        split='UNASSIGNED_REQUIRES_CONFIGURATION_GROUP_COHORT',
        scope='Technical supervised episode; one actual bilateral probe and actual candidate outcomes. '
            'Unknown targets are masked. Solver warm starts are not serialized. No formal statistical sufficiency implied.')
    write(target/'metadata.json', metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = export(args.run.resolve(), args.output.resolve())
    print('PAIRED_EXPORT', result['run_id'], result['labels'], result['sample_count'])


if __name__ == '__main__':
    main()
