"""Identify exactly equal legal histories with conflicting verified labels."""
import argparse
from collections import Counter,defaultdict
import hashlib
from pathlib import Path

import numpy as np

from run_sim5090_v1 import ROOT,read,sha,write

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'
REPORT = ROOT/'research/round4070_comprehensive_traversability/sim5090_v2'


def contact_timing(metadata,source_indices):
    run = ROOT/metadata['raw_run']
    with np.load(run/'synchronized_bilateral_diagnostic.npz',allow_pickle=False) as trace:
        steps,times = trace['step'],trace['physics_time_s']
    start,end = int(steps[source_indices[0]]),int(steps[source_indices[-1]])
    onset = next(s['step'] for s in read(run/'steps.json') if s['phase']=='bilateral_bounded_probe')
    contacts = read(run/'native_tensor_hand_contacts.json')
    positive = [c for c in contacts if c['normal_force_sum_n']>.05
        or np.linalg.norm(c['force_w_n'])>.05]
    probe = [c for c in positive if c['step']>=onset]
    first = min((c['step'] for c in probe),default=None)
    first_time = float(times[np.searchsorted(steps,first)]) if first is not None else None
    end_time = float(times[source_indices[-1]])
    return dict(run_id=metadata['run_id'],observation_first_step=start,observation_last_step=end,
        positive_native_force_samples_before_probe=sum(c['step']<onset for c in positive),
        positive_native_force_samples_in_history=sum(start<=c['step']<=end for c in positive),
        first_positive_native_probe_force_step=first,
        first_probe_force_minus_observation_cutoff_s=first_time-end_time if first_time is not None else None)


def audit(cohort_path=None):
    cohort = read(cohort_path) if cohort_path else None
    entries = (cohort['episodes'] if cohort else [dict(metadata_path=str(p.relative_to(ROOT)))
        for p in sorted((OUT/'paired_dataset_v1').glob('*/metadata.json'))])
    cells = defaultdict(list)
    timing = []
    for entry in entries:
        path = ROOT/entry['metadata_path']
        metadata = read(path)
        if not metadata['fully_labeled_left_right_overall']:
            continue
        if entry.get('metadata_sha256') and sha(path)!=entry['metadata_sha256']:
            raise ValueError('Frozen metadata hash changed')
        history = path.parent/'observations.npz'
        if sha(history)!=metadata['observations_sha256']:
            raise ValueError('Observation hash changed')
        with np.load(history,allow_pickle=False) as raw:
            digest = hashlib.sha256()
            values = np.where(raw['validity'],raw['observations'],0).astype(np.float32)
            for value in (values,raw['validity'],
                    raw['feature_names'],raw['feature_groups']):
                digest.update(str((value.dtype.str,value.shape)).encode())
                digest.update(value.tobytes())
            timing.append(contact_timing(metadata,raw['source_indices']))
        cells[digest.hexdigest()].append(dict(run_id=metadata['run_id'],labels=metadata['labels'],
            physical_configuration=metadata['physical_configuration_group'],split=entry.get('split')))
    count = sum(map(len,cells.values()))
    conflicts = []
    shared_splits = []
    familiar_test = []
    for tensor_hash,rows in cells.items():
        if any(len({r['labels'][target] for r in rows})>1 for target in ('left','right','overall')):
            conflicts.append(dict(history_tensor_sha256=tensor_hash,episodes=rows))
        roles = {r['split'] for r in rows if r['split'] is not None}
        if len(roles)>1:
            shared_splits.append(dict(history_tensor_sha256=tensor_hash,episodes=rows))
        if 'test' in roles and roles-{'test'}:
            familiar_test.extend(r['run_id'] for r in rows if r['split']=='test')
    bounds = {}
    for target in ('left','right','overall'):
        correct = sum(max(Counter(r['labels'][target] for r in rows).values()) for rows in cells.values())
        bounds[target] = dict(maximum_correct_at_full_coverage=correct,episodes=count,
            empirical_accuracy_ceiling=correct/count if count else None)
    return dict(schema='round4070-g.sim5090.observability.v1',episodes=count,
        distinct_model_history_tensors=len(cells),conflicting_history_cells=len(conflicts),
        episodes_in_conflicting_history_cells=sum(len(c['episodes']) for c in conflicts),
        deterministic_full_coverage_bounds=bounds,conflicts=conflicts,
        identical_history_cells_across_splits=shared_splits,
        test_episodes_with_history_seen_in_development=familiar_test,
        test_history_novelty_status='COHORT_ROLES_AUDITED' if cohort else 'NOT_YET_FROZEN',
        contact_timing=timing,
        episodes_with_recorded_native_force_in_history=sum(
            row['positive_native_force_samples_in_history']>0 for row in timing),
        episodes_with_first_native_probe_force_after_cutoff=sum(
            row['first_probe_force_minus_observation_cutoff_s'] is not None and
            row['first_probe_force_minus_observation_cutoff_s']>0 for row in timing),
        contact_timing_scope='Diagnostic rigid native contact records only; this does not '
            'measure all deformable interactions. Zero rigid-force records do not imply zero '
            'cloth or proprioceptive information. Contact truth never enters model inputs. '
            'The frozen common cutoff is retained, including its exclusion of STOP/retract samples.',
        cohort_sha256=sha(cohort_path) if cohort_path else None,source_sha256=sha(__file__),
        scope='Float32 neural histories before train-only normalization/clipping, with invalid '
            'values masked, validity masks and ordered feature contracts. Equal hashes imply '
            'equal inputs for the same view; clipping can collapse additional distinct histories. '
            'no scene, outcome, contact truth or followup input is added. Labels are not changed. '
            'Ceilings describe this empirical multiset for deterministic full-coverage decisions, '
            'not population risk or an assertion that different histories are informative. '
            'Abstention can avoid errors at reduced coverage. Equal histories across configurations '
            'are not evidence of independent proprioceptive information or bilateral benefit. '
            'Configuration-disjoint test results are not automatically novel-history results; '
            'shared input histories across roles are listed without moving or excluding episodes.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path)
    parser.add_argument('--name',required=True)
    args = parser.parse_args()
    if Path(args.name).name!=args.name:
        raise ValueError('Use a basename')
    target = OUT/(args.name+'.json')
    if target.exists():
        raise FileExistsError('Never replace an observability snapshot')
    result = audit(args.cohort)
    write(target,result)
    summary = {k:v for k,v in result.items() if k not in
        ('conflicts','contact_timing','identical_history_cells_across_splits',
         'test_episodes_with_history_seen_in_development')}
    summary['identical_history_cells_across_splits'] = len(result['identical_history_cells_across_splits'])
    summary['test_episodes_with_history_seen_in_development'] = len(result['test_episodes_with_history_seen_in_development'])
    summary.update(raw_path=str(target.relative_to(ROOT)),raw_sha256=sha(target))
    write(REPORT/'PROBE_OBSERVABILITY_ACTUAL.json',summary)
    print('PROBE_OBSERVABILITY',summary,flush=True)


if __name__=='__main__':
    main()
