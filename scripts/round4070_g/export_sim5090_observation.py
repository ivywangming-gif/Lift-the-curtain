"""Export audited pilot histories with partial labels, never fabricate the other side."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_observation import CONTRACT,observe


def export(run,target,outcome_file='episode_labels_v3_audit.json'):
    if outcome_file not in ('episode_labels_v3_audit.json','episode_labels_v4_audit.json'):
        raise ValueError('Use an explicit supported independent outcome version')
    outcome_path = run/outcome_file
    outcome = read(outcome_path)
    archive = run/'audit_sources'/(outcome['auditor_sha256']+'.py')
    if not archive.exists() or sha(archive)!=outcome['auditor_sha256']:
        raise ValueError('Independent outcome auditor exact bytes unavailable')
    if outcome.get('independently_validated_candidate_outcome') is not True:
        raise ValueError('Only independently validated pilot candidate labels are exported here')
    for name,digest in outcome['source_hashes'].items():
        path = run/name if '/' in name or not name.endswith('.py') else run/'source_snapshot'/name
        if sha(path)!=digest:
            raise ValueError('Outcome evidence changed: '+name)
    target.mkdir(parents=True,exist_ok=False)
    with np.load(run/'synchronized_bilateral_diagnostic.npz',allow_pickle=False) as raw:
        observation = observe({k:raw[k] for k in raw.files},[r['phase'] for r in read(run/'steps.json')])
    np.savez_compressed(target/'observations.npz',**observation)
    config = read(run/'run_config.json')
    physical = read(run/'effective_scene.json')['asset']['scene_config'] if (run/'effective_scene.json').exists() else {'geometry':{'kind':'empty'}}
    physical = {k:v for k,v in physical.items() if k not in ('scene_id','physical_config_id','scope','material_fidelity','description')}
    physical['native_robot_asset_sha256'] = read(run/'summary.json')['asset_sha256']
    group = hashlib.sha256(json.dumps(physical,sort_keys=True).encode()).hexdigest()
    metadata = dict(schema='round4070-g.sim5090.partial_bilateral_pilot.v1',run_id=run.name,
        raw_run=str(run.relative_to(ROOT)),independent_outcome_sha256=sha(outcome_path),
        independent_outcome_file=outcome_file,
        physical_configuration_group=group,initial_condition_seed=config['seed'],
        labels=outcome['labels'],label_validity={k:v in ('PASSABLE','BLOCKED') for k,v in outcome['labels'].items()},
        probe_is_genuinely_synchronous_bilateral=True,opposite_candidate_executed=False,
        formal_learning_admitted=False,scope='Exploratory partial-label pilot, excluded from formal M0-M6 screening',
        observation_contract=CONTRACT,adapter_sha256=sha(Path(__file__).with_name('sim5090_observation.py')),
        frozen_e1_sha256=sha(Path(__file__).with_name('if_else_baseline.py')),
        frozen_thresholds_sha256=sha(ROOT/'configs/proprioceptive_thresholds.json'),
        observations_sha256=sha(target/'observations.npz'),sample_count=len(observation['timestamps']),
        actual_history_s=float(np.ptp(observation['timestamps'])),
        source_first_index=int(observation['source_indices'][0]),source_last_index=int(observation['source_indices'][-1]),
        independently_verified_source_hashes=outcome['source_hashes'],
        missing_groups={'imu_linear_acceleration':'sensor_missing; zero placeholder with false validity mask'},
        forbidden_inputs='No metadata, scene/material IDs, native contact truth, future actions or labels in observation tensor')
    write(target/'metadata.json',metadata)
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--outcome-file',default='episode_labels_v3_audit.json')
    args = p.parse_args()
    result = export(args.run.resolve(),args.output.resolve(),args.outcome_file)
    print(result['run_id'],result['labels'],result['sample_count'],result['actual_history_s'])


if __name__=='__main__':
    main()
