"""Derive per-target supervision eligibility from actual audited bilateral pilots."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from run_sim5090_v1 import ROOT,read,write,sha

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'
RETROSPECTIVE = {'followup_light_left_s1_v35','followup_board_left_s1_v35'}


def canonical_physical_group(run):
    scene = read(run/'effective_scene.json')['asset']['scene_config']
    physical = {k:scene[k] for k in ('geometry','physics','topology','sheets','wall') if k in scene}
    physical['native_robot_asset_sha256'] = read(run/'summary.json')['asset_sha256']
    return hashlib.sha256(json.dumps(physical,sort_keys=True).encode()).hexdigest()


def validate(folder):
    metadata_path = folder/'metadata.json'
    m = read(metadata_path)
    run = ROOT/m['raw_run']
    outcome_path = run/m.get('independent_outcome_file','episode_labels_v3_audit.json')
    label = read(outcome_path)
    if sha(outcome_path)!=m['independent_outcome_sha256'] or label['labels']!=m['labels']:
        raise ValueError('Changed independent candidate outcome: '+m['run_id'])
    if label.get('independently_validated_candidate_outcome') is not True:
        raise ValueError('No independently verified actual outcome')
    if sha(run/'audit_sources'/(label['auditor_sha256']+'.py'))!=label['auditor_sha256']:
        raise ValueError('Outcome auditor exact bytes unavailable')
    for name,digest in label['source_hashes'].items():
        source = run/name if '/' in name or not name.endswith('.py') else run/'source_snapshot'/name
        if sha(source)!=digest:
            raise ValueError('Changed raw evidence: '+name)
    # Early retrospective exports predate the expanded outcome hash chain.
    for audit_path in run.glob('*cloth_audit_v3.json'):
        audit = read(audit_path)
        if audit['status']!='DISCRETE_200HZ_5MM_CLEAR':
            raise ValueError('Cloth geometry is not verified')
        for name,digest in audit['source_hashes'].items():
            if sha(run/name)!=digest:
                raise ValueError('Changed cloth raw: '+name)
        if sha(ROOT/audit['auditor_archive'])!=audit['auditor_sha256']:
            raise ValueError('Cloth auditor archive changed')
    library = OUT/'native_calibration01/native_collision_library_5090.json'
    additional_physics_audits = {}
    if read(run/'run_config.json').get('zero_initial_cloth_velocity'):
        path = run/'cloth_initial_velocity_v1.json'
        initialization = read(path)
        raw_path = run/'cloth_initial_velocity_v1.npz'
        if (initialization['positions_unchanged'] is not True or initialization['maximum_node_speed_after_mps']!=0.
                or sha(raw_path)!=initialization['raw_sha256']):
            raise ValueError('Explicit cloth initial-state evidence changed or failed')
        with np.load(raw_path,allow_pickle=False) as raw:
            if np.any(raw['velocity_after']!=0.) or not np.isfinite(raw['positions']).all():
                raise ValueError('Invalid explicit cloth initial state')
        additional_physics_audits[path.name] = sha(path)
    if (run/'g_wall_collision_evidence.json').exists() and (run/'synchronized_cloth_diagnostic.npz').exists():
        path = run/'static_wall_cloth_audit_v1.json'
        audit = read(path)
        if audit['status']!='DISCRETE_200HZ_5MM_CLEAR':
            raise ValueError('Actual cloth/static-wall geometry is not verified')
        if sha(run/'audit_sources'/(audit['auditor_sha256']+'.py'))!=audit['auditor_sha256']:
            raise ValueError('Static wall/cloth auditor archive changed')
        for name,digest in audit['source_hashes'].items():
            if sha(run/name)!=digest:
                raise ValueError('Static wall/cloth raw evidence changed')
        additional_physics_audits[path.name] = sha(path)
    action = read(run/'followup_action_frozen.json')
    if sha(library)!=action['native_library_sha256']:
        raise ValueError('Native Linux geometry library changed')
    adapter = ROOT/'scripts/round4070_g/sim5090_observation.py'
    frozen_window = ROOT/'research/round4070_comprehensive_traversability/sim5090_v2/COMMON_OBSERVATION_CONTRACT_V1.json'
    if sha(adapter)!=m['adapter_sha256'] or sha(adapter)!=read(frozen_window)['adapter_sha256']:
        raise ValueError('Common deployed observation adapter changed')
    if (m['frozen_e1_sha256']!='7c264b68f74df161e3d317ed858acba0f91daef888da9c25f7600414d62fefb2'
            or sha(ROOT/'scripts/round4070_g/if_else_baseline.py')!=m['frozen_e1_sha256']
            or m['frozen_thresholds_sha256']!='7970fff8fafbf17a947585c4dfeee235a6807be88d048d3df17c329c5dd3ddf7'
            or sha(ROOT/'configs/proprioceptive_thresholds.json')!=m['frozen_thresholds_sha256']):
        raise ValueError('Frozen E1 rule or thresholds changed')
    if sha(folder/'observations.npz')!=m['observations_sha256']:
        raise ValueError('Deployed observation tensor changed')
    with np.load(folder/'observations.npz',allow_pickle=False) as a:
        x,t,mask = a['observations'],a['timestamps'],a['validity']
        if (x.shape!=mask.shape or len(x)!=len(t) or len(t)<4 or not np.isfinite(x).all()
                or np.ptp(t)>2.+1e-9 or not np.allclose(np.diff(t),.005,rtol=0,atol=1e-7)
                or not {'left','right','body'}<=set(a['feature_groups'])):
            raise ValueError('Bilateral causal history/clock/mask contract failed')
    target_mask = {k:v in ('PASSABLE','BLOCKED') for k,v in label['labels'].items()}
    return dict(run_id=m['run_id'],physical_configuration_group=canonical_physical_group(run),
        physical_group_contract='SIM5090_PHYSICAL_FIELDS_ONLY_V1',
        original_export_physical_group=m['physical_configuration_group'],
        initial_condition_seed=m['initial_condition_seed'],labels=label['labels'],supervision_mask=target_mask,
        candidate_supervision_eligible=target_mask['left'] or target_mask['right'],
        overall_supervision_eligible=target_mask['overall'],
        fully_labeled_left_right_overall=all(target_mask.values()),
        prospective_common_window=m['run_id'] not in RETROSPECTIVE,
        split='UNASSIGNED_REQUIRES_CONFIGURATION_GROUP_COHORT',
        metadata_path=str(metadata_path.relative_to(ROOT)),metadata_sha256=sha(metadata_path),
        additional_physics_audits=additional_physics_audits,
        immutable_pilot_record_retained=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',default='candidate_supervision_index01')
    args = p.parse_args()
    if Path(args.name).name!=args.name:
        raise ValueError('Use a basename')
    target = OUT/(args.name+'.json')
    report = ROOT/'research/round4070_comprehensive_traversability/sim5090_v2'/(args.name.upper()+'.json')
    if target.exists() or report.exists():
        raise FileExistsError('Do not overwrite an eligibility index version')
    episodes = [validate(p.parent) for p in sorted((OUT/'dataset_pilots_v1').glob('*/metadata.json'))]
    counts = Counter(v for e in episodes for k,v in e['labels'].items() if k in ('left','right') and e['supervision_mask'][k])
    result = dict(schema='round4070-g.sim5090.candidate-supervision.v1',episodes=episodes,
        eligible_bilateral_episodes_with_candidate_label=len(episodes),candidate_label_counts=dict(counts),
        prospective_common_window_episodes=sum(e['prospective_common_window'] for e in episodes),
        independent_physical_configurations=len({e['physical_configuration_group'] for e in episodes}),
        fully_labeled_left_right_overall=sum(e['fully_labeled_left_right_overall'] for e in episodes),
        overall_label_counts=dict(Counter(e['labels']['overall'] for e in episodes if e['overall_supervision_eligible'])),
        train_configurations=0,test_configurations=0,screening_cohort_ready=False,
        scope='Technical per-target supervision eligibility, not administrative approval. Each record has genuine '
            'synchronous left/right/body history and an executed selected-side outcome; UNKNOWN targets are masked. '
            'Retrospective interface diagnostics are separate from prospective evaluation. Physical configuration '
            'groups stay intact; no method ranking or OOD claim from this small cohort.',
        indexer_sha256=sha(__file__))
    write(target,result)
    write(report,dict(result,raw_index_path=str(target.relative_to(ROOT)),raw_index_sha256=sha(target)))
    print({k:result[k] for k in ('eligible_bilateral_episodes_with_candidate_label','candidate_label_counts',
        'prospective_common_window_episodes','independent_physical_configurations','fully_labeled_left_right_overall')})


if __name__=='__main__':
    main()
