"""Index completed, independently supervised coverage17 runs without changing raw.

The physical split comes only from the pre-execution increment. This read-only
data checkpoint neither trains a model nor inspects test predictions.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from run_sim5090_v1 import ROOT, read, sha, write

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
FOLDER = OUT/'continuations/v4_17_coverage_predictive_memory'
DATA = OUT/'natural_coverage_dataset_v1'


def verified_hashes(folder, values):
    for name, digest in values.items():
        if sha(folder/name) != digest:
            raise ValueError('Recorded evidence changed: '+str(folder/name))


def registered_config(configs, job, row):
    """Keep Scene-ID aliases separate while grouping identical real physics.

    BASIC_CLOTH and WALL_NOWALL deliberately share a physical group. A group
    is a split key, not a unique execution/configuration ID.
    """
    config = configs[job['physical_config_id']]
    if (row['physical_configuration_group_sha256'] != config['physical_configuration_group_sha256']
            or job['physical_configuration_group_sha256'] != config['physical_configuration_group_sha256']
            or job['scene_id'] != config['scene_id']):
        raise ValueError('Executed job/group differs from registered physical configuration')
    return config


def build():
    budget_path = FOLDER/'budget_registration_v1.json'
    budget, state = read(budget_path), read(FOLDER/'state.json')
    configs = {row['physical_config_id']: row for row in budget['physical_configs']}
    if len(configs) != len(budget['physical_configs']):
        raise ValueError('Duplicate execution configuration ID')
    physical_roles = {}
    for config in configs.values():
        group, role = config['physical_configuration_group_sha256'], config['frozen_split']
        if group in physical_roles and physical_roles[group] != role:
            raise ValueError('Registered identical physics crosses a split')
        physical_roles[group] = role
    accepted, excluded, auxiliary = [], [], []
    for job in state.get('completed', []):
        child_path = ROOT/job['child_state'] if job.get('child_state') else None
        if child_path is None or not child_path.exists():
            excluded.append(dict(physical_config_id=job['physical_config_id'], seed=job['seed'],
                reason='NO_COMPLETE_INDEPENDENT_CANDIDATE_PAIR', main_status=job['main_status']))
            continue
        child = read(child_path)
        supplement = child_path.parent.with_name(child_path.parent.name+'_wall_certificates')/'state.json'
        merged = {r['source_run']: r for r in child.get('cohort', [])}
        if supplement.exists():
            merged.update({r['source_run']:r for r in read(supplement)['cohort']})
        cohort = list(merged.values())
        if not cohort:
            excluded.append(dict(scene_id=job['scene_id'],physical_config_id=job['physical_config_id'],seed=job['seed'],
                reason='NO_ADMISSIBLE_CANDIDATE_ROW',actual_child_status=child.get('status'),
                child_state=job['child_state']))
        for row in cohort:
            # Unlabeled Train prefixes can support dynamics targets, but only
            # after independent prefix physics and byte-integrity checks. They
            # never count as complete supervised episodes or negative labels.
            if not row.get('outcome_supervision_eligible'):
                try:
                    config=registered_config(configs,job,row)
                    run=ROOT/row['source_run'];history=ROOT/row['diagnostic_history']
                    prefix_folder=OUT/'natural_prefix_audits'/run.name
                    prefix_path=prefix_folder/'prefix_cloth_audit.json'
                    prefix=read(prefix_path)
                    native=read(run/'native_physics_parameter_readback.json')
                    summary=read(run/'summary.json');metadata=read(history/'metadata.json')
                    if (config['frozen_split']!='train' or prefix['status']!='DISCRETE_200HZ_5MM_CLEAR'
                            or summary.get('hard_stop') or summary['status']!='V4_MOTION_DIAGNOSTIC_PASS'
                            or native['status']!='NATIVE_PHYSX_PARAMETERS_MATCH'
                            or native['source_config_sha256']!=config['config_sha256']
                            or sha(ROOT/config['config_path'])!=config['config_sha256']
                            or not metadata['future_and_forbidden_truth_invariance_checked']
                            or sha(history/'observations.npz')!=metadata['observations_sha256']):
                        raise ValueError('Unlabeled prefix failed independent Train-only admission')
                    verified_hashes(prefix_folder,prefix['source_hashes'])
                    auxiliary.append(dict(run_id=run.name,scene_id=config['scene_id'],group=row['physical_configuration_group_sha256'],
                        matched_family_id=config['matched_family_id'],split='train',
                        observations_path=str((history/'observations.npz').relative_to(ROOT)),
                        observations_sha256=sha(history/'observations.npz'),metadata_sha256=sha(history/'metadata.json'),
                        prefix_audit_sha256=sha(prefix_path),label_use='NONE: dynamics targets only; UNKNOWN is not BLOCKED',
                        contributes_to_supervised_episode_count=False))
                except (KeyError,FileNotFoundError,ValueError):
                    pass
            if not row.get('outcome_supervision_eligible'):
                excluded.append(dict(source_run=row['source_run'], labels=row['labels'],
                    reason='UNKNOWN_OR_FAILED_INDEPENDENT_PAIR'))
                continue
            try:
                group = row['physical_configuration_group_sha256']
                config = registered_config(configs,job,row)
                if sha(ROOT/config['config_path']) != config['config_sha256']:
                    raise ValueError('Registered physical config bytes changed')
                run = ROOT/row['source_run']
                summary = read(run/'summary.json')
                if summary.get('hard_stop') or summary['status'] != 'V4_MOTION_DIAGNOSTIC_PASS':
                    raise ValueError('Main motion failed')
                native = read(run/'native_physics_parameter_readback.json')
                if native['status'] != 'NATIVE_PHYSX_PARAMETERS_MATCH' or native['source_config_sha256'] != config['config_sha256']:
                    raise ValueError('No matching actual Native physical parameter readback')
                prefix_folder = OUT/'natural_prefix_audits'/run.name
                prefix_path = prefix_folder/'prefix_cloth_audit.json'
                if not prefix_path.exists() and row.get('prefix_physics_status') == 'NO_DEFORMABLE_SURFACE':
                    if native.get('geometry_kind') not in ('rigid_board', 'empty') or native.get('surfaces'):
                        raise ValueError('No typed proof of nondeformable control')
                    if (run/'synchronized_cloth_diagnostic.npz').exists():
                        raise ValueError('Unexpected cloth history in nondeformable control')
                    prefix_path=prefix_folder/'prefix_native_control_audit_v1.json'
                    result=dict(status='NO_DEFORMABLE_SURFACE',
                        source_hashes={n:sha(run/n) for n in ('summary.json','native_physics_parameter_readback.json','g1_safety_scene.usd')},
                        scope='Typed Native construction readback; independent candidate rigid-contact and full-body audits still required.')
                    if not prefix_path.exists():write(prefix_path,result)
                    prefix=read(prefix_path)
                    verified_hashes(run,prefix['source_hashes'])
                else:
                    prefix = read(prefix_path)
                    verified_hashes(prefix_folder, prefix['source_hashes'])
                if prefix['status'] not in ('DISCRETE_200HZ_5MM_CLEAR', 'NO_DEFORMABLE_SURFACE'):
                    raise ValueError('Independent recorded prefix physics not verified')
                branch_audits = {}
                if set(row['actual_candidate_branches']) != {'left', 'right'}:
                    raise ValueError('Both independent candidate branches are required')
                for side, relative in row['actual_candidate_branches'].items():
                    branch = ROOT/relative
                    audit_path = branch/'candidate_outcome_audit.json'
                    audit = read(audit_path)
                    verified_hashes(branch, audit['source_sha256'])
                    if not all(audit['checks'].values()):
                        raise ValueError('Candidate physical check failed')
                    label = audit['status']
                    certificate = row.get('new_certificates', {}).get(side)
                    if certificate:
                        cert = read(ROOT/certificate)
                        verified_hashes(branch, cert['source_sha256'])
                        if cert['original_audit_sha256'] != sha(audit_path) or not all(cert['checks'].values()):
                            raise ValueError('Supplemental wall certificate no longer matches')
                        label = cert['status']
                    if label != row['labels'][side] or label not in ('PASSABLE', 'BLOCKED'):
                        raise ValueError('No complete side outcome provenance')
                    branch_audits[side] = dict(path=str(audit_path.relative_to(ROOT)), sha256=sha(audit_path),
                        supplemental_certificate=certificate)
                history = ROOT/row['diagnostic_history']
                metadata = read(history/'metadata.json')
                if (metadata.get('future_and_forbidden_truth_invariance_checked') is not True
                        or sha(history/'observations.npz') != metadata['observations_sha256']):
                    raise ValueError('Causal observation export integrity check failed')
                expected_overall = ('PASSABLE' if 'PASSABLE' in
                    (row['labels']['left'], row['labels']['right']) else 'BLOCKED')
                if row['labels']['overall'] != expected_overall:
                    raise ValueError('Overall label disagrees with independently verified sides')
                accepted.append(dict(run_id=run.name, scene_id=config['scene_id'],
                    group=group, physical_config_id=config['physical_config_id'], seed=job['seed'],
                    split=config['frozen_split'], matched_family_id=config['matched_family_id'], labels=row['labels'], observations_path=str((history/'observations.npz').relative_to(ROOT)),
                    observations_sha256=sha(history/'observations.npz'), metadata_path=str((history/'metadata.json').relative_to(ROOT)),
                    metadata_sha256=sha(history/'metadata.json'), sample_count=metadata['sample_count'],
                    first_decision_exclusive_cutoff=True, independent_side_audits=branch_audits,
                    main_summary_sha256=sha(run/'summary.json'), native_parameter_readback_sha256=sha(run/'native_physics_parameter_readback.json'),
                    prefix_physics_audit_sha256=sha(prefix_path)))
            except (ValueError, KeyError, FileNotFoundError) as exc:
                excluded.append(dict(source_run=row['source_run'], reason=str(exc), status='DATA_ADMISSION_FAILED'))
    if len({row['run_id'] for row in accepted}) != len(accepted):
        raise ValueError('Duplicate episode')
    roles = {}
    families = {}
    for row in accepted:
        if row['group'] in roles and roles[row['group']] != row['split']:
            raise ValueError('Physical group crossed a split')
        roles[row['group']] = row['split']
        if row['matched_family_id'] in families and families[row['matched_family_id']] != row['split']:
            raise ValueError('Matched/mirror family crossed a split')
        families[row['matched_family_id']] = row['split']
    manifest = dict(schema='SIM5090_NATURAL_COVERAGE_SUPERVISED_COHORT_V1',
        execution_budget_sha256=sha(budget_path), episodes=accepted, excluded=excluded,
        indexer_sha256=sha(__file__), auxiliary_train_histories=auxiliary,
        episode_count=len(accepted), independent_physical_configurations=len(roles),
        labels=dict(Counter(row['labels']['overall'] for row in accepted)),
        split_episode_counts=dict(Counter(row['split'] for row in accepted)),
        split_configuration_counts=dict(Counter(roles.values())),
        test_predictions_inspected=False, models_trained=0,
        collection_finished=state['status']=='COVERAGE_STAGE1_RETURNED_RESEARCH_NOT_COMPLETE',
        scope='Coverage17 configurations only; mirrored and matched draw families keep the same split. Frozen assignment precedes outcomes. Actual independent side labels and sampled physical checks required. No model or threshold selection; no claim of final confirmation or statistical sufficiency.')
    packed = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)+'\n'
    digest = hashlib.sha256(packed.encode()).hexdigest()
    destination = DATA/'cohorts'/(digest+'.json')
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(packed)
    write(DATA/'state.json', dict(schema='SIM5090_NATURAL_COVERAGE_DATA_CHECKPOINT_V1',
        time_utc=datetime.now(timezone.utc).isoformat(), cohort=str(destination.relative_to(ROOT)),
        cohort_sha256=digest, eligible_episodes=len(accepted), physical_configurations=len(roles),
        labels=manifest['labels'], split_episode_counts=manifest['split_episode_counts'],
        independently_verified_unlabeled_train_histories=len(auxiliary),
        collection_finished=manifest['collection_finished'], research_complete=False))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    marker = None
    while True:
        source = FOLDER/'state.json'
        state = read(source)
        signature = len(state.get('completed', [])), state['status']
        if signature != marker:
            result = build()
            print('ACTUAL_COVERAGE_DATA', result['episode_count'], result['labels'], flush=True)
            marker = signature
        if not args.watch or state['status']=='COVERAGE_STAGE1_RETURNED_RESEARCH_NOT_COMPLETE':
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
