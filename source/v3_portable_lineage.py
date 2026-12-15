"""Verify the pinned Windows export and publish an append-only merged snapshot."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import v3_features as features
import v3_physics as physics

ROOT = features.ROOT
COMMIT = '43dd63a2c933c5df799ec8747ac77907427e79ad'
PUB = 'reports/release/v3/'


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def git_file(path):
    return subprocess.check_output(['git', 'show', f'{COMMIT}:{path}'], cwd=ROOT)


def checked(path, record):
    local = ROOT / path
    require(local.stat().st_size == record['bytes'] and features.sha(local) == record['sha256'], path)
    return local


def publish(live_path, destination, csv_output=None, canonical_output=None):
    pinned = {name: git_file(PUB + name + '.json') for name in ('downloads', 'manifest')}
    downloads = json.loads(pinned['downloads'])
    windows = json.loads(pinned['manifest'])
    entries = {}
    for name, download in downloads.items():
        checked(download['path'], download)
        pointer = git_file(download['path']).decode().splitlines()
        require(f"oid sha256:{download['sha256']}" in pointer and
                f"size {download['bytes']}" in pointer, f'LFS pointer {name}')
        name_index = name + '.files'
        pinned[name_index] = git_file(PUB + name_index + '.json')
        index = json.loads(pinned[name_index])
        require(not set(entries).intersection(index), f'duplicate archive member {name}')
        entries.update(index)
        with ZipFile(ROOT / download['path']) as archive:
            require(sorted(archive.namelist()) == sorted(index), f'archive index {name}')

    live = features.read(live_path)
    require(not any(row.get('audit_error') for row in live['attempts']), 'Live audit contains errors')
    rows = {row['id']: row for row in live['attempts']}
    require(len(rows) == len(live['attempts']), 'Duplicate live episode ID')
    require(set(live['eligible']) == {key for key, row in rows.items() if row['usable']}, 'Live eligibility mismatch')
    windows_rows = {row['id']: row for row in windows['attempts']}
    observations = set()

    def verify_file(path, original=None):
        key = Path(path).relative_to(ROOT).as_posix() if Path(path).is_absolute() else Path(path).as_posix()
        entry = entries[key]
        if original is not None:
            require(entry['original_sha256'] == original, f'original hash {key}')
        return checked(key, entry), entry

    for key in live['eligible']:
        row = rows[key]
        raw = ROOT / row['raw']
        history = row['history']
        registered = features.read(raw.parent / 'registration.json')
        require(row['exit'] == 0 and
                features.sha(raw.parent / 'protocol.json') ==
                registered['files']['standing_protocol'] == row['protocol_hash'], f'Native protocol {key}')
        for value in (history, history['source_legal_index']):
            path, digest = (value['path'], value['sha256']) if 'path' in value else (
                value['observations_path'], value['observations_sha256'])
            require(features.sha(ROOT / path) == digest, f'Native observations {key}')
        require(history['observations_sha256'] not in observations, f'Duplicate live observations {key}')
        observations.add(history['observations_sha256'])

    def validate_run(row):
        raw = ROOT / row['raw']
        registration = features.read(verify_file(raw.parent / 'registration.json')[0])
        protocol, lineage = verify_file(raw.parent / 'protocol.json', registration['files']['standing_protocol'])
        require(row['protocol_hash'] == lineage['original_sha256'], f'Manifest protocol {raw}')
        execution = features.read(verify_file(raw / 'run_config.json')[0])
        for field, digest in registration['files'].items():
            if field == 'rgbd_config':
                path = raw.parent / 'camera.json'
            else:
                path = ROOT / execution[field]
            file, _ = verify_file(path, digest)
            if field in ('standing_protocol', 'scene_config'):
                require(file.parent == raw.parent, f'Unexpected run input {file}')
        for field in ('physics_dt', 'seed', 'robot_mass_scale', 'solver_position_iterations',
                      'solver_velocity_iterations', 'upper_target_rate', 'upper_residual_bound'):
            command = registration['command']
            flag = '--' + field.replace('_', '-')
            require(float(command[command.index(flag) + 1]) == execution[field], f'Execution field {field}: {raw}')
        scene = features.read(verify_file(raw.parent / 'scene.json')[0])
        effective = features.read(verify_file(raw / 'effective_scene.json')[0])
        require(scene['scene_config'] == effective['asset']['scene_config']
                and scene['physical_config_id'] == row['physical_id'], f'Effective scene {raw}')
        require(registration['row']['family'] == row['family'] and registration['row']['split'] == row['split'],
                f'Family and split {raw}')
        native = features.read(verify_file(raw / 'summary.json')[0])
        result = features.read(verify_file(raw / 'ordinary_skill_result.json')[0])
        require(row['exit'] == 0 and native['status'] == 'COMPLETED' and
                native['actual_updates'] == 0 and not native['failures'] and result['phase'] == 'complete'
                and not any(result[k] for k in ('failures', 'technical_error', 'physical_error')), f'Native outcome {raw}')
        policy = features.read(protocol)
        require(policy['recovery_governor'] == 'COUPLED_V3' and policy['r2m_execution_mode'] == row['mode']
                and not policy.get('core_online_controller'), f'Control protocol {raw}')
        verify_file(raw / 'asset_evidence.json')
        return raw, registration, result, lineage

    outcomes = []
    with TemporaryDirectory(prefix='v3-windows-recheck-') as temporary:
        old_features, old_physics = features.OUT, physics.OUT
        features.OUT = physics.OUT = Path(temporary)
        try:
            for episode in windows['eligible']:
                row = windows_rows[episode]
                audit = dict(episode_id=episode, family=row['family'], split=row['split'],
                             physical_config_id=row['physical_id'], label=row['reference'],
                             windows_original_protocol_sha256=row['protocol_hash'],
                             portable_protocol_sha256=None, observation_sha256=None,
                             label_source=row['label_source'], status='PENDING', detail='')
                try:
                    raw, registered, _, lineage = validate_run(row)
                    audit['portable_protocol_sha256'] = lineage['sha256']
                    history = row['history']
                    path, entry = verify_file(history['observations_path'], history['observations_sha256'])
                    index, _ = verify_file(history['source_legal_index']['path'])
                    require(features.sha(index) == history['source_legal_index']['sha256'], f'Legal index {episode}')
                    audit['observation_sha256'] = entry['sha256']
                    for chunk in features.read(index)['chunks']:
                        verify_file(chunk['path'], chunk['sha256'])
                    replay = features.replay(episode)
                    with np.load(path, allow_pickle=False) as archived, np.load(replay['history']['observations_path'], allow_pickle=False) as regenerated:
                        require(set(archived.files) == set(regenerated.files), 'Feature schema')
                        for column in archived.files:
                            if archived[column].dtype.kind == 'f':
                                np.testing.assert_allclose(archived[column], regenerated[column], atol=3e-6, rtol=0)
                            else:
                                np.testing.assert_array_equal(archived[column], regenerated[column])
                    geometry_index = raw / 'geometry_audit_states/index.json'
                    verify_file(geometry_index)
                    for chunk in features.read(geometry_index)['chunks']:
                        verify_file(geometry_index.parent / Path(chunk['path']).name, chunk['sha256'])
                    verify_file(raw / 'scene.usd', row['interaction']['barrier']['scene_usd_sha256'])
                    measured = physics.interaction(episode)
                    require(measured['interaction_ok'] and replay['advance_recovered'], 'Interaction/recovery')
                    np.testing.assert_allclose(measured['hand_local_dx_mm'], row['interaction']['hand_local_dx_mm'], atol=.001, rtol=0)
                    if row['reference'] == 'B':
                        require(measured['barrier']['sealed'] and measured['independent_rigid_evidence'], 'Independent rigid seal')
                    else:
                        ref = windows_rows[Path(row['proof']['source']).parent.name]
                        ref_raw, ref_reg, ref_result, _ = validate_run(ref)
                        verify_file(ref_raw / 'ordinary_skill_result.json', row['proof']['result_sha256'])
                        verify_file(ref_raw / 'scene.usd')
                        feedback = features.read(verify_file(ref_raw / 'feedback_navigation.json')[0])
                        require(ref['mode'] == 'A1-Passage' and ref['physical_id'] == row['physical_id']
                                and registered['files']['initial_pose'] == ref_reg['files']['initial_pose']
                                and not physics.barrier(ref_raw)['exists'], 'Matched passage reference')
                        require(features.read(raw / 'asset_evidence.json') ==
                                features.read(ref_raw / 'asset_evidence.json'), 'Matched robot assets')
                        require(ref_result['acceptance']['passage'] and not feedback['sidewall_contacts']
                                and feedback['stop_window_records'][-1]['settled']
                                and any(r['full_body'] and r['inside_original_width'] and r['native_all_body_min_x'] > .8
                                        for r in ref_result['full_body_passage_records']), 'Independent full passage')
                    if episode in rows and rows[episode]['usable']:
                        require(rows[episode]['history']['observations_sha256'] == entry['sha256']
                                and all(rows[episode][k] == row[k] for k in ('reference', 'family', 'physical_id', 'split')),
                                'Conflicting duplicate episode')
                        audit['status'] = 'DUPLICATE_EPISODE'
                    else:
                        require(entry['sha256'] not in observations, 'Duplicate observation under a different ID')
                        observations.add(entry['sha256'])
                        audit['status'] = 'VERIFIED_PORTABLE_LINEAGE'
                        rows[episode] = dict(row, portable_lineage=dict(commit=COMMIT,
                            windows_original_protocol_sha256=lineage['original_sha256'],
                            portable_protocol_sha256=lineage['sha256'], status=audit['status']))
                except (AssertionError, KeyError, ValueError, OSError) as error:
                    audit['detail'] = str(error) or type(error).__name__
                outcomes.append(audit)
        finally:
            features.OUT, physics.OUT = old_features, old_physics

    result = sorted((row for row in rows.values() if row['usable']), key=lambda row: row['id'])
    families = {}
    configs = {}
    for row in result:
        require(families.setdefault(row['family'], row['split']) == row['split'], f"Family split {row['id']}")
        require(configs.setdefault(row['physical_id'], row['split']) == row['split'], f"Physical configuration split {row['id']}")
    destination.mkdir(parents=True, exist_ok=False)
    csv_path = Path(csv_output) if csv_output else destination / 'WINDOWS_PROTOCOL_LINEAGE_RECOVERY.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('x', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(outcomes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(outcomes)
    summary = dict(eligible=len(result), labels=dict(Counter(row['reference'] for row in result)),
                   families=len(families), windows=dict(Counter(row['status'] for row in outcomes)))
    snapshot = dict(schema='COUPLED_V3_CANONICAL_PORTABLE_LINEAGE_V1',
                    canonical_version='COUPLED_V3_SUPERVISION_CANONICAL_PORTABLE_V1',
                    formal=False, summary=summary,
                    windows_commit=COMMIT, windows_downloads=downloads,
                    pinned_git_file_sha256={k: hashlib.sha256(v).hexdigest() for k, v in pinned.items()},
                    exporter_sha256=hashlib.sha256(git_file('scripts/round4070_g/v3_export.py')).hexdigest(),
                    live_manifest=str(live_path), live_manifest_sha256=features.sha(live_path),
                    attempts=list(rows.values()), eligible=[row['id'] for row in result])
    features.write(destination / 'manifest.json', snapshot)
    if canonical_output:
        canonical_path = Path(canonical_output)
        canonical_path.parent.mkdir(parents=True, exist_ok=True)
        with canonical_path.open('x', encoding='utf-8') as handle:
            json.dump(snapshot, handle, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
            handle.write('\n')
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('live_manifest', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--csv-output', type=Path)
    parser.add_argument('--canonical-output', type=Path)
    args = parser.parse_args()
    publish(args.live_manifest, args.destination, args.csv_output, args.canonical_output)
