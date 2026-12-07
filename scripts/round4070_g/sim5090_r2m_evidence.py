"""Content-addressed, versioned offline evidence audits. Never runs Kit.

Old software-error records are retained verbatim. Only independently audited
P/B records enter the cohort; an audit exception is never a physical label.
"""
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path

REVISION = 'R2M_FINAL_EVIDENCE_REPAIR_V1'


def fingerprint(item):
    from run_sim5090_expa_r5 import ROOT, sha, queue
    run = Path(item['run'])
    # Index bytes contain each immutable chunk hash, subsequently verified by
    # load_chunks. Include every other file consulted by the reference audit.
    files = [p for p in run.glob('*.json') if p.name != 'r2m_evidence_cache.json']
    files += [p for p in run.glob('*.npz')]
    files += list(run.glob('*200hz/index.json'))
    files += list(run.glob('*.usd'))
    files += [Path(item[k]) for k in ('protocol', 'scene_config')]
    config = json.loads((run/'run_config.json').read_text())
    if config.get('foundation_bank'):
        bank=Path(config['foundation_bank']);files.append(bank)
        files.append(Path(json.loads(bank.read_text())['urdf']))
    files.append(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
    sources = [ROOT/'scripts/round4070_g'/name for name in (
        'sim5090_r2m_evidence.py', 'run_sim5090_expa_r5.py',
        'sim5090_core_v4_dataset.py', 'sim5090_core_dataset.py',
        'sim5090_falcon_foundation.py', 'report_sim5090_experiment_a.py',
        'audit_sim5090_expa_hidden_geometry.py', 'audit_sim5090_expa_face_proximity.py')]
    sources.append(ROOT/'lift_curtain/control/falcon_contract.py')
    identity = dict(revision=REVISION, episode_id=item['id'],
        inputs={str(p): sha(p) for p in sorted(set(files)) if p.exists()},
        audit_sources={str(p): sha(p) for p in sources},
        environment=dict(python=sys.version, executable=sys.executable,
                         platform=platform.platform(), pythonpath=os.environ.get('PYTHONPATH'),
                         native_library_path=os.environ.get('LD_LIBRARY_PATH')))
    return queue.digest(identity), identity


def cached_audit(item):
    from run_sim5090_expa_r5 import D, read, immutable, audit, queue
    key, identity = fingerprint(item)
    destination = D/'evidence_revisions'/REVISION
    entry = destination/'records'/f'{item["id"]}_{key}.json'
    if entry.exists():
        return read(entry)['evidence']
    try:
        evidence = audit(item, destination/'histories')
        status = 'VALID_AUDIT_COMPLETE' if evidence.get('label', -1) >= 0 else 'AUDIT_COMPLETE_NO_SUPERVISION'
        raw=read(Path(item['run'])/'ordinary_skill_result.json')
        if raw.get('physical_error') or raw.get('failures'):status='PHYSICALLY_INVALID'
        elif raw.get('technical_error'):status='TECHNICAL_EXECUTION_INVALID'
    except (FileNotFoundError, EOFError) as exc:
        evidence = dict(id=item['id'], label=-1, reason='DATA_INCOMPLETE', error=f'{type(exc).__name__}: {exc}')
        status = 'DATA_INCOMPLETE'
    except Exception as exc:
        evidence = dict(id=item['id'], label=-1, reason='EVIDENCE_AUDIT_ERROR', error=f'{type(exc).__name__}: {exc}')
        status = 'SOFTWARE_EXECUTION_ERROR'
    evidence['audit_cache'] = dict(revision=REVISION, key=key, record=str(entry), status=status)
    immutable(entry, dict(utc=queue.now(), identity=identity, status=status, evidence=evidence))
    return evidence


def repair_cached_errors():
    from run_sim5090_expa_r5 import D, ROOT, read, write, immutable, sha, catalog, cohort, queue
    original = D/'REFERENCE_EVIDENCE.json'
    destination = D/'evidence_revisions'/REVISION
    destination.mkdir(parents=True, exist_ok=True)
    old_bytes = original.read_bytes()
    backup = destination/f'prior_reference_evidence_{sha(original)}.json'
    if not backup.exists():
        backup.write_bytes(old_bytes)
    data = json.loads(old_bytes)
    items = {i['id']: i for i in catalog()}
    results = []
    for index, previous in enumerate(data['references']):
        if previous.get('reason') != 'EVIDENCE_AUDIT_ERROR':
            continue
        item = items[previous['id']]
        revised = cached_audit(item)
        data['references'][index] = revised
        results.append(dict(episode_id=item['id'], scene=item['scene_family'], split=item['split'],
            label=revised.get('label', -1), reason=revised.get('reason'),
            causal_history_valid='history' in revised,
            eligible_for_supervision=revised.get('label', -1)>=0 and 'history' in revised,
            audit=revised.get('audit_cache'), previous=previous))
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
        write(destination/'PROGRESS.json', dict(utc=queue.now(), pid=os.getpid(), completed=len(results), last=results[-1]))
    data['materialized_revision'] = REVISION
    data['historical_error_cache'] = str(backup)
    write(original, data)
    c = cohort()
    counts = Counter((e['split'], e['label']) for e in c['episodes'])
    report = dict(utc=queue.now(), revision=REVISION, python=sys.executable, cwd=os.getcwd(),
        import_root=str(ROOT), original_cache=str(backup), records=results,
        status_counts=dict(Counter(r['audit']['status'] for r in results)),
        label_counts=dict(Counter(str(r['label']) for r in results)),
        cohort_counts={f'{sp}:{y}': n for (sp,y),n in counts.items()},
        cohort_episodes=len(c['episodes']), raw_trials_modified=False)
    # The first repair report remains immutable; resume reports have unique IDs.
    report_path=destination/f'REAUDIT_{queue.digest(report)[:16]}.json'
    immutable(report_path,report)
    write(destination/'LATEST.json',dict(report=str(report_path), **{k:v for k,v in report.items() if k!='records'}))
    print(json.dumps({k:v for k,v in report.items() if k!='records'},ensure_ascii=False),flush=True)
    return report
