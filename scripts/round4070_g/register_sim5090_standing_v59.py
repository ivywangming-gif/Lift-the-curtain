"""Version the remaining six V58 executions under the conditional repair reserve."""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import shutil

from run_sim5090_v1 import read,write,sha
from run_sim5090_falcon_skill_queue import OUT
from register_sim5090_standing import HERE


def register():
    target=OUT/'skill_queue_v59.json'
    if target.exists():return read(target)
    source=OUT/'skill_queue_v58.json';manifest=deepcopy(read(source))
    ledger_path=OUT/'budget_ledger.json';ledger=read(ledger_path);previous=ledger['events'][-1]
    if previous['new_total_native_invocations']!=155:
        raise RuntimeError('EXPECTED_V58_PRIMARY_BUDGET_CEILING_155')
    if any('No such file or directory' not in str(r.get('reason'))
           for r in read(OUT/'PROGRESS_CHECKPOINT.json').get('completed',[])
           if r['id'].startswith('standing_v57_') and r.get('status')=='TECHNICAL_FAILURE'):
        raise RuntimeError('CONDITIONAL_RESERVE_REQUIRES_V57_CLI_FAILURE_EVIDENCE')
    timestamp=datetime.now(timezone.utc).isoformat()
    snapshot=OUT/'queue_sources_v59';snapshot.mkdir(exist_ok=False)
    previous_snapshot=Path(manifest['source_snapshot'])
    for path in previous_snapshot.iterdir():
        if path.is_file():shutil.copy2(path,snapshot/path.name)
    for name in ('sim5090_falcon_foundation_contact.py','sim5090_standing_probe.py',
                 'sim5090_rgbd_validation.py','sim5090_standing_surface.py',
                 'sim5090_falcon_skills.py','sim5090_rgbd_self_mask.py'):
        shutil.copy2(HERE/name,snapshot/name)
    from run_sim5090_v1 import ROOT
    manifest['source_snapshot']=str(snapshot)
    manifest['sources']={str(path.relative_to(ROOT)):sha(path)
                         for path in snapshot.iterdir() if path.is_file()}
    manifest['queue_runner_sha256']=sha(HERE/'run_sim5090_falcon_skill_queue.py')
    manifest.update(schema='SIM5090_STANDING_V59',revision_utc=timestamp,
        supersedes_manifest_sha256=sha(source),
        conditional_repair_authorization=dict(used_calls=6,reserve_calls=8,remaining_calls=2,
            trigger='All15 V57 launches failed before Isaac initialization because checkpoint=None became a literal path; V58 uses fresh IDs and omits checkpoint/update options.',
            scope='The6 calls raise the existing V58 ceiling155 to161, within the owner-authorized24+8 cap.'),
        cumulative_native_budget_preserved=True,
        status_report_paths=dict(markdown='research/round4070_comprehensive_traversability/sim5090_skills_v1/LIVE_STATUS_59_ZH.md',
                                 comparison_csv='research/round4070_comprehensive_traversability/sim5090_skills_v1/BASELINE_VS_ADAPTATION_59.csv'))
    write(target,manifest)
    used=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log')))
    ledger['events'].append(dict(version=previous['version']+1,utc=timestamp,
        additional_native_invocations=6,new_total_native_invocations=161,
        additional_training_updates=0,new_total_training_updates=previous['new_total_training_updates'],
        used_native_invocations_before_increment=used,used_training_updates_before_increment=1418,
        authorization='Owner-authorized conditional reserve for concrete V57 CLI failure repair',
        reason='V57 actual task invocations were consumed by a reproducible CLI serialization fault before Kit. Use6 of8 reserved repair calls for corrected fresh V58 task IDs; no budget reset and no PPO.',
        conditional_reserve_authorized=8,conditional_reserve_used=6,conditional_reserve_remaining=2,
        superseded_manifest_sha256=sha(source)))
    write(ledger_path,ledger)
    return manifest


if __name__=='__main__':
    manifest=register()
    print(manifest['schema'],manifest['conditional_repair_authorization'])
