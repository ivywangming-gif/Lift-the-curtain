"""Append a targeted technical revision while the independent queue is stopped."""
import argparse
import copy
from datetime import datetime,timezone
import fcntl
import shutil
from run_sim5090_v1 import ROOT,read,sha,write
from sim5090_natural_v5_policy import PROTOCOL
from run_sim5090_v5_campaign import OUT


def main():
    p=argparse.ArgumentParser();p.add_argument('--reason',required=True);p.add_argument('--metadata-only',action='store_true');a=p.parse_args()
    lock=(OUT/'campaign.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=read(OUT/'campaign_manifest.json');state=read(OUT/'state.json')
    revisions=OUT/'registrations';revisions.mkdir(exist_ok=True)
    old_digest=sha(OUT/'campaign_manifest.json')
    old=revisions/(old_digest+'.json')
    if not old.exists():shutil.copyfile(OUT/'campaign_manifest.json',old)
    checkpoint=revisions/(old_digest+'_state.json')
    if not checkpoint.exists():shutil.copyfile(OUT/'state.json',checkpoint)
    revision=int(manifest.get('technical_revision',1))+1
    failed=[] if a.metadata_only else [r for r in state['completed'] if r['stage']=='A_ACTION_VALIDATION' and not r.get('protocol_retired_from_current_cohort') and r['status']!='REFERENCE_AUDITED']
    used=sum('retry_of' in t for t in manifest['tasks'])
    if used+len(failed)>manifest['repair_retry_budget']:raise ValueError('Finite repair budget exceeded')
    retries=[]
    for result in failed:
        original=next(t for t in manifest['tasks'] if t['task_id']==result['task_id'])
        task=copy.deepcopy(original);task.update(task_id=task['task_id']+'_repair'+str(revision),retry_of=task['task_id'],
            protocol_revision=PROTOCOL['id'],targeted_repair=a.reason)
        retries.append(task)
        # Preserve the old completed audit/status/raw bytes; exclude V1 action
        # capability from the revised V2 learning cohort explicitly.
        result['protocol_retired_from_current_cohort']=True
    manifest['tasks']=retries+manifest['tasks']
    completed_ids={r['task_id'] for r in state['completed']}
    for task in manifest['tasks']:
        if task['task_id'] not in completed_ids:task['protocol_revision']=PROTOCOL['id']
    manifest.update(technical_revision=revision,protocol=PROTOCOL,previous_manifest_sha256=old_digest,
        revision_reason=a.reason,revised_utc=datetime.now(timezone.utc).isoformat(),
        repair_launches_registered=used+len(retries),original_reference_launch_cap=836,
        maximum_launches_including_registered_repairs=836+used+len(retries))
    manifest['sources']={name:sha(ROOT/name) for name in manifest['sources']}
    # Both technical and metadata revisions pin the finalized helpers.
    for name in ('audit_sim5090_natural_v5.py','update_sim5090_v5_dataset.py','sim5090_v5_grouping.py',
                 'sim5090_v5_stage_hooks.py','train_sim5090_v5_formal.py','sim5090_predictive_memory_v5.py',
                 'audit_sim5090_v5_e1.py','render_sim5090_v5_representatives.py','sim5090_video_replay_natural_v5.py',
                 'train_sim5090_v5_continue_value.py'):
        path=ROOT/'scripts/round4070_g'/name;manifest['sources'][str(path.relative_to(ROOT))]=sha(path)
    from sim5090_v5_grouping import register
    register(manifest,OUT)
    group=OUT/'physical_group_registration_v2.json'
    manifest['physical_group_registration']=str(group.relative_to(ROOT));manifest['physical_group_registration_sha256']=sha(group)
    snapshot=OUT/('source_snapshot_revision_'+str(revision));snapshot.mkdir()
    for name in manifest['sources']:shutil.copyfile(ROOT/name,snapshot/(__import__('pathlib').Path(name).name))
    write(OUT/'campaign_manifest.json',manifest)
    state.update(status='TECHNICAL_REVISION_REGISTERED_READY_TO_RESUME',completed=state['completed'],
        manifest_sha256=sha(OUT/'campaign_manifest.json'),remaining_registered_tasks=len(manifest['tasks'])-len(state['completed']))
    write(OUT/'state.json',state)
    print(dict(revision=revision,repair_tasks=[t['task_id'] for t in retries],old_manifest_sha256=old_digest,
               new_manifest_sha256=sha(OUT/'campaign_manifest.json')))


if __name__=='__main__':main()
