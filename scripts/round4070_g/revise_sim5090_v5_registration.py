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
    p=argparse.ArgumentParser();p.add_argument('--reason',required=True);p.add_argument('--metadata-only',action='store_true');p.add_argument('--validate-executor',action='store_true')
    p.add_argument('--complete-audit-registration',action='store_true');p.add_argument('--retry-task',action='append',default=[]);a=p.parse_args()
    lock=(OUT/'campaign.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=read(OUT/'campaign_manifest.json');state=read(OUT/'state.json')
    revisions=OUT/'registrations';revisions.mkdir(exist_ok=True)
    old_digest=sha(OUT/'campaign_manifest.json')
    old=revisions/(old_digest+'.json')
    if not old.exists():shutil.copyfile(OUT/'campaign_manifest.json',old)
    checkpoint=revisions/(old_digest+'_state.json')
    if not checkpoint.exists():shutil.copyfile(OUT/'state.json',checkpoint)
    revision=int(manifest.get('technical_revision',1))+1
    if a.complete_audit_registration and not manifest.get('mechanism_increment_registered'):
        manifest.setdefault('budget_increments',[]).append(dict(revision=revision,
            authorization='Current owner software-only actual audit and missing-experiment completion request',
            old_early_branch_budget=manifest['early_branch_budget'],new_early_branch_budget=48,
            reason='Six Train families for 3-fold OOF plus two independent families in each other role: 12*2 sides*2 release times',
            old_repair_budget=manifest['repair_retry_budget'],new_repair_budget=12,
            additional_online_evaluation_launches=16,old_ledgers_reset=False))
        manifest.update(early_branch_budget=48,maximum_early_branch_steps=4800000,
            repair_retry_budget=12,maximum_repair_steps=1200000,online_evaluation_budget=16,
            mechanism_increment_registered=True)
    failed=([r for r in state['completed'] if r['task_id'] in a.retry_task] if a.retry_task else
        [] if a.metadata_only else [r for r in state['completed'] if r['stage']=='A_ACTION_VALIDATION' and not r.get('protocol_retired_from_current_cohort') and r['status']!='REFERENCE_AUDITED'])
    used=sum('retry_of' in t for t in manifest['tasks'])
    if used+len(failed)>manifest['repair_retry_budget']:raise ValueError('Finite repair budget exceeded')
    retries=[]
    if a.validate_executor:
        failed=[]
        for scene,seed in [('BI_A01_BASIC_CLOTH',31),('BI_A01_BASIC_CLOTH',32),('BI_A03_EMPTY_CONTROL',31),('BI_A02_RIGID_BOARD',31)]:
            original=next(t for t in manifest['tasks'] if t['scene_id']==scene and t['seed']==seed and t['draw']==0 and t['reference_side']=='right')
            task=copy.deepcopy(original);task.update(task_id=f'{scene}_d0_s{seed}_right_executor{revision}',retry_of=original['task_id'],
                stage='A_EXECUTOR_REPAIR',protocol_revision=PROTOCOL['id'],targeted_repair=a.reason)
            retries.append(task)
        if used+len(retries)>manifest['repair_retry_budget']:raise ValueError('Explicit repair budget exhausted')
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
        if task['task_id'] not in completed_ids and task['scene_id'] in ('BI_C_LEFT_EDGE_FIXED','BI_C_RIGHT_EDGE_FIXED') and task['draw']==0 and task['seed']==31:
            task['stage']='A_ACTION_VALIDATION'
    # Retain the existing task identities, only move the two pending mirror
    # left-side validations ahead of coverage; do not create another queue.
    done=[t for t in manifest['tasks'] if t['task_id'] in completed_ids]
    pending=[t for t in manifest['tasks'] if t['task_id'] not in completed_ids]
    pending.sort(key=lambda t:0 if t in retries else 1 if t['stage'] in ('A_ACTION_VALIDATION','A_EXECUTOR_REPAIR') else 2)
    manifest['tasks']=retries+[t for t in pending if t not in retries]+done
    manifest.update(technical_revision=revision,protocol=PROTOCOL,previous_manifest_sha256=old_digest,
        revision_reason=a.reason,revised_utc=datetime.now(timezone.utc).isoformat(),
        repair_launches_registered=used+len(retries),original_reference_launch_cap=836,
        maximum_launches_including_registered_repairs=836+used+len(retries))
    manifest['sources']={name:sha(ROOT/name) for name in manifest['sources']}
    # Both technical and metadata revisions pin the finalized helpers.
    for name in ('audit_sim5090_natural_v5.py','update_sim5090_v5_dataset.py','sim5090_v5_grouping.py',
                 'sim5090_v5_stage_hooks.py','train_sim5090_v5_formal.py','sim5090_predictive_memory_v5.py',
                 'audit_sim5090_v5_e1.py','render_sim5090_v5_representatives.py','sim5090_video_replay_natural_v5.py',
                 'train_sim5090_v5_continue_value.py','audit_sim5090_cloth_v5.py','sim5090_v5_readiness.py',
                 'sim5090_v5_mechanisms.py','sim5090_v5_early_branches.py','sim5090_v5_e1_online.py',
                 'calibrate_sim5090_v5_episode_risk.py','train_sim5090_v5_now.py',
                 'train_sim5090_v5_now_value.py','sim5090_v5_live_model.py'):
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
