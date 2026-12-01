"""Preserve V48 evidence, retire unstarted tasks, bootstrap corrected V49 PPO.

Run only at an actual idle job boundary. No native simulation or label changes.
"""
import copy,shutil,subprocess
from run_sim5090_ordinary_skills_queue import OUT,read,write,sha,now,queue_lock

def main():
    old=OUT/'diagonal_task_reference_ppo_v48';new=OUT/'diagonal_task_reference_ppo_v49'
    state=subprocess.run(['systemctl','--user','is-active','sim5090-ordinary-rolling.service'],capture_output=True,text=True).stdout.strip()
    if state in ('active','activating','deactivating'):raise RuntimeError('WAIT_FOR_REAL_WORKER_BOUNDARY')
    with queue_lock():
        cp_path=OUT/'ORDINARY_SKILLS_CHECKPOINT.json';q=read(cp_path)
        if q.get('current_job'):raise RuntimeError('ACTUAL_NATIVE_JOB_STILL_ACTIVE')
        receipt=old/'REWARD_GATE_ISOLATION_V49.json'
        if receipt.exists():
            assert sha(old/'checkpoint_0001.pt')==read(receipt)['quarantined_checkpoint_sha256']
            print('ALREADY_PRESERVED',receipt);return
        pending=q.get('remaining_jobs',[])
        if any(not id.startswith('ordinary_v48_ppo_b02_')for id in pending):raise RuntimeError('UNRELATED_PENDING_TASK_PRESERVED')
        original=copy.deepcopy(q);new.mkdir(exist_ok=True)
        write(old/'QUEUE_BEFORE_REWARD_GATE_ISOLATION_V49.json',original)
        write(old/'TRAINING_STATE_BEFORE_REWARD_GATE_ISOLATION_V49.json',read(old/'TRAINING_STATE.json'))
        for id in pending:
            if (OUT/'ordinary_skills_queue'/id).exists():raise RuntimeError('PENDING_TASK_HAS_RAW_DIRECTORY_REQUIRES_AUDIT')
            q['completed'].append(dict(id=id,status='ISOLATED_REWARD_PROTOCOL_REVISION',reason='V48 complete-release reward lacked full-body passage certificate; unstarted task retired, not a physical failure',utc=now(),native_physics_steps=0,native_charged=False))
        q.update(status='IDLE_AFTER_REWARD_PROTOCOL_ISOLATION',remaining_jobs=[],current_job=None)
        write(cp_path,q)
        initial=old/'checkpoint_0000.pt';target=new/initial.name
        if target.exists():assert sha(target)==sha(initial)
        else:shutil.copyfile(initial,target)
        write(new/'LATEST.json',dict(checkpoint=str(target),sha256=sha(target),update=0))
        # Audits are derived and unchanged. Reward recomputation gets new records.
        (new/'audits').mkdir(exist_ok=True)
        for path in (old/'audits').glob('ordinary_v48_ppo_b01_*.json'):
            dest=new/'audits'/path.name
            if not dest.exists():shutil.copyfile(path,dest)
        evidence=dict(schema='SIM5090_V48_REWARD_GATE_ISOLATION_V49',utc=now(),reason='Program completion plus separation does not certify in-range full-body passage. V49 additionally requires original full_body_passage_records; historical results are not relabelled.',quarantined_checkpoint=str(old/'checkpoint_0001.pt'),quarantined_checkpoint_sha256=sha(old/'checkpoint_0001.pt'),old_training_state_sha256=sha(old/'TRAINING_STATE.json'),retired_unstarted_ids=pending,actual_native_usage_before=original['native_invocations_used'],actual_native_usage_after=q['native_invocations_used'],old_used_training_update_retained=True,bootstrap_initial_sha256=sha(target),reused_on_policy_episodes=sorted(p.name for p in (OUT/'ordinary_skills_queue').glob('ordinary_v48_ppo_b01_*')),reused_episodes_not_new_native_calls=True,new_training_work=str(new),research_complete=False)
        write(receipt,evidence);write(new/'BOOTSTRAP_PROVENANCE.json',evidence)
        print('PRESERVED_AND_BOOTSTRAPPED',receipt,'RETIRED_UNSTARTED',len(pending))

if __name__=='__main__':main()
