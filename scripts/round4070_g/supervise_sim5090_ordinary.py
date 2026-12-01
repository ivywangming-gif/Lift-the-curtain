"""Independent bounded, read-only scientific/worker supervision.

Never grants budget, creates tasks, modifies trials, changes acceptance, starts
training or restarts a disposed task. The executor retains process/resource
protection. Unexpected stalls are recorded for technical intervention.
"""
import argparse,fcntl,hashlib,json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_v1 import ROOT,read,write

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'

def live(pid):
    if not isinstance(pid,int):return False
    try:return Path(f'/proc/{pid}/stat').read_text().split()[2] not in ('Z','X')
    except (OSError,IndexError):return False

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--once',action='store_true');a=parser.parse_args()
    lock=(OUT/'ordinary_supervision.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=None;last_raw_step=None;step_time=time.monotonic();last_job=None
    while True:
        now=time.time();state=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json');job=state.get('current_job')
        completed=state.get('completed',[]);actual=[r for r in completed if r.get('native_physics_steps',0)>0]
        status=state.get('status');pid=state.get('worker_pid');runner=state.get('runner_pid')
        heartbeat=datetime.fromisoformat(state['heartbeat_utc']).timestamp()
        raw_step=0
        if job:
            progress=OUT/'ordinary_skills_queue'/job/'ordinary_progress.json'
            if progress.exists():raw_step=read(progress).get('physics_steps',0)
        if job!=last_job or raw_step!=last_raw_step:step_time=time.monotonic()
        last_job,last_raw_step=job,raw_step
        issues=[]
        verified=[]
        for row in actual:
            result=OUT/'ordinary_skills_queue'/row['id']/'ordinary_skill_result.json'
            if result.is_file() and hashlib.sha256(result.read_bytes()).hexdigest()==row.get('result_sha256'):
                verified.append(row)
            else:issues.append('ACTUAL_RESULT_HASH_MISSING_OR_CHANGED:'+row['id'])
        if live(pid) and time.monotonic()-step_time>180:issues.append('WORKER_NO_NEW_RECORDED_STEP_180S_REQUIRES_INSPECTION')
        if status in ('RUNNING','PREFLIGHT','PREPARED','STOPPING_WORKER') and not live(runner):issues.append('EXECUTOR_PID_NOT_ALIVE_REQUIRES_INSPECTION')
        if live(runner) and now-heartbeat>90:issues.append('EXECUTOR_HEARTBEAT_STALE_90S')
        acceptance={k:sum(bool((r.get('acceptance') or {}).get(k)) and r['status'] in ('COMPLETED','TASK_INCOMPLETE') for r in verified) for k in ('ordinary_probe','docking','side','passage')}
        ended=not job and status in ('FINITE_QUEUE_ENDED','WALLTIME_BOUNDARY','NATIVE_BUDGET_EXHAUSTED','ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE')
        remaining_calls=max(0,state.get('native_allocation',0)-state.get('native_invocations_used',0)-1)
        blockers=[]
        if not acceptance['docking']:blockers.append('RGBD_USABLE_DOCK_NOT_VALIDATED')
        if not acceptance['side']:blockers.append('RGBD_SIDE_POSITION_NOT_VALIDATED')
        if not acceptance['passage']:blockers.append('FULL_BODY_PASSAGE_NOT_VALIDATED')
        if any(r['status']=='PHYSICAL_PROTECTION_STOP' for r in completed):blockers.append('PHYSICAL_PROTECTION_FAILURES_REMAIN')
        rolling=state.get('execution_policy',{}).get('mode')=='OWNER_ROLLING_20261201'
        if remaining_calls==0:blockers.append('REGISTERED_TASK_CAPACITY_USED' if rolling else 'CURRENT_NATIVE_ALLOCATION_EXHAUSTED')
        if status=='ZERO_STEP_CIRCUIT_BREAKER':blockers.append('LAUNCH_FAULT_REQUIRES_IMPLEMENTED_REPAIR')
        next_action=('REVIEW_SAVED_FAILURES_AND_VERSION_NEXT_MINIMAL_VALIDATION; NO_AUTOMATIC_RESTART_OR_BUDGET_GRANT' if ended else 'OBSERVE_IMPLEMENTED_BOUNDED_TASK_AND_RETAIN_REAL_RESULT')
        if rolling and ended:next_action='IMPLEMENT_NEXT_TECHNICAL_TASK_USING_OWNER_ROLLING_AUTHORIZATION; DO_NOT_REPLAY_DISPOSED_FAILURES'
        snapshot=dict(schema='SIM5090_ORDINARY_SUPERVISION_V1',captured_utc=datetime.now(timezone.utc).isoformat(),supervisor_pid=os.getpid(),executor_status=status,current_job=job,worker_pid=pid,worker_alive=live(pid),runner_pid=runner,runner_alive=live(runner),executor_heartbeat_age_s=now-heartbeat,actual_recorded_steps_current_job=raw_step,completed_actual_runs=len(actual),completed_actual_steps=sum(r['native_physics_steps'] for r in actual),charged_physics_calls=state.get('native_invocations_used'),reserved_or_used_render_calls=1,native_allocation=state.get('native_allocation'),remaining_job_ids=state.get('remaining_jobs'),verified_worker_acceptance_counts=acceptance,resources=state.get('resources'),issues=issues,deadline_epoch=state['deadline_epoch'],research_complete=False,queue_ended=ended,automatic_code_changes=False,automatic_training=False)
        snapshot.update(remaining_native_invocations_including_reserved_render=remaining_calls,research_blockers=blockers,next_action=next_action)
        write(OUT/'ORDINARY_SUPERVISION_STATUS.json',snapshot)
        lines=['# 普通帘幕实验实时监督', '',f'更新时间UTC：{snapshot["captured_utc"]}。监督进程PID={os.getpid()}。',
               f'执行状态：{status}；当前任务：{job}；worker PID={pid}，存活={live(pid)}；实际已记录步数={raw_step}。',
               f'已收尾真实运行={len(actual)}（含失败）；物理调用账本={state.get("native_invocations_used")}，另保留1次渲染；总额度={state.get("native_allocation")}。',
               f'结果文件SHA256核验={len(verified)}/{len(actual)}；已验证worker验收计数={acceptance}。计数不是独立配置数或正式监督标签数。',
               f'运行完整性检查：{issues or "未发现进程、心跳或结果哈希异常"}。这不代表技能通过。最后执行器资源快照={state.get("resources")}。',
               f'科研技术阻塞：{blockers}；扣除已用/预留渲染后剩余Native调用={remaining_calls}；下一步={next_action}。',
               f'待处置任务：{state.get("remaining_jobs")}。研究尚未完成；批次结束不等于能力完成。','',
               '|最近任务|状态|真实步数|停止原因|','|---|---|---:|---|']
        for row in completed[-8:]:lines.append(f'|{row["id"]}|{row["status"]}|{row.get("native_physics_steps",0)}|{row.get("reason") or "—"}|')
        (OUT/'ORDINARY_SUPERVISION_STATUS_ZH.md').write_text('\n'.join(lines)+'\n')
        signature=(job,status,len(completed),tuple(issues))
        if signature!=previous:
            with (OUT/'ordinary_supervision_events.jsonl').open('a') as f:f.write(json.dumps(snapshot)+'\n')
            previous=signature
            if ended:
                subprocess.run(['/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python',str(ROOT/'scripts/round4070_g/analyze_sim5090_ordinary_skills.py')],cwd=ROOT,capture_output=True,timeout=120)
        if a.once or (not rolling and now>=state['deadline_epoch'] and not job):return
        time.sleep(30)

if __name__=='__main__':main()
