"""Serial representative06 rendering then the implemented finite ordinary queue.

This driver never adds tasks or writes research code. A separate original-policy
validation batch may finish first. Seven-hour deadline and exact disposed IDs
come from the ordinary checkpoint. Independent user service survives Codex exit.
"""
import argparse,fcntl,json,os,signal,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_v1 import ROOT,read,write,sha
from run_sim5090_ordinary_skills_queue import OUT,HERE,runtime_environment,resources


def rolling_execution(manifest_path):
    """Execute implemented versions serially; preserve faults/IDs, await next work.

    No fixed campaign call/window ceiling. Registration still records exact
    task capacity; no unknown code, tasks, or training are invented here.
    """
    from run_sim5090_ordinary_skills_queue import versions
    cp=OUT/'ORDINARY_NIGHT_CHECKPOINT.json';stopped=False
    def stop(sig,frame):
        nonlocal stopped
        stopped=True
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    lock=(OUT/'ordinary_night.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not stopped:
        paths=versions();path=paths[-1] if paths else manifest_path
        manifest=read(path);state=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
        if manifest.get('execution_policy',{}).get('mode')!='OWNER_ROLLING_20261201':raise RuntimeError('ROLLING_POLICY_REQUIRED')
        disposed={x['id'] for x in state.get('completed',[])}
        pending=[j['id'] for j in manifest['jobs'] if j['id'] not in disposed]
        write(cp,dict(status='ROLLING_PENDING' if pending else 'WAITING_FOR_NEXT_IMPLEMENTED_TASK',pid=os.getpid(),manifest=str(path),pending=pending,heartbeat_utc=datetime.now(timezone.utc).isoformat(),research_complete=False,fixed_campaign_deadline=False))
        if pending or state.get('current_job'):
            command=[sys.executable,'-u',str(HERE/'run_sim5090_ordinary_skills_queue.py'),'--manifest',str(path),'--recover']
            with (OUT/'ordinary_rolling_service.log').open('a') as log:
                process=subprocess.Popen(command,cwd=ROOT,env=runtime_environment(),stdout=log,stderr=subprocess.STDOUT)
                sent=False
                while process.poll() is None:
                    write(cp,dict(status='ROLLING_IMPLEMENTED_PHYSICS_QUEUE',pid=os.getpid(),child_pid=process.pid,manifest=str(path),heartbeat_utc=datetime.now(timezone.utc).isoformat(),research_complete=False,fixed_campaign_deadline=False))
                    if stopped and not sent:process.send_signal(signal.SIGTERM);sent=True
                    time.sleep(5)
                code=process.wait()
            state=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
            if code or state.get('status') in ('ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE','GLOBAL_RESOURCE_STOP'):
                write(cp,dict(status='SPECIFIC_TECHNICAL_STOP',pid=os.getpid(),queue_returncode=code,executor_status=state.get('status'),heartbeat_utc=datetime.now(timezone.utc).isoformat(),research_complete=False))
                return
            analyzer=HERE/'analyze_sim5090_ordinary_skills.py'
            subprocess.run([sys.executable,str(analyzer)],cwd=ROOT,env=runtime_environment(),capture_output=True,timeout=120)
        else:time.sleep(15)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--wait-unit',default='sim5090-ordinary-workspace-v4.service')
    args=parser.parse_args();cp=OUT/'ORDINARY_NIGHT_CHECKPOINT.json'
    if read(args.manifest).get('execution_policy',{}).get('mode')=='OWNER_ROLLING_20261201':
        return rolling_execution(args.manifest)
    state=dict(status='STARTING',pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),manifest=str(args.manifest),research_complete=False)
    stopped=False
    def save(status,**kw):
        state.update(status=status,heartbeat_utc=datetime.now(timezone.utc).isoformat(),**kw);write(cp,state)
    def stop(sig,frame):
        nonlocal stopped
        stopped=True
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    def child(argv,log,phase,timeout):
        with log.open('a') as h:
            process=subprocess.Popen(argv,cwd=ROOT,env=runtime_environment(),stdout=h,stderr=subprocess.STDOUT)
            started=time.monotonic();sent=False
            while process.poll() is None:
                save(phase,child_pid=process.pid,argv=argv,log=str(log))
                if stopped and not sent:process.send_signal(signal.SIGTERM);sent=True
                if time.monotonic()-started>timeout:
                    process.send_signal(signal.SIGTERM);save('CHILD_TIME_BOUND_STOP',child_pid=process.pid)
                    try:process.wait(timeout=30)
                    except subprocess.TimeoutExpired:process.kill()
                    break
                time.sleep(5)
            code=process.wait();save('CHILD_ENDED',child_pid=None,last_returncode=code);return code
    lock=(OUT/'ordinary_night.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        start=time.monotonic()
        while True:
            current=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
            active=subprocess.run(['systemctl','--user','is-active',args.wait_unit],capture_output=True,text=True).stdout.strip() in ('active','activating','deactivating')
            if not active and current.get('current_job') is None:break
            save('WAITING_FOR_IN_FLIGHT_VALIDATION_AT_TASK_BOUNDARY',current_job=current.get('current_job'),native_physics_steps=current.get('native_physics_steps',0))
            if stopped:return
            if time.monotonic()-start>1800:raise RuntimeError('PRIOR_VALIDATION_WAIT_EXPIRED_NO_DUPLICATE_LAUNCH')
            time.sleep(5)
        registered=read(args.manifest)
        window=registered.get('continuation_window')
        effective_deadline=window['deadline_epoch'] if window and current['deadline_epoch']==window['prior_deadline_epoch'] else current['deadline_epoch']
        if effective_deadline<=time.time():save('EXPLICIT_WINDOW_DEADLINE_AT_BOUNDARY');return
        target=OUT/'videos/06_ordinary_curtain_original_falcon_return.mp4'
        if not target.exists():
            source=None
            for name in ('ordinary_v4_long_probe_s7310','ordinary_v4_long_probe_s7311','ordinary_v3_long_probe_s7300'):
                path=OUT/'ordinary_skills_queue'/name
                if (path/'ordinary_skill_result.json').exists():
                    r=read(path/'ordinary_skill_result.json')
                    if r['acceptance'].get('reach') and r['acceptance'].get('full_return'):source=path;break
            if source is not None:
                # One render is inside the initial24 allocation, not extra grant.
                manifest=read(args.manifest)
                if len(manifest['jobs'])+1>manifest['native_allocation']:raise RuntimeError('RENDER_EXCEEDS_SHARED_FINITE_ALLOCATION')
                videos=[p for p in (OUT/'videos').glob('[0-9][0-9]_*.mp4') if p.is_file()]
                if len(videos)>=8:raise RuntimeError('EIGHT_VIDEO_CAP')
                resources()
                lp=OUT/'budget_ledger.json';ledger=read(lp)
                # Log intent once, preserving all preceding budget events.
                event_id='ordinary_representative06_render_v1'
                if not any(x.get('event_id')==event_id for x in ledger['events']):
                    last=ledger['events'][-1]
                    event=dict(version=last['version']+1,event_id=event_id,utc=datetime.now(timezone.utc).isoformat(),additional_native_invocations=0,new_total_native_invocations=last['new_total_native_invocations'],additional_training_updates=0,new_total_training_updates=last['new_total_training_updates'],used_native_invocations_before_increment=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log'))),used_training_updates_before_increment=1418,authorization='Owner ordinary skills representative video within24 initial calls and8 video global cap',reason='One paused Native renderer invocation, source same-time robot and cloth, no new physics. Reserved from initial24; Registered physical task count +1 render is verified against the versioned allocation; no extra grant here.',render_source=str(source))
                    ledger['events'].append(event);write(lp,ledger)
                data=__import__('numpy').load(source/'native_states.npz')
                cmd=[sys.executable,'-u',str(HERE/'render_sim5090_falcon_skills.py'),'--source',str(source),'--output',str(target),'--start-s','12','--end-s',str(float(data['time'][-1])),'--wall-limit-s','1000']
                save('RENDERING_REPRESENTATIVE06',source=str(source),renderer_sha256=sha(HERE/'render_sim5090_falcon_skills.py'),video_scope='One actual controlled-initialization episode; not a complete RGBD navigation workflow')
                code=child(cmd,OUT/'render_baseline_ordinary06.log','RENDERING_REPRESENTATIVE06',1200)
                if code==0 and target.with_suffix('.json').exists():
                    save('VIDEO06_VERIFIED',video=str(target),video_evidence=read(target.with_suffix('.json')))
                else:save('VIDEO06_TECHNICAL_FAILURE_RETAINED',video_returncode=code)
            else:save('NO_VALID_REPRESENTATIVE_SOURCE_NO_FABRICATED_VIDEO')
        if stopped:save('PAUSED_AT_BOUNDARY');return
        resources()
        current=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
        if effective_deadline<=time.time():save('EXPLICIT_WINDOW_DEADLINE_AT_BOUNDARY');return
        command=[sys.executable,'-u',str(HERE/'run_sim5090_ordinary_skills_queue.py'),'--manifest',str(args.manifest.resolve()),'--max-jobs','24','--recover']
        code=child(command,OUT/'ordinary_overnight_service.log','FINITE_IMPLEMENTED_PHYSICS_QUEUE',max(60,effective_deadline-time.time()+1900))
        save('QUEUE_PROCESS_ENDED',queue_returncode=code,queue_status=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json').get('status'))
    except Exception as exc:
        save('SPECIFIC_TECHNICAL_STOP',reason=str(exc));raise
    finally:
        analyzer=HERE/'analyze_sim5090_ordinary_skills.py'
        if analyzer.exists():
            subprocess.run([sys.executable,str(analyzer)],cwd=ROOT,env=runtime_environment(),timeout=120)


if __name__=='__main__':main()
