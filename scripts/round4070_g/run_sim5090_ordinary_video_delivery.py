"""Five owner-requested same-episode video renders, serialized with existing Kit.

Waits for the registered physics batch boundary, never starts another physics
queue or retries a failed scene. Every render is an isolated native process.
No cross-episode montage or generated cloth motion is allowed.
"""
import argparse,fcntl,os,subprocess,sys,time
from pathlib import Path
from run_sim5090_ordinary_skills_queue import OUT,ROOT,HERE,read,write,now,sha,queue_lock,resources


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True)
    args=parser.parse_args();request=read(args.request)
    checkpoint=OUT/'ORDINARY_VIDEO_DELIVERY_CHECKPOINT.json'
    lock=(OUT/'ordinary_video_delivery.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=read(checkpoint) if checkpoint.exists() else dict(completed=[])
    state.update(request=str(args.request),request_sha256=sha(args.request),pid=os.getpid(),research_complete=False)
    def save(status,**extra):
        state.update(status=status,heartbeat_utc=now(),**extra);write(checkpoint,state)
    save('WAITING_FOR_IMPLEMENTED_PHYSICS_BOUNDARY')
    start=time.monotonic()
    while True:
        cp=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
        if not cp.get('current_job') and (not cp.get('remaining_jobs') or request.get('allow_pending_at_stopped_boundary')):
            if request.get('allow_pending_at_stopped_boundary'):
                status=subprocess.run(['systemctl','--user','is-active','sim5090-ordinary-rolling.service'],capture_output=True,text=True).stdout.strip()
                if status not in ('inactive','failed'):
                    raise RuntimeError('PENDING_VIDEO_WINDOW_REQUIRES_ACTUALLY_STOPPED_DRIVER')
            break
        if cp.get('status') in ('ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE','GLOBAL_RESOURCE_STOP'):
            save('SPECIFIC_PHYSICS_FAULT_REQUIRES_REPAIR',executor_status=cp['status']);return
        if time.monotonic()-start>3600:
            save('WAIT_TIMEOUT_NOT_RESEARCH_COMPLETE');return
        save('WAITING_FOR_IMPLEMENTED_PHYSICS_BOUNDARY',current_physics=cp.get('current_job'));time.sleep(10)
    # Stop only the idle driver so it cannot race a newly registered batch.
    subprocess.run(['systemctl','--user','stop','sim5090-ordinary-rolling.service'],check=True,timeout=45)
    try:
        with queue_lock():
            lp=OUT/'budget_ledger.json';ledger=read(lp);event_id=request.get('budget_event_id',request['id'])
            if not any(e.get('event_id')==event_id for e in ledger['events']):
                last=ledger['events'][-1];event=dict(last)
                event.update(version=last['version']+1,event_id=event_id,utc=now(),additional_native_invocations=len(request['videos']),new_total_native_invocations=last['new_total_native_invocations']+len(request['videos']),additional_training_updates=0,reason=request.get('reason','Explicit owner-requested paused Native robot+cloth diagnostic renders; no new physics or PPO.'),authorization=request.get('authorization','Owner20261201 attached request section10'),queue_family='ordinary_video_delivery')
                ledger['events'].append(event);write(lp,ledger)
        for spec in request['videos']:
            spec=dict(spec)
            candidates=spec.get('preferred_candidates',[spec.get('preferred_episode')])
            for preferred in candidates:
                if not preferred:continue
                result=OUT/'ordinary_skills_queue'/preferred/'ordinary_skill_result.json'
                if result.exists():
                    accepted=read(result).get('acceptance',{})
                    required=spec.get('preferred_required',['ordinary_probe','full_return'])
                    if spec.get('prefer_actual_attempt',False) or all(accepted.get(k) for k in required):
                        spec['episode']=preferred
                        break
            source=OUT/'ordinary_skills_queue'/spec['episode'];target=OUT/'videos'/spec['filename']
            if any(e['episode']==spec['episode'] and e['status']=='VERIFIED' for e in state['completed']):continue
            evidence=target.with_suffix('.json')
            if evidence.exists() and target.exists() and read(evidence).get('mp4_sha256')==sha(target):
                state['completed'].append(dict(episode=spec['episode'],status='VERIFIED',evidence=str(evidence)));save('RECOVERED_VERIFIED_VIDEO');continue
            if not all((source/f).exists() for f in ('native_states.npz','cloth_states.npz','ordinary_skill_result.json')):
                state['completed'].append(dict(episode=spec['episode'],status='MISSING_REAL_REPLAY_DATA'));save('RETAINED_VIDEO_SOURCE_FAILURE');continue
            if target.exists():raise RuntimeError('EXISTING_UNVERIFIED_VIDEO_PRESERVED_NO_OVERWRITE:'+str(target))
            resources()
            import numpy as np
            with np.load(source/'native_states.npz') as data:end=float(data['time'][-1])
            command=[sys.executable,'-u',str(HERE/'render_sim5090_falcon_skills.py'),'--source',str(source),'--output',str(target),'--start-s','0','--end-s',str(end),'--wall-limit-s','1500']
            save('RENDERING_ACTUAL_EPISODE',episode=spec['episode'],output=str(target),renderer_sha256=sha(HERE/'render_sim5090_falcon_skills.py'))
            with (OUT/('render_baseline_'+target.stem+'.log')).open('a') as log:
                process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                begun=time.monotonic()
                while process.poll() is None:
                    save('RENDERING_ACTUAL_EPISODE',child_pid=process.pid)
                    if time.monotonic()-begun>1600:
                        import signal
                        os.killpg(process.pid,signal.SIGTERM)
                        try:process.wait(timeout=15)
                        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL)
                        break
                    time.sleep(5)
                code=process.wait()
            valid=evidence.exists() and target.exists() and read(evidence).get('mp4_sha256')==sha(target)
            state['completed'].append(dict(episode=spec['episode'],status='VERIFIED' if valid else 'RENDER_TECHNICAL_FAILURE',returncode=code,evidence=str(evidence) if valid else None,utc=now()))
            save('VIDEO_TASK_ENDED',child_pid=None)
            subprocess.run([sys.executable,str(HERE/'report_sim5090_ordinary_delivery.py')],cwd=ROOT,check=False,timeout=120)
        # A preferred actual episode can replace the fallback. Verify each
        # requested output, rather than testing the stale fallback ID.
        requested_outputs=[]
        for spec in request['videos']:
            target=OUT/'videos'/spec['filename'];evidence=target.with_suffix('.json')
            requested_outputs.append(dict(path=str(target),verified=target.exists()and evidence.exists()and read(evidence).get('mp4_sha256')==sha(target)))
        save('VIDEO_DELIVERY_ENDED',all_verified=all(v['verified']for v in requested_outputs),requested_outputs=requested_outputs)
        if request.get('post_render_registration_request'):
            from run_sim5090_ordinary_skills_queue import register,versions
            payload=read(Path(request['post_render_registration_request']))
            ids={j['id']for j in payload['jobs']}
            registered={j['id']for j in read(versions()[-1])['jobs']}
            if not ids<=registered:
                if ids&registered:raise RuntimeError('PARTIAL_POST_RENDER_REQUEST_NO_REPLAY')
                result=register(payload['jobs'],payload['reason'],rolling=True)
                import shutil
                destination=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_configs_v1'
                path=Path(result['manifest_path']);shutil.copyfile(path,destination/path.name)
                save('VIDEOS_ENDED_IMPLEMENTED_FAR_START_TASKS_REGISTERED',next_manifest=str(path))
    finally:
        subprocess.run(['systemctl','--user','start','sim5090-ordinary-rolling.service'],check=False,timeout=30)
        subprocess.run([sys.executable,str(HERE/'report_sim5090_ordinary_delivery.py')],cwd=ROOT,check=False,timeout=120)


if __name__=='__main__':main()
