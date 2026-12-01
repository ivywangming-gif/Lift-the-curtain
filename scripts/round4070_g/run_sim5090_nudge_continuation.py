"""One bounded prepared follow-up at a genuine idle queue boundary.

Actual controlled nudge must have passed. No new source/code is invented by
this service, no failure trial is replayed, and no automatic budget reset.
"""
import argparse,subprocess,time
from pathlib import Path
from run_sim5090_ordinary_skills_queue import ROOT,OUT,read,write,register,versions,now

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--request',type=Path,required=True);a=ap.parse_args();payload=read(a.request);statepath=OUT/'NUDGE_PREPARED_CONTINUATION_STATE.json'
    def save(status,**kw):write(statepath,dict(status=status,utc=now(),request=str(a.request),research_complete=False,**kw))
    ids={j['id']for j in payload['jobs']};started=time.monotonic();save('WAITING_FOR_GENUINE_QUEUE_BOUNDARY')
    while True:
        existing={j['id']for j in read(versions()[-1])['jobs']}
        if ids<=existing:save('ALREADY_REGISTERED_NO_DUPLICATION');return
        if ids&existing:raise RuntimeError('PARTIAL_REGISTRATION_REQUIRES_AUDIT')
        cp=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
        if cp.get('status')in ('GLOBAL_RESOURCE_STOP','ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):
            save('SPECIFIC_QUEUE_FAULT',queue_status=cp['status']);return
        if not cp.get('current_job')and not cp.get('remaining_jobs'):
            source=OUT/'ordinary_skills_queue/ordinary_v43_knee_control_right_settled_nudge_s7362/ordinary_skill_result.json'
            if not source.exists()or not read(source)['acceptance'].get('nudge'):
                save('ACTUAL_CONTROLLED_SKILL_PREREQUISITE_NOT_ACCEPTED');return
            try:r=register(payload['jobs'],payload['reason'],rolling=True)
            except BlockingIOError:time.sleep(5);continue
            save('REGISTERED_IMPLEMENTED_MATCHED_FOLLOWUP',manifest=r['manifest_path'],new_ids=sorted(ids))
            subprocess.run(['systemctl','--user','start','sim5090-ordinary-rolling.service'],check=True)
            # Reporter may have reached the preceding finite queue boundary.
            subprocess.run(['systemctl','--user','restart','sim5090-nudge-report.service'],check=False)
            return
        if time.monotonic()-started>10800:save('BOUNDARY_WAIT_TIMEOUT_NO_DUPLICATE_NATIVE_START');return
        time.sleep(10)

if __name__=='__main__':main()
