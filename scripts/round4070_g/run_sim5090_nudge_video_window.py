"""Request a real task boundary, serialize four saved-episode videos, resume.

Only the ordinary queue is signalled; actual Kit worker finishes untouched.
Selected results may be failures: source truth, not fabricated successful motion.
"""
import argparse,os,signal,subprocess,sys,time
from pathlib import Path
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read,write,now

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--request',type=Path,required=True);a=ap.parse_args();request=read(a.request)
    statepath=OUT/(request['id']+'_window.json')
    def save(status,**data):write(statepath,dict(status=status,utc=now(),research_complete=False,request=str(a.request),**data))
    start=time.monotonic();save('WAITING_FOR_FOUR_ACTUAL_SOURCE_EPISODES')
    while True:
        cp=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
        if cp['status'] in ('GLOBAL_RESOURCE_STOP','ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):
            save('SPECIFIC_PHYSICS_FAILURE',queue_status=cp['status']);return
        if all((OUT/'ordinary_skills_queue'/v['episode']/'ordinary_skill_result.json').exists()for v in request['videos']):break
        if time.monotonic()-start>7200:save('SOURCES_NOT_READY_TIMEOUT');return
        time.sleep(10)
    save('REQUESTING_SAFE_JOB_BOUNDARY')
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            c=(p/'cmdline').read_bytes().split(b'\0')
            if len(c)>2 and c[2].endswith(b'/run_sim5090_ordinary_skills_queue.py'):os.kill(int(p.name),signal.SIGTERM)
        except (OSError,ProcessLookupError):pass
    subprocess.run(['systemctl','--user','stop','--no-block','sim5090-ordinary-rolling.service'],check=True)
    begun=time.monotonic()
    while True:
        cp=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json');status=subprocess.run(['systemctl','--user','is-active','sim5090-ordinary-rolling.service'],capture_output=True,text=True).stdout.strip()
        if not cp.get('current_job')and status in ('inactive','failed'):break
        if time.monotonic()-begun>1900:save('ACTUAL_WORKER_BOUNDARY_TIMEOUT');return
        save('WAITING_FOR_ACTUAL_WORKER_TO_FINISH',current_job=cp.get('current_job'));time.sleep(10)
    save('RENDERING_SAVED_PHYSICS_AT_BOUNDARY')
    try:
        code=subprocess.run([sys.executable,str(ROOT/'scripts/round4070_g/run_sim5090_ordinary_video_delivery.py'),'--request',str(a.request)],cwd=ROOT).returncode
        save('VIDEO_WINDOW_ENDED',returncode=code)
    finally:subprocess.run(['systemctl','--user','start','sim5090-ordinary-rolling.service'],check=False)

if __name__=='__main__':main()
