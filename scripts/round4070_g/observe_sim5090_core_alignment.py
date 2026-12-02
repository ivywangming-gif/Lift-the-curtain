"""Append existing executor resource samples; never start/retry a task."""
import argparse,json,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
OUT=BASE.parent/'sim5090_core_v1'
target=OUT/'ALIGNMENT_RESOURCE_SAMPLES_V3.jsonl'
last=None
p=argparse.ArgumentParser();p.add_argument('--service',default='sim5090-core-alignment-v3r6.service');args=p.parse_args()
while True:
    cp=json.loads((BASE/'ORDINARY_SKILLS_CHECKPOINT.json').read_text())
    key=(cp.get('current_job'),cp.get('heartbeat_utc'))
    if key!=last and cp.get('current_job','') and 'core_align_v3_'in cp['current_job']:
        row=dict(observed_epoch=time.time(),job=cp['current_job'],executor_heartbeat_utc=cp.get('heartbeat_utc'),resources=cp.get('resources'),physics_steps=cp.get('native_physics_steps'),sampling_scope='Saved executor samples; sampled maxima are not continuous GPU peaks')
        with target.open('a')as f:f.write(json.dumps(row)+'\n')
    last=key
    unit=subprocess.run(['systemctl','--user','is-active',args.service],capture_output=True,text=True).stdout.strip()
    if unit!='active' and not cp.get('current_job'):break
    time.sleep(5)
