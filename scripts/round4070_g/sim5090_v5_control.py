"""Inspect or recover the independent V5 user service without duplicate runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5'
UNIT='sim5090-natural-v5.service'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('status','recover'));a=p.parse_args()
    service=subprocess.run(['systemctl','--user','show',UNIT,'-p','ActiveState','-p','MainPID','-p','ControlGroup','-p','InvocationID','-p','UnitFileState'],capture_output=True,text=True)
    properties=dict(line.split('=',1) for line in service.stdout.splitlines() if '=' in line)
    if a.action=='recover' and properties.get('ActiveState')!='active':
        if properties.get('UnitFileState') in ('enabled','disabled','static'):
            subprocess.run(['systemctl','--user','start',UNIT],check=True)
            return main_status()
        from run_sim5090_v3_queue import runtime_environment
        env=runtime_environment()
        args=['systemd-run','--user','--unit=sim5090-natural-v5','--property=WorkingDirectory='+str(ROOT),
            '--property=StandardOutput=append:'+str(OUT/'campaign.log'),
            '--property=StandardError=append:'+str(OUT/'campaign.log'),
            '--property=KillMode=control-group','--property=TimeoutStopSec=2100','--property=Restart=no','/usr/bin/env']
        args += [k+'='+env[k] for k in ('PYTHONPATH','LD_LIBRARY_PATH','PATH','CONDA_PREFIX','ISAAC_PATH','ISAACSIM_PATH','EXP_PATH','CARB_APP_PATH') if k in env]
        args += [sys.executable,'-u',str(ROOT/'scripts/round4070_g/run_sim5090_v5_campaign.py')]
        subprocess.run(args,check=True,cwd=ROOT)
    path=OUT/'state.json';s=json.loads(path.read_text()) if path.exists() else dict(status='NOT_STARTED')
    result={k:s.get(k) for k in ('status','heartbeat_utc','pid','child_pid','phase','scene_id','current_physical_configuration',
        'completed_reference_runs','remaining_registered_tasks','valid_supervised_episodes','truth_counts','asymmetric_labels',
        'independent_configs','resources','training_status','research_complete')}
    result.update(service=properties,state_path=str(path),log_path=str(OUT/'campaign.log'),
                  task_log=s.get('log_path'),technical_failures=s.get('technical_failures',[]))
    print(json.dumps(result,ensure_ascii=False,indent=2))


def main_status():
    sys.argv=[sys.argv[0],'status'];return main()


if __name__=='__main__':main()
