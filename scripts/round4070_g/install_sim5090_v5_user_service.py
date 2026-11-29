"""Install the registered user service only at an idle task boundary."""
import os
from pathlib import Path
import subprocess
import sys
from run_sim5090_v1 import ROOT,write
from run_sim5090_v3_queue import runtime_environment


def main():
    unit='sim5090-natural-v5.service'
    if subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0:
        raise RuntimeError('Wait for the requested safe task boundary; active worker untouched')
    out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5';env=runtime_environment()
    def quoted(value):return '"'+value.replace('\\','\\\\').replace('"','\\"').replace('%','%%')+'"'
    rows=['[Unit]','Description=SIM5090 Natural V5 registered software-only research queue','After=default.target','',
        '[Service]','Type=simple','WorkingDirectory='+str(ROOT)]
    for key in ('PYTHONPATH','LD_LIBRARY_PATH','PATH','CONDA_PREFIX','ISAAC_PATH','ISAACSIM_PATH','EXP_PATH','CARB_APP_PATH'):
        if key in env:rows.append('Environment='+quoted(key+'='+env[key]))
    rows+=['ExecStart='+quoted(sys.executable)+' -u '+quoted(str(ROOT/'scripts/round4070_g/run_sim5090_v5_campaign.py')),
        'StandardOutput=append:'+str(out/'campaign.log'),'StandardError=append:'+str(out/'campaign.log'),
        'KillMode=control-group','TimeoutStopSec=2100','Restart=no','','[Install]','WantedBy=default.target','']
    text='\n'.join(rows);target=Path.home()/'.config/systemd/user'/unit;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and target.read_text()!=text:raise FileExistsError('Existing user service differs; preserve it')
    target.write_text(text);os.chmod(target,0o644)
    (out/'sim5090-natural-v5.service').write_text(text)
    subprocess.run(['systemctl','--user','daemon-reload'],check=True)
    subprocess.run(['systemctl','--user','enable',unit],check=True)
    write(out/'service_installation.json',dict(user_unit=str(target),restart_policy='No automatic repeated retries',
        independent_user_manager=True,hardware_control=False,interrupted_raw='Preserved and isolated, never fake PhysX-state resume'))
    print(str(target))


if __name__=='__main__':main()
