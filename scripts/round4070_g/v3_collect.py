"""Serial, append-only Windows development jobs on the frozen V3 control path."""
import argparse, datetime, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
from recovery_launcher import ROOT, HERE, BASE, prepare, read, write, sha, stage_4070

DATA=ROOT/'outputs/coupled_v3_dev'
REV='V3_DEV_01'

def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def launch(name):
    if not name.replace('_','').isalnum():raise ValueError(name)
    out=DATA/name
    if out.exists():raise FileExistsError(out)
    if shutil.disk_usage(ROOT).free < 80*1024**3:raise RuntimeError('Disk guard')
    out.mkdir(parents=True)
    start=time.monotonic()
    status=dict(start=stamp(),name=name,revision=REV)
    try:
        if name=='empty':
            row=dict(scene='empty',template='empty',passage=False,split='engineering',family='empty')
        else:
            from v3_design import jobs,configure
            row=jobs()[name]
        opts=argparse.Namespace(scene=row['template'],passage=row['passage'],historical=None,
            stationary_map=row['passage'],aligned=True,seed=8501,walk=False,variant='COUPLED_V3',limit=None)
        cmd,files=prepare(opts,out)
        if name!='empty':configure(row,files)
        write(out/'registration.json',dict(row=row,command=cmd,baseline='66b8d298ceb6a04a3114f8f26a7d990421ba2048',
            files={k:sha(v) for k,v in files.items()},code={f.name:sha(f) for f in HERE.glob('*.py')},
            formal=False,model=None,**status))
        print(stamp(),name,'launch',flush=True)
        with (out/'worker.log').open('xb') as log,(out/'gpu.csv').open('x') as gpu:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            write(out/'started.json',dict(pid=proc.pid,start=stamp()))
            gpu.write('elapsed_s,used_MiB,total_MiB,util_pct\n')
            samples=[]
            while proc.poll() is None:
                try:
                    val=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],timeout=6,text=True).strip().splitlines()[0]
                    samples.append(int(val.split(',')[0]));gpu.write(f'{time.monotonic()-start:.3f},{val}\n');gpu.flush()
                except Exception as e: print('GPU sampling',e,flush=True)
                try:proc.wait(3)
                except subprocess.TimeoutExpired:pass
            status.update(exit=proc.returncode,peak_board_MiB=max(samples,default=None),worker_wall_s=time.monotonic()-start)
        native=out/'native'
        for k in ['summary','failure','ordinary_skill_result','core_trial_result','ordinary_progress']:
            if (native/(k+'.json')).exists():status[k]=read(native/(k+'.json'))
        if status.get('core_trial_result',{}).get('probe_complete'):
            from recovery_audit import audit
            from recovery_events import events
            audit(native);events(native)
    except Exception:
        status['exception']=traceback.format_exc()
    status.update(end=stamp(),elapsed_s=time.monotonic()-start)
    write(out/'finished.json',status)
    r=status.get('ordinary_skill_result',{})
    print(status['end'],name,status.get('exit'),round(status['elapsed_s'],1),r.get('phase'),r.get('technical_error'),r.get('physical_error'),status.get('exception','')[-320:],flush=True)
    if any(x in str(status) for x in ('RESOURCE_GUARD','CUDA out of memory','GLOBAL_RESOURCE')):raise RuntimeError('Resource guard')

if __name__=='__main__':
    os.chdir(ROOT);os.environ['PYTHONPATH']=os.pathsep.join((str(ROOT),str(HERE),os.getenv('PYTHONPATH','')))
    stage_4070(Path('C:/Robotics/Lift-the-curtain'),Path('C:/Robotics/FALCON-upstream'))
    for name in sys.argv[1:]:launch(name)
