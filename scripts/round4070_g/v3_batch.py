"""Resume at episode boundaries, never replace an attempt. Single native Kit process."""
import os,sys
from pathlib import Path
from v3_collect import DATA,stage_4070,launch,read,write,sha,ROOT,HERE
from v3_design import jobs,physical,PROXIES


def plan():
    a=['a_S2','a_S5','a_H5','a_S6','a_S1_ref','a_S2_ref']
    for key in ['d','b','c']:
        a.extend(key+'_'+s for s in ('S1','S4','S2','H5','S5','S6','S1_ref','S2_ref'))
    for s in PROXIES:
        p=DATA/s/'native/recovery_metrics.json'
        if p.exists() and read(p)['passage_acceptance'] and read(p)['new_kinematic_recovery']:
            a.extend(['p_'+s,'p_'+s+'_ref'])
    return a


def main():
    os.chdir(ROOT);os.environ['PYTHONPATH']=os.pathsep.join((str(ROOT),str(HERE),os.getenv('PYTHONPATH','')))
    stage_4070(Path('C:/Robotics/Lift-the-curtain'),Path('C:/Robotics/FALCON-upstream'))
    cases=jobs();queue=plan()
    assert 'passage_odometry' in (HERE/'sim5090_ordinary_feedback.py').read_text()
    assert sha(HERE/'recovery_governor.py')==read(DATA/'a_S1/registration.json')['code']['recovery_governor.py']
    for key in ['a_S1','a_S4']:
        assert read(ROOT/'outputs/coupled_v3_analysis'/key/'interaction.json')['bilateral_10mm']
    pre={k:dict(parameters=cases[k],id=physical(cases[k])['physical_config_id']) for k in queue+['a_S1','a_S4']}
    assert all(r['parameters']['split'] in ('train','validation') for r in pre.values())
    path=DATA/'dev_plan.json'
    if not path.exists():write(path,pre)
    elif read(path)!=pre:raise RuntimeError('plan identity changed')
    print('Plan:',queue,flush=True)
    for name in queue:
        if (DATA/name).exists():
            print('Retained prior attempt',name,flush=True);continue
        if name.endswith('_ref'):
            probe=DATA/name[:-4]/'native'
            if not (probe/'core_trial_result.json').exists() or not read(probe/'core_trial_result.json')['probe_complete']:
                print('No completed probe to reference',name,flush=True);continue
        launch(name)
        result=read(DATA/name/'finished.json')
        if not result.get('summary',{}).get('native_physics_steps'):
            run=DATA/name
            text=(run/'worker.log').read_text(errors='replace')[-4000:] if (run/'worker.log').exists() else ''
            if 'MemoryError' in text or 'out of memory' in text.lower() or 'Resource' in text or result.get('exception'):
                raise RuntimeError('Review shared environment fault: '+name)
        if (DATA/'pause_requested').exists():break

if __name__=='__main__':main()
