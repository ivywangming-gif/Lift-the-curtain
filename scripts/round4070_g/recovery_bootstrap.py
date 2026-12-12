"""Bootstrap isolated 4070 inputs, using either the delivered bent stance or a new Native stance."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from recovery_launcher import stage_4070,BASE,HERE,ROOT
from recovery_prepare import build,template
from run_sim5090_v1 import read,sha,write


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--old',type=Path,default=Path('C:/Robotics/Lift-the-curtain'))
    p.add_argument('--upstream',type=Path,default=Path('C:/Robotics/FALCON-upstream'))
    p.add_argument('--record-new-stance',action='store_true')
    p.add_argument('--output',type=Path,default=BASE/'inputs')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    os.chdir(ROOT)
    os.environ['PYTHONPATH']=os.pathsep.join((str(ROOT),str(HERE),os.getenv('PYTHONPATH','')))
    stage_4070(args.old,args.upstream)
    BASE.mkdir(parents=True,exist_ok=True)
    bent=BASE/'bent'
    if args.record_new_stance:
        if bent.exists() or (BASE/'bent.json').exists():raise FileExistsError('Use a fresh replica')
        write(BASE/'bent.json',template()['initial_upper_reference'])
        cmd=[sys.executable,'-u',str(HERE/'sim5090_falcon_skills.py')]
        cmd+='--mode eval --num-envs 1 --fixed-height --height 0.77 --official-upper-residual --record --seed 8501 --solver-position-iterations 32 --solver-velocity-iterations 8 --sim-velocity-scale 0.9 --upper-target-rate 0.5 --disable-periodic-stack-dump --episode-s 11 --task empty'.split()
        cmd+=['--bent-seed',str(BASE/'bent.json'),'--run-root',str(bent)]
        subprocess.run(cmd,check=True)
    else:
        expected=read(BASE/'bent_sha256.json')
        for filename in ('native_states.npz','telemetry.json','final_physics_state.json'):
            if sha(bent/filename)!=expected[filename]:raise ValueError('Bent stance hash mismatch')
    build(args.output,args.upstream/'humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf',bent)


if __name__=='__main__':main()
