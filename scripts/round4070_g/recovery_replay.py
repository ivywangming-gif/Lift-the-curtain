"""Teacher-forced diagnostic. End at the first changed command, never predict physics."""
from pathlib import Path
import argparse
from types import SimpleNamespace

import numpy as np

from lift_curtain.control.falcon_contract import JOINT_EFFORT_LIMIT, OFFICIAL_POLICY_JOINT_ORDER
from run_sim5090_v1 import read, write
from audit_sim5090_expa_infrastructure_closure import load_chunks
from sim5090_falcon_foundation import ArmKinematics
from recovery_governor import CoupledGovernor


def replay(run):
    x=dict(np.load(run/'control_50hz.npz'))
    cfg=read(run/'run_config.json')
    p=read(cfg['standing_protocol'])
    kin=ArmKinematics(read(cfg['foundation_bank'])['urdf'])
    path=np.asarray(p['joint_reference_path'])
    offsets=np.asarray(p['fixed_tip_offsets_m'])
    def points(q):
        out=[]
        joints=dict(zip(OFFICIAL_POLICY_JOINT_ORDER[15:],q))
        for h,s in enumerate(('left','right')):
            tr=kin.pose(s+'_rubber_hand',joints)
            out.append(tr[0,3]+tr[0,:3]@offsets[h])
        return np.asarray(out)
    def at(value):
        j=min(int(value*(len(path)-1)),len(path)-2)
        a=value*(len(path)-1)-j
        return path[j]*(1-a)+path[j+1]*a
    y=load_chunks(run/'legal_proprio_200hz/index.json')
    dt=.02/read(run/'path_timing_contract.json')['duration_s']
    controller=CoupledGovernor()
    report=dict(run=run.name,scope='first changed reference only, no post-intervention prediction')
    start=np.flatnonzero(x['phase']=='extend')[0]
    err=np.sqrt(np.mean((x['previous_cmd'][:,15:]-x['q'][:,15:]).reshape(-1,2,7)**2,axis=2))
    for k in range(start,len(x['t'])):
        if x['phase'][k-1]!='extend' and k>start:break
        q=x['ref'][k-1]
        v=(points(at(min(1.,x['progress'][k-1,0]+dt)))-points(q))/.02
        actual=x['legal_velocity'][k]@y['own_pose'][k*4-1,:3,0]
        gap=np.abs(q+x['residual'][k-1]-x['previous_cmd'][k,15:]).reshape(2,7).max(1)
        load=(np.abs(x['applied_prior'][k])/JOINT_EFFORT_LIMIT)[15:].reshape(2,7).max(1)
        scale,release=controller.update(x['progress'][k-1],err[k]-err[start],load,v,actual,gap)
        if scale<1 or release or x['phase'][k]!='extend' or x['frozen'][k].any():
            report.update(time=float(x['t'][k]),measured=actual.tolist(),requested=v.tolist(),
                          scale=scale,release=release,cmd_gap=gap.tolist(),risk=controller.risk.tolist(),
                          original_phase=str(x['phase'][k]),original_frozen=x['frozen'][k].tolist())
            break
    write(run/'governor_replay.json',report)
    print(report)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('runs',nargs='+',type=Path)
    for run in a.parse_args().runs:replay(run)
