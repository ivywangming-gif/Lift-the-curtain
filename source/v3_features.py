"""Replay a frozen, causal R2-M encoder. Never pass an outcome to the encoder."""
from pathlib import Path
import numpy as np
from recovery_launcher import BASE, ROOT, LIB, read, write, sha
from sim5090_core_v4_dataset import load_chunks,causal_history
from sim5090_core_v4_online import CausalFeatureStream
from sim5090_falcon_foundation import ArmKinematics
from lift_curtain.control.falcon_contract import (OFFICIAL_POLICY_JOINT_ORDER as JOINTS,
    JOINT_KP,JOINT_KD,JOINT_EFFORT_LIMIT,JOINT_POS_LOWER,JOINT_POS_UPPER,DEFAULT_JOINT_POS)

DATA=ROOT/'outputs/coupled_v3_dev'
OUT=ROOT/'outputs/coupled_v3_analysis'
INHERITED='bare_v3 paired_bare_v3 s4_v3 paired_s4_v3 s5_v3 s6_v3 repeat_s6_v3 s1_final_v3 s2_final_v3'.split()

def locate(name):return (BASE if name in INHERITED else DATA)/name/'native'

def frozen_save(path,**content):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(content) or any(not np.array_equal(z[k],v) for k,v in content.items()):
                raise ValueError('Version collision '+str(path))
    else:
        with path.open('xb') as f:np.savez_compressed(f,**content)

def prove(tag,a,b,tol=2.e-6):
    diff=float(np.max(abs(a-b)))
    if not np.isfinite(diff) or diff>tol:raise ValueError(f'{tag}: {diff}')
    return diff

def replay(name):
    run=locate(name);dst=OUT/name
    p=read(run.parent/'protocol.json');bank=read(BASE/'inputs/bank.json')
    assert p['recovery_governor']=='COUPLED_V3' and not p.get('core_online_controller')
    assert sha(bank['urdf'])==bank['urdf_sha256']
    m=read(run/'recovery_metrics.json');trial=read(run/'core_trial_result.json')
    assert m['transport_updates']==0 and trial['probe_complete']
    idx,y,_=load_chunks(run,'legal_proprio_200hz');x=dict(np.load(run/'control_50hz.npz'))
    order=[list(JOINTS).index(j) for j in idx['joint_names']];back=np.argsort(order)
    k=(y['step']-1)//4;assert np.array_equal(k,y['reference_update'])
    assert np.array_equal(x['step'],4*np.arange(len(x['step'])))
    assert np.array_equal(y['step'],np.arange(1,4*len(x['step'])+1))
    active=np.flatnonzero(y['phase']=='ADVANCE');a=active[0];b=active[-1]+1
    assert np.array_equal(active,np.arange(a,b)) and b==trial['observation_cutoff_step']
    assert y['time'][a]==(a+1)*.005 and not y['candidate'][active].any() and y['valid'][active].all()
    assert not y['base_command'][active].any() and not x['walk'][k[active]].any()
    checks={}
    checks['cmd_all']=prove('cmd',y['q_cmd'],x['cmd'][k][:,order],0.)
    checks['ref']=prove('actual_ref',y['upper_ref'][active],x['ref'][k[active]],0.)
    checks['feedback']=prove('q',x['q'][1:],y['q'][3:-1:4,back])
    checks['prior']=prove('prior',x['previous_cmd'][1:],x['cmd'][:-1],0.)
    kp,kd,lim=[np.array(t,dtype=np.float32)[order] for t in (JOINT_KP,JOINT_KD,JOINT_EFFORT_LIMIT)]
    # At physics sample n the implicit motor estimate used pre-integration feedback n-1.
    effort=np.clip(kp*(y['q_cmd'][active]-y['q'][active-1])-kd*y['qdot'][active-1],-lim,lim)
    checks['pd_Nm']=prove('effort',effort,y['effort'][active],3.e-5)
    ticks=np.arange(a//4,b//4+1)
    checks['raw_residual']=prove('residual',np.clip(.25*x['action'][:,15:],-.12,.12),x['residual'])
    q0=np.asarray(DEFAULT_JOINT_POS,dtype=np.float32)+.25*np.clip(x['action'],-100,100)
    prev=x['previous_cmd'][:,15:];q0[:,15:]=prev+np.clip(x['ref']+x['residual']-prev,-.01,.01)
    reason=next(i['reason'] for i in read(run/'standing_result.json')['dock_events'] if i['previous']=='extend' and i['phase']=='retract')
    if reason=='BIMANUAL_UNLOAD':
        for i in range(b//4,b//4+4):
            delta=x['ref'][i]-x['ref'][i-1]
            o=((q0[i,15:]-prev[i])*delta<0)&(abs(delta)>1.e-5)
            q0[i,15:][o]=prev[i][o]
    q0=np.clip(q0,JOINT_POS_LOWER,JOINT_POS_UPPER)
    checks['control_chain']=prove('target',x['cmd'][a//4:],q0[a//4:])
    # Nominal open-loop continuation, derived anew at every step without reading any later state.
    duration=read(run/'path_timing_contract.json')['duration_s'];path=np.array(p['joint_reference_path'])
    u=np.clip(x['progress'][k[active],:,None]+np.array([.1,.25,.5])/duration,0,1)*(len(path)-1)
    refplan=np.stack([np.interp(u[:,i//7],np.arange(len(path)),col) for i,col in enumerate(path.T)],axis=-1)
    checks['plans']=prove('nominal plan',y['planned_upper'][active],refplan)
    meta=causal_history({'run':str(run)},dst)
    z=dict(np.load(meta['observations_path']));names=z['feature_names'];groups=z['feature_groups']
    assert len(names)==241 and len(set(names))==241
    enc=CausalFeatureStream(names,groups,idx['joint_names'],ArmKinematics(bank['urdf']),{'fixed_tip_offsets_m':p['fixed_tip_offsets_m']})
    keys='step phase own_pose fk q qdot q_cmd upper_ref imu_ang_vel gravity own_velocity own_height base_command candidate valid'.split()
    hist=[];times=[]
    for j,i in enumerate(active):
        row={field:y[field][i] for field in keys}
        row.update(effort=effort[j],planned_upper=refplan[j])
        vec=enc.observe(row)
        if vec is not None:hist.append(vec);times.append(y['time'][i])
    checks['online_offline']=prove('encoder',z['observations'],np.stack(hist),3.e-5)
    assert np.array_equal(times,z['timestamps'])
    assert not np.ptp(z['observations'][:,-8:],axis=0).any()
    # Keep the full applied-action stream separate. No elapsed/time-to-stop, event or phase token beyond ADVANCE is exported.
    ix=np.unique(k[active]);clk=dst/'executed_50hz.npz'
    frozen_save(clk,step=x['step'][ix],q_cmd=x['cmd'][ix],raw_action=x['action'][ix],bounded_residual=x['residual'][ix],
        effective_residual=x['cmd'][ix,15:]-x['ref'][ix],upper_reference=x['ref'][ix],progress=x['progress'][ix],joints=np.asarray(JOINTS))
    fk=np.einsum('nij,nhj->nhi',y['own_pose'][active,:3,:3],y['fk'][active])+y['own_pose'][active,None,:3,3]
    vel=np.diff(fk,axis=0,prepend=fk[:1])/.005
    q=y['q'][active][:,back];cmd=y['q_cmd'][active][:,back];err=(cmd-q)[:,15:].reshape(-1,2,7)
    rms=np.sqrt(np.mean(err**2,axis=-1));load=np.max(abs(effort[:,back][:,15:]/np.array(JOINT_EFFORT_LIMIT)[15:]).reshape(-1,2,7),axis=-1)
    residual=abs(x['residual'][k[active]]).reshape(-1,2,7).max(-1)
    force=m.get('first_rigid_hand_force_s');t=y['time'][active];ticks20=t[::10]
    out=dict(id=name,controller_end=reason,model_commit=None,early_stop_credit=False,raw=str(run),
        history=meta,executed_50hz_sha256=sha(clk),checks=checks,first_20hz_s=times[0],last_20hz_s=times[-1],
        cutoff_s=b*.005,samples=len(hist),n200=len(t),first_rigid_s=force,
        rigid_frames=int(sum(ticks20>=force-1e-7)) if force else None,
        remaining_200hz_ticks=int(b-round(times[-1]*200)),first_risk=m.get('first_risk_s'),
        last_rigid_s=m.get('last_rigid_hand_force_s'),separated_s=m.get('separated_after_s'),
        ref_fraction=x['progress'][ix[-1]].tolist(),peak_forward_mm=(1000*(fk[:,:,0]-fk[:1,:,0]).max(0)).tolist(),
        rms_peak=rms.max(0).tolist(),effort_peak=load.max(0).tolist(),residual_peak=residual.max(0).tolist(),
        velocity_last20=vel[::10][-1,:,0].tolist(),velocity_last200=vel[-1,:,0].tolist(),
        peak_qdot_arm=abs(y['qdot'][active][:,back][:,15:]).reshape(-1,2,7).max((0,2)).tolist(),
        advance_recovered=m['new_kinematic_recovery'],release=m['release_certified'])
    frozen_save(dst/'signals.npz',time=t,velocity=vel[:,:,0],fk=fk[:,:,0],rms=rms,effort=load,residual=residual,
        progress=x['progress'][k[active]],qdot=y['qdot'][active][:,back][:,15:],q_cmd=cmd[:,15:])
    write(dst/'timing.json',out)
    print(name,len(hist),out['controller_end'],out['rigid_frames'],out['last_20hz_s'],out['checks'],flush=True)
    return out

if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or INHERITED+['empty']:replay(name)
