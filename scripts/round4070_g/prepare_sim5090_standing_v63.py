"""Finite owner-requested repair batch; no new method, policy or old ledger reset."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from run_sim5090_v1 import ROOT,read,write,sha
from analyze_sim5090_foundation import load_raw
from sim5090_falcon_foundation import ArmKinematics
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER,JOINT_POS_LOWER,JOINT_POS_UPPER
from register_sim5090_standing import append_batch
from register_sim5090_standing_v57 import job
from run_sim5090_falcon_skill_queue import OUT,HERE


def prepare():
    protocolpath=OUT/'standing_protocol_v7_aligned.json'
    if protocolpath.exists():return protocolpath
    previous=read(OUT/'standing_protocol_v6_controlled_stance.json');initial=read(OUT/'standing_flexed_initial_v61.json')
    bank=read(OUT/'foundation_reference_bank_v2.json');kin=ArmKinematics(bank['urdf'])
    library=read(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
    rootrot=Rotation.from_quat(np.asarray(initial['root_state'])[[4,5,6,3]]).as_matrix()
    actual=dict(zip(initial['joint_names'],initial['q']));offsets=[];fits=[]
    for h,side in enumerate(('left','right')):
        vertices=np.asarray(next(p for p in library['parts'] if p['body_name']==side+'_rubber_hand')['vertices_body_m'])
        offsets.append(vertices[vertices[:,0]>.12].mean(0))
    for which,x,elbow in [('initial',.400,.85),('extended',.534,.23)]:
        fitrefs=[];fitrows=[]
        for h,side in enumerate(('left','right')):
            names=OFFICIAL_POLICY_JOINT_ORDER[15+7*h:22+7*h]
            source=np.asarray(previous[which+'_upper_reference'][h*7:7*h+7])
            bias=np.asarray([actual[n] for n in names])-np.asarray(initial['upper_reference'][h*7:h*7+7])
            target=np.array([x,.20 if h==0 else -.20,.34])
            old=kin.pose(side+'_rubber_hand',actual)
            desiredrot=rootrot@old[:3,:3]
            # Remove the observed yaw from the reference hand orientation,
            # retaining its original pitch/roll; no root state is edited.
            yaw=Rotation.from_matrix(desiredrot).as_euler('xyz')[2]
            desiredrot=Rotation.from_euler('z',-yaw).as_matrix()@desiredrot
            def pose(v):
                q=dict(actual);q.update(zip(names,v+bias));return kin.pose(side+'_rubber_hand',q)
            def error(v):
                t=pose(v);p=rootrot@(t[:3,3]+t[:3,:3]@offsets[h]);r=rootrot@t[:3,:3]
                return np.r_[35*(p-target),.12*Rotation.from_matrix(desiredrot.T@r).as_rotvec(),.1*(v-source),.3*(v[3]-elbow)]
            lo=JOINT_POS_LOWER[15+7*h:22+7*h]+.04;hi=JOINT_POS_UPPER[15+7*h:22+7*h]-.04
            fit=least_squares(error,np.clip(source,lo+.001,hi-.001),bounds=(lo,hi),max_nfev=450)
            t=pose(fit.x);p=rootrot@(t[:3,3]+t[:3,:3]@offsets[h])
            if not fit.success or np.linalg.norm(p-target)>.004:raise RuntimeError('NO_ALIGNED_FK_REFERENCE')
            fitrefs.extend(fit.x);fitrows.append(dict(side=side,predicted_fixed_tip_relative_world=p.tolist(),target=target.tolist(),error_m=float(np.linalg.norm(p-target)),policy_tracking_bias_assumption_rad=bias.tolist()))
        previous[which+'_upper_reference']=fitrefs;fits.append(dict(which=which,rows=fitrows))
    previous.update(schema='SIM5090_STANDING_PROTOCOL_V7_ALIGNED_LOAD_RELEASE',parent_protocol_sha256=sha(OUT/'standing_protocol_v6_controlled_stance.json'),
        fixed_tip_offsets_m=np.asarray(offsets).tolist(),consistent_initial_height=True,controlled_load_release=True,
        walking_brake_before_nearfield_gap_m=.24,
        alignment='Upper FK references compensate recorded yaw/waist and measured tracking bias; predicted feasibility only. No root orientation or height editing.',
        offline_fit=fits,initial_pose_source_sha256=sha(OUT/'standing_flexed_initial_v61.json'),no_PPO=True)
    write(protocolpath,previous);return protocolpath


def register():
    path=OUT/'skill_queue_v63.json'
    if path.exists():return read(path)
    protocol=prepare();prior=read(OUT/'skill_queue_v62.json')
    base=deepcopy(next(j for j in prior['jobs'] if j['id']=='standing_v61_E5_nowall_control'))
    base.pop('requires_standing_motion_jobs',None)
    jobs=[job(base,'standing_v63_E1_aligned_empty',7200,test='reach',protocol=protocol,kind='empty',stand_off=.50,episode_s=42.,rate=.15)]
    m=append_batch(jobs,'Owner current repair instruction: one original-FALCON empty calibration of yaw/waist-compensated fixed-tip references and consistent0.77height; no contact, no PPO. Follow actual audit before matched contact. Zero-step signature circuit breaker and CLI preflight required.')
    snapshot=Path(m['source_snapshot'])
    for name in ('sim5090_standing_preflight.py',):
        (snapshot/name).write_bytes((HERE/name).read_bytes())
    m['sources']={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()}
    m['startup_preflight_required']=True;m['zero_step_circuit_breaker']=True
    m['owner_current_bounded_window']=dict(previous_ceiling=163,max_additional_native=16,planned_physics=12,conditional_fix=2,render_allowance=2,registered_now=1,PPO_added=0)
    write(path,m);return m


if __name__=='__main__':
    m=register();print(m['schema'],m['jobs'][-1]['id'])
