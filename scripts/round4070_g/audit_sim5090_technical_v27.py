"""Original, unchanged raw state windows around protected failures."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from run_sim5090_v1 import ROOT,read,write,sha
from analyze_sim5090_foundation import load_raw
from lift_curtain.control.falcon_contract import JOINT_KP,JOINT_KD,OFFICIAL_POLICY_JOINT_ORDER
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def audit():
    ankles=[];hands=[]
    previous=read(REPORT/'TECHNICAL_FAILURE_AUDIT_V27.json') if (REPORT/'TECHNICAL_FAILURE_AUDIT_V27.json').exists() else {}
    for name in ('foundation_v22_joint_varied_force192','foundation_v22_joint192_mass097'):
        d=OUT/'queue'/name;raw=load_raw(d);events=read(d/'joint_failure_events.json');names=read(d/'native_contract.json')['joint_names']
        limits=read(d/'native_motor_limit_readback.json')
        for e in events:
            env=e['env'];j=names.index(e['joint']);i=int(np.argmin(abs(raw['step']-(e['physics_step']+1))))
            inds=np.arange(max(1,i-6),min(len(raw['step']),i+4));q=raw['q'][inds,env,j];dq=raw['qdot'][inds,env,j]
            dt=raw['time'][inds]-raw['time'][inds-1];fd=(q-raw['q'][inds-1,env,j])/dt
            official=list(OFFICIAL_POLICY_JOINT_ORDER).index(e['joint'])
            implicit_estimate=JOINT_KP[official]*(raw['q_cmd'][inds,env,j]-q)-JOINT_KD[official]*dq
            pre_step_estimate=JOINT_KP[official]*(raw['q_cmd'][inds,env,j]-raw['q'][inds-1,env,j])-JOINT_KD[official]*raw['qdot'][inds-1,env,j]
            ankles.append(dict(run=name,event=e,summary_sha256=sha(d/'summary.json'),native_limit_rad_s=limits['actual_joint_speed_limits_isaac'][env][j],
                guard_note='Original37rad/s motor contract; existing native guard uses1.01 tolerance=37.37, unchanged. Native solver limit tightened0.9 to33.3rad/s.',
                steps=raw['step'][inds].tolist(),time_s=raw['time'][inds].tolist(),q=q.tolist(),native_qdot=dq.tolist(),backward_difference=fd.tolist(),
                actor_joint_output=raw['action'][inds,env,official].tolist(),pd_target=raw['q_cmd'][inds,env,j].tolist(),
                applied_torque_proxy=raw['effort'][inds,env,j].tolist(),explicit_pd_estimate_only=implicit_estimate.tolist(),
                pre_step_pd_estimate_only=pre_step_estimate.tolist(),
                effort_alignment_note='IsaacLab implicit actuator applied_torque is a pre-solve PD proxy, not a measured native constraint impulse. Post-solve qdot may differ; both pre-step and post-step estimates retained.',
                episode_time_s=raw['episode_time'][inds,env].tolist(),
                reset_within_window=bool(np.any(np.diff(raw['episode_time'][inds,env])<0)),
                reset_warning='Training env resets after protected event; post-reset samples do not establish physical recovery.',
                root=raw['root'][inds,env].tolist(),ground_contact='Per-foot force/time not recorded in oldraw; cannot invent contact impulse cause',
                sources=read(d/'proprio_200hz/index.json')['chunks'],conclusion='Protected transient retained; pose difference not equal native solver velocity. Root cause unresolved, not evidence of severe whole-body instability. Candidate quarantined, original baseline independent.'))
    for name in ('foundation_v26_original_contact_normal_6300','foundation_v26_original_contact_normal_6301','foundation_v26_original_contact_heavy_6302','foundation_v26_original_contact_rigid_6303'):
        d=OUT/'queue'/name;raw=load_raw(d);r=read(d/'foundation_contact_result.json');s=r['failure_sample'];i=len(raw['step'])-1
        inds=np.arange(max(1,i-10),i+1);fd=np.diff(raw['palm'][inds,0],axis=0)/np.diff(raw['time'][inds])[:,None,None]
        hands.append(dict(run=name,physics_time_s=raw['time'][i],completed_step=s['completed_physics_step'],
            phase=(np.load(d/'foundation_contact_trace.npz')['phase'][-1]),
            source_velocity_point='Existing guard uses native rubber-hand LINK ORIGIN; loggedpalm velocity is convex-centroid v+omega cross r. Neither replaced.',
            guard_link_velocity=s['hand_velocity_mps'],centroid_velocity=raw['palm_velocity'][i,0].tolist(),
            centroid_position_difference_velocity=fd[-1].tolist(),root_velocity=raw['root'][i,0,7:10].tolist(),
            commands=raw['base_command'][inds,0].tolist(),upper_reference_change_max_rad=float(np.max(np.abs(np.diff(raw['upper_ref'][inds,0],axis=0)))),
            injected_force=raw['force_truth'][inds,0].tolist(),
            reference_retraction='No separate armretract reference. Bodyback triggers gait; cannot infer cloth rebound without true empty paired trial.',
            physical_result_sha256=sha(d/'foundation_contact_result.json')))
    result=dict(schema='SIM5090_TECHNICAL_FAILURE_AUDIT_V27',ankle_events=ankles,hand_failures=hands,
        no_protected_limits_changed=True,checkpoint192_quarantined=True)
    for key in ('installed_packages','physx_extensions'):
        if key in previous:result[key]=previous[key]
    limits_source=OUT/'ankle_usd_limits_v27.json'
    if limits_source.exists():result['actual_usd_limits_readback']=dict(path=str(limits_source),sha256=sha(limits_source),values=read(limits_source))
    write(REPORT/'TECHNICAL_FAILURE_AUDIT_V27.json',result)
    print('Saved',len(ankles),'ankle events',len(hands),'nearfield events')
if __name__=='__main__':audit()
