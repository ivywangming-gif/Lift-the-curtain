"""Read-only historical passage / ankle audit; derived files only."""
import hashlib,json,sys,urllib.request,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER,OFFICIAL_TO_ISAACLAB,ISAACLAB_TO_OFFICIAL
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def main():
    old=OUT.parent/'sim5090_v2/g1/paired_confirm185_open_s1_recovery1/candidate_branches/right'
    z=np.load(old/'followup_synchronized_bilateral.npz');result=read(old/'followup_result.json')
    hist=dict(episode=str(old),source_hashes={n:sha(old/n) for n in ['followup_action_frozen.json','followup_result.json','episode_labels_paired_audit_v1.json','followup_synchronized_bilateral.npz','followup_synchronized_cloth.npz','run_config.json','effective_scene.json']},action=read(old/'followup_action_frozen.json'),independent_label=read(old/'episode_labels_paired_audit_v1.json'),steps=result['actual_physics_steps'],seconds=float(z['physics_time_s'][-1]-z['physics_time_s'][0]),initial_root=z['root'][0].tolist(),final_root=z['root'][-1].tolist(),command_min=z['velocity_command'].min(0).tolist(),command_max=z['velocity_command'].max(0).tolist(),max_tilt=result['max_tilt_rad'],final_speed=result['final_planar_speed_mps'],whole_body_clearance_observed=result['whole_body_clearance_observed'],actual_min_x=result['actual_collider_support']['min_world_x_m'],limitations=['Historical external P control reads native root pose, evaluated oracle side offsets, no side walls; not deployable RGBD control.','Historical branch starts from explicit restored probe terminal state; physical13.82s followup is separate from original probe.','Historical success is not a new experiment; no inference that new long/right corridor has passed.'])
    write(REP/'HISTORICAL_PASSAGE_EXECUTOR_AUDIT_V34.json',hist)
    url='https://raw.githubusercontent.com/unitreerobotics/unitree_rl_gym/main/resources/robots/g1_description/g1_29dof_rev_1_0.urdf'
    target=OUT/'official_g1_29dof_rev_1_0_20261201.urdf'
    if not target.exists():target.write_bytes(urllib.request.urlopen(url,timeout=30).read())
    official=ET.parse(target);motor={j.attrib['name']:j.find('limit').attrib for j in official.findall('joint') if j.find('limit') is not None}
    p=OUT/'ordinary_skills_queue/ordinary_v28_rgbd_right_then_short_pass_s7356'
    names=read(OUT/'standing_native_tip_initial_v65.json')['joint_names'];j=names.index('right_ankle_roll_joint')
    files=sorted((p/'proprio_200hz').glob('chunk*.npz'));arrays={}
    for f in files:
        a=np.load(f)
        for k in ['step','time','q','qdot','q_cmd','effort','action','root','gravity','base_command']:
            arrays.setdefault(k,[]).append(a[k])
    a={k:np.concatenate(v) for k,v in arrays.items()};t=a['time'];q=a['q'][:,0,j];qd=a['qdot'][:,0,j];fd=np.r_[np.nan,np.diff(q)/np.diff(t)]
    i=int(np.argmax(abs(qd)));w=abs(t-t[i])<=.10
    # Actor outputs are official policy order; state/PD readback is Isaac order.
    jo=OFFICIAL_POLICY_JOINT_ORDER.index('right_ankle_roll_joint')
    events=[]
    for x in np.where(w)[0]:events.append(dict(step=int(a['step'][x]),time_s=float(t[x]),q_rad=float(q[x]),qdot_native_rad_s=float(qd[x]),qdot_backward_difference_rad_s=float(fd[x]),q_cmd_rad=float(a['q_cmd'][x,0,j]),applied_effort_nm=float(a['effort'][x,0,j]),actor_action_official=float(a['action'][x,0,jo]),root=a['root'][x,0].tolist(),gravity=a['gravity'][x,0].tolist(),body_command=a['base_command'][x,0].tolist()))
    audit=dict(episode=str(p),joint='right_ankle_roll_joint',official_url=url,official_urdf_sha256=sha(target),official_limit=motor['right_ankle_roll_joint'],actual_native_motor_readback=read(p/'native_motor_limit_readback.json'),solver_readback=read(p/'solver_parameter_readback.json'),event=read(p/'joint_failure_events.json'),native_peak_rad_s=float(qd[i]),fd_at_peak_rad_s=float(fd[i]),peak_time_s=float(t[i]),contact_evidence=read(p/'native_contact_audit.json'),raw200hz_window=events,source_hashes={str(f.relative_to(ROOT)):sha(f) for f in files},interpretation='A real native solver velocity-limit protection event, not dismissed as a read error. Position differences estimate interval-average velocity, not instantaneous end-step velocity. Low tilt and stable preceding motion do not establish absence of joint transient; foot force was not recorded in this run. Preserve37rad/s guard and33.3rad/s solver readback; no limit increase. Original actor separately testable without resuming failed upper pilot.')
    write(REP/'RIGHT_ANKLE_NATIVE_LIMIT_AUDIT_V34.json',audit)
    print('historical13.82s true followup; ankle',audit['native_peak_rad_s'],'fd',audit['fd_at_peak_rad_s'],'official',audit['official_limit'])
if __name__=='__main__':main()
