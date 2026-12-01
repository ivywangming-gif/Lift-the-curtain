"""Register actual V47 diagonal skill and same-start direct/old controls."""
import copy
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read,write,register
from prepare_sim5090_nudge import make_job

def job(tag,side,width,method,seed=7370,controlled=True):
    j=make_job(tag,side,width=width,control=controlled,nudge=method!='direct',seed=seed)
    path=j['standing_protocol'];p=read(path)
    p.update(protocol_revision='V47_VISIBLE_DIAGONAL_CONTACT_CONTINUOUS_SWEEP_HOLD',owner_authorization='2026-12-02 owner: diagonal contact, mirrored continuous sweep, hold through passage, same-condition A/B/C; original material and physical guards preserved',diagonal_contact_sweep_v47=method=='diagonal',nudge_forward_m=.16,nudge_lateral_m=.18,nudge_stand_off_m=.29,goal_behind_visible_plane_m=2.2,curriculum_relative_pointgoal_m=[2.2,0.],candidate_fraction=.5,require_active_side_v45=not controlled,side_arrival_tolerance_m=.03,nominal_methods_comparison=method)
    write(path,p);j.update(initial_pose=str(OUT/'ordinary_settled_bent_initial_v43.json')if controlled else str(OUT/'standing_native_tip_initial_v65.json'),cloth_stand_off_m=.36 if controlled else 1.1,episode_s=145.,requires_acceptance=[])
    return j

if __name__=='__main__':
    jobs=[job('v47_knee_control_'+side+'_diagonal_s7370',side,1.4,'diagonal')for side in ('right','left')]
    jobs += [job('v47_knee_control_right_'+method+'_s7370','right',1.4,method)for method in ('direct','old')]
    jobs += [job('v47_knee_w155_control_'+side+'_diagonal_s7370',side,1.55,'diagonal')for side in ('right','left')]
    request=OUT/'ordinary_diagonal_request_v47.json';write(request,dict(jobs=jobs,reason='Owner20261202 diagonal visible-plane contact + orientation sweep/hold; six implemented controlled trials, both hands and1.40/1.55m actual geometry, same-start direct/old controls; no PPO yet, no formal traversal labels.'))
    print(register(jobs,read(request)['reason'],rolling=True)['manifest_path'])
