"""Small encoder-FK alignment before contact; frozen through interaction.

No simulator pose, collision geometry or cloth nodes are read here. This is
bounded reference initialization, not a post-contact hand synchronizer.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER,JOINT_POS_LOWER,JOINT_POS_UPPER


def trim_reference(skill,read_only=False):
    q=dict(zip(skill.robot.joint_names,skill.robot.data.joint_pos[0].detach().cpu().numpy()))
    poses=skill.encoder_poses();own=skill.odom.pose
    normal=np.asarray(skill.core_navigation_map['normal']);point=np.asarray(skill.core_navigation_map['point'])
    forward=own[:3,:3].T@(-normal);forward[2]=0.;forward/=np.linalg.norm(forward)
    tips=np.asarray([poses[s+'_rubber_hand'][:3,3]+poses[s+'_rubber_hand'][:3,:3]@skill.tip_offsets[h].cpu().numpy()for h,s in enumerate(('left','right'))])
    gaps=(tips@own[:3,:3].T+own[:3,3]-point)@normal
    delta=float((tips[0]-tips[1])@forward);height=float(tips[0,2]-tips[1,2])
    record=dict(time_s=skill.elapsed*skill.dt,legal_plane_projected_lr_m=delta,legal_height_difference_m=height,
                measured_encoder_tips_root_m=tips.tolist(),visible_gap_each_m=gaps.tolist(),truth_used=False)
    if read_only:return record
    if min(gaps)<.025:
        record['action']='NO_ADDITIONAL_ALIGNMENT_CLOSE_TO_VISIBLE_SURFACE';return record
    for h,side in enumerate(('left','right')):
        names=OFFICIAL_POLICY_JOINT_ORDER[15+7*h:22+7*h];actual=np.array([q[k]for k in names]);pose=poses[side+'_rubber_hand'];offset=skill.tip_offsets[h].cpu().numpy()
        sign=-1 if h==0 else 1
        target=tips[h]+sign*(np.clip(delta/2,-.008,.008)*forward+np.array([0.,0.,np.clip(height/2,-.004,.004)]))
        low=np.maximum(np.asarray(JOINT_POS_LOWER[15+7*h:22+7*h])+.03,actual-.04)
        high=np.minimum(np.asarray(JOINT_POS_UPPER[15+7*h:22+7*h])-.03,actual+.04)
        if np.any(high-low<1e-5):record['action']='NO_FIT_NEAR_EXISTING_JOINT_LIMIT';continue
        def residual(value):
            qm=dict(q);qm.update(zip(names,value));p=skill.kinematics.pose(side+'_rubber_hand',qm)
            return np.r_[10*(p[:3,3]+p[:3,:3]@offset-target),.25*Rotation.from_matrix(p[:3,:3]@pose[:3,:3].T).as_rotvec(),.15*(value-actual)]
        fitted=least_squares(residual,np.clip(actual,low+1e-8,high-1e-8),bounds=(low,high),max_nfev=15).x
        ix=slice(h*7,h*7+7);base=skill.core_trim_base[ix]
        lower=np.maximum(-.12,np.asarray(JOINT_POS_LOWER[15+7*h:22+7*h])+.03-base)
        upper=np.minimum(.12,np.asarray(JOINT_POS_UPPER[15+7*h:22+7*h])-.03-base)
        skill.core_trim_offset[ix]=np.clip(skill.core_trim_offset[ix]+.6*(fitted-actual),lower,upper)
    record.update(action='BOUNDED_PRECONTACT_REFERENCE_INITIALIZATION',offset_rad=skill.core_trim_offset.tolist())
    return record
