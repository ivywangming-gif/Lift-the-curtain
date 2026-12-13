"""Compare legal post-probe foot odometry by replay. Truth used only for final scoring."""
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from v3_features import locate,read,load_chunks,ArmKinematics,BASE,OUT,write

def chain(kin,link,joints):
    items=[]
    while link in kin.joints:
        j=kin.joints[link];items.append(j);link=j.find('parent').get('link')
    n=len(next(iter(joints.values())));R=np.tile(np.eye(3),(n,1,1));p=np.zeros((n,3))
    for j in reversed(items):
        o=j.find('origin')
        if o is not None:
            p+=R@np.fromstring(o.get('xyz','0 0 0'),sep=' ')
            R=R@Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
        if j.get('type')!='fixed':
            axis=np.fromstring(j.find('axis').get('xyz'),sep=' ')
            R=R@Rotation.from_rotvec(joints[j.get('name')][:,None]*axis).as_matrix()
    return R,p

def alt(y,names,start):
    kin=ArmKinematics(read(BASE/'inputs/bank.json')['urdf']);joints=dict(zip(names,y['q'][start:].T))
    g=y['gravity'][start:].astype(float);gyro=y['imu_ang_vel'][start:].astype(float)
    roll=np.arctan2(-g[:,1],-g[:,2]);pitch=np.arcsin(np.clip(g[:,0],-1,1));tilt=Rotation.from_euler('xyz',np.c_[roll,pitch,roll*0]).as_matrix()
    rate=(np.sin(roll)*gyro[:,1]+np.cos(roll)*gyro[:,2])/np.maximum(np.cos(pitch),.8)
    pose=y['own_pose'][start];yaw0=np.arctan2(pose[1,0],pose[0,0]);yaw=yaw0+np.r_[0,np.cumsum(rate[1:])*.005]
    R=Rotation.from_euler('z',yaw).as_matrix()@tilt
    centers=np.array([[-.05,.025,-.03],[-.05,-.025,-.03],[.12,.03,-.03],[.12,-.03,-.03]])
    feet=[]
    for side in ['left','right']:
        r,p=chain(kin,side+'_ankle_roll_link',joints);feet.append((p[:,None]+centers@r.transpose(0,2,1))@R.transpose(0,2,1))
    pts=np.concatenate(feet,axis=1);dz=pts[:,:,2]-pts[:,:,2].min(1,keepdims=True)
    weights=np.exp(-np.maximum(dz[1:],dz[:-1])/.003);weights/=weights.sum(1,keepdims=True)
    delta=np.sum(weights[:,:,None]*(pts[:-1]-pts[1:]),axis=1)
    return pose[:2,3]+np.vstack([np.zeros(2),delta[:,:2].cumsum(0)]),yaw

def audit(name):
    run=locate(name);idx,y,_=load_chunks(run,'legal_proprio_200hz');d=dict(np.load(run/'standing_trace.npz'))
    f=read(run/'feedback_navigation.json');r=read(run/'ordinary_skill_result.json');nav=read(run/'core_navigation_map.json')['map']
    if not f['records']:return
    start=np.flatnonzero(y['phase']=='REFERENCE_PASSAGE')[0];cap=int(nav['source_step'])-1
    estimate,angle=alt(y,idx['joint_names'],start)
    # Nothing above receives root truth. Use independent truth below only to score both estimates.
    xy=d['root'][:,:2];theta=Rotation.from_quat(d['root'][:,[4,5,6,3]]).as_euler('xyz')[:,2];pose=y['own_pose']
    a=np.arctan2(pose[:,1,0],pose[:,0,0]);off=theta[cap]-a[cap];R=Rotation.from_euler('z',off).as_matrix()[:2,:2]
    def world(x):return (x-pose[cap,:2,3])@R.T+xy[cap]
    target=f['records'][-1]['target_odom_m'];true_goal=world(target);translation=xy[-1]-true_goal
    stop=f['stop_window_records'][-1] if f.get('stop_window_records') else None
    nav_truth=dict(name=name,source_step=int(cap+1),world_goal=true_goal.tolist(),final_xy=xy[-1].tolist(),
        true_goal_error=translation.tolist(),true_goal_distance_m=float(np.linalg.norm(translation)),
        within_65mm=bool(np.linalg.norm(translation)<=.065),end_odom_error=(pose[-1,:2,3]-target).tolist(),
        max_abs_world_y_m=float(abs(xy[start:,1]).max()),brake_boundary_m=f['records'][-1]['braking_boundary_m'],
        settled=stop,passage=r['acceptance']['passage'],clearance_m=r['feedback_v34']['min_wall_aabb_clearance_m'],
        sidewall_contact_points=r['feedback_v34']['native_sidewall_contact_points'],end_yaw_rad=float(theta[-1]),
        last_2s_xy_span=np.ptp(xy[-400:],axis=0).tolist(),n_full_body_records=len(r['full_body_passage_records']))
    for key,est,yaw in [('executed',pose[start:,:2,3],a[start:]),('sole_replay',estimate,angle)]:
        error=world(est)-xy[start:];nav_truth[key]=dict(end_estimate_minus_true_m=error[-1].tolist(),
            rms_m=float(np.sqrt((error**2).sum(1).mean())),yaw_error_rad=float(yaw[-1]+off-theta[-1]))
    write(OUT/name/'navigation.json',nav_truth)
    print(name,'error',np.round(translation,3),'odom_error',np.round(pose[-1,:2,3]-target,3),'rms / end',[(round(nav_truth[k]['rms_m'],3),np.round(nav_truth[k]['end_estimate_minus_true_m'],3)) for k in ('executed','sole_replay')])
    return nav_truth
if __name__=='__main__':
    for case in sys.argv[1:]:audit(case)
