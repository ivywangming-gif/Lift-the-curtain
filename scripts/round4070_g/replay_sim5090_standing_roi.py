"""Depth/FK replay on retained onboard frames, not a new dynamics trial."""
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_standing_surface import tracked_plane_mask,visible_plane
from sim5090_rgbd_self_mask import EncoderSelfMask

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'


def main():
    run=OUT/'queue/standing_v58_E3_rgbd_tracked_dock';config=read(run/'run_config.json')
    self_mask=EncoderSelfMask(read(config['foundation_bank']),ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
    paths=sorted((run/'rgbd_frames').glob('*.npz'));first=np.load(paths[0])
    plane=visible_plane(first['depth_m'],first['intrinsic'],first['camera_to_robot'],first['mask'])
    odom=first['robot_to_odometry'];rotation=odom[:3,:3];translation=odom[:3,3]
    point=rotation@plane['point']+translation;normal=rotation@plane['normal']
    y,x=np.where(first['mask'] & np.isfinite(first['depth_m']));d=first['depth_m'][y,x];k=first['intrinsic'];extrinsic=first['camera_to_robot']
    camera=np.c_[(x-k[0,2])*d/k[0,0],(y-k[1,2])*d/k[1,1],d];robot=camera@extrinsic[:3,:3].T+extrinsic[:3,3]
    observed=robot@rotation.T+translation;bounds=np.array([observed.min(0),observed.max(0)])
    last_step=int(first['physics_step']);rows=[]
    for path in paths[1:]:
        z=np.load(path);odom=z['robot_to_odometry'];step=int(z['physics_step'])
        if step-last_step>40:
            rows.append(dict(frame=path.stem,valid=False,reason='RELOCALIZATION_REQUIRED_NOT_FABRICATED',source_sha256=sha(path)));continue
        p=odom[:3,:3].T@(point-odom[:3,3]);n=odom[:3,:3].T@normal
        mask=tracked_plane_mask(z['depth_m'],z['intrinsic'],z['camera_to_robot'],p,n,
            region_robot_to_frame=odom,region_bounds_m=bounds)
        if mask is not None:
            joints=dict(zip(z['joint_names'].tolist(),z['joint_pos'].tolist()))
            mask,removed=self_mask(z['depth_m'],z['intrinsic'],z['camera_to_robot'],mask,joints)
            fitted=visible_plane(z['depth_m'],z['intrinsic'],z['camera_to_robot'],mask)
        else:fitted=None;removed=0
        rows.append(dict(frame=path.stem,valid=fitted is not None,pixels=0 if mask is None else int(mask.sum()),
            robot_pixels_removed=removed,source_sha256=sha(path)))
        if fitted is not None:
            point=odom[:3,:3]@fitted['point']+odom[:3,3];normal=odom[:3,:3]@fitted['normal'];last_step=step
    result=dict(schema='SIM5090_POSTRUN_ROI_DEPTH_REPLAY_V63',real_source_frames=len(paths),
        subsequent_frames=len(rows),valid_subsequent_frames=sum(r['valid'] for r in rows),
        initial_detected_observed_odometry_bounds_m=bounds.tolist(),rows=rows,
        initial_frame_sha256=sha(paths[0]),new_native_calls=0,
        limitation='Saved RGB-D depth/encoder replay only. No new robot actuation, autonomous docking or deployment wall-clock latency certification. Initial ROI comes only from the retained real DINO/SAM mask; no hidden geometry.')
    write(REPORT/'RGBD_ROI_REPLAY_V63.json',result);print('actual-frame ROI replay',result['valid_subsequent_frames'],len(rows))


if __name__=='__main__':main()
