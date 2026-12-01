"""Append owner-requested wall/knee/feedback tasks, never replay old IDs."""
import copy,json,sys,hashlib
from pathlib import Path
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_falcon_foundation import ArmKinematics
from run_sim5090_ordinary_skills_queue import register,OUT

def main():
    initial=read(OUT/'standing_native_tip_initial_v65.json');bank=read(OUT/'foundation_reference_bank_v2.json')
    kin=ArmKinematics(bank['urdf']);j=dict(zip(initial['joint_names'],initial['q']))
    from scipy.spatial.transform import Rotation
    root=np.asarray(initial['root_state']);rot=Rotation.from_quat(root[[4,5,6,3]]).as_matrix()
    knees=[(rot@kin.pose(side+'_knee_link',j)[:3,3]+root[:3]).tolist() for side in ('left','right')]
    bottom=float(np.mean(np.asarray(knees)[:,2]))
    if not .30<bottom<.65:raise ValueError(('Measured knee height outside intended construction',bottom))
    base=read(ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs/BI_A01_BASIC_CLOTH.json')
    knee=copy.deepcopy(base);s=knee['scene_config'];g=s['geometry'];g['bottom_z_m']=bottom;g['height_m']=2.02-bottom;g['rows']=round(g['height_m']/(2/32))+1
    s['diagnostic_short_curtain']=True;s['diagnostic_knee_curtain_v34']=True
    s['knee_construction_evidence']=dict(initial_state_sha256=sha(OUT/'standing_native_tip_initial_v65.json'),urdf_sha256=bank['urdf_sha256'],knee_origins_world_m=knees,method='Actual recorded standing q/root transformed encoder knee-link FK; fixed knee collision geometry available in native library; lower edge at mean knee pivot height',native_library_sha256=bank['native_library_sha256'])
    s['physical_config_id']=knee['physical_config_id']=hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()[:16]
    write(OUT/'ordinary_knee_curtain_v34.json',knee)
    ref=read(OUT/'ordinary_protocol_v28_timed_005.json')
    common=copy.deepcopy(read(OUT/'ordinary_rolling_request_v33.json')['jobs'][0])
    common.update(ordinary_test='side',foundation_contact='normal',cloth_stand_off_m=1.1,episode_s=80.,controlled_initialization=False,requires_acceptance=[],rgbd_config=str(OUT/'standing_rgbd_v1.json'),side='right')
    jobs=[]
    for kind,side,guard in [('long','center','absolute_world_v1'),('long','center','ordinary_known_cloth_diagnostic_v34'),('knee','center','ordinary_known_cloth_diagnostic_v34'),('knee','right','ordinary_known_cloth_diagnostic_v34'),('long','right','ordinary_known_cloth_diagnostic_v34')]:
        p=copy.deepcopy(ref);p.update(schema='ORDINARY_VISIBLE_WALL_FEEDBACK_V34',feedback_passage_v34=True,normal_gait_navigation=True,isolated_stationary_contact=False,normal_speed_mps=.25,walk_observation_transition_s=0.,side_then_pass=True,controlled_side_initialization=False,hand_speed_policy=guard,passage_side=side,position_kp=.9,velocity_kd=.15,velocity_ff_mps=.08,yaw_kp=1.2,yaw_rate_kd=.15,heading_rate_cap_rad_s=.2,goal_behind_visible_plane_m=.95,arrival_tolerance_m=.065,brake_deceleration_mps2=.6,owner_authorization='2026-12-01 pasted request 88c739e1: known ordinary software-only passage; extra hand speed gates may be diagnostic; native motor/rigid/deformable/stability guards retained',walking_upper_reference=ref['initial_upper_reference'])
        name='ordinary_v34_'+kind+'_'+side+('_strict' if guard=='absolute_world_v1' else '')+'_s7362'
        path=OUT/(name+'_protocol.json');write(path,p)
        job=copy.deepcopy(common);job.update(id=name,standing_protocol=str(path))
        if kind=='knee':job['scene_config']=str(OUT/'ordinary_knee_curtain_v34.json')
        jobs.append(job)
    request=dict(jobs=jobs,reason='Owner request: four visible-colliding-wall ordinary/knee center/RGBD-right tasks plus matched strict speed gate control. Original ONNX+frozen bent elbows; uniform RGBD/own-odom feedback; no PPO or labels. Knee from recorded standing FK, unchanged material. Independent jobs; bounded80s native; no replay IDs.')
    write(OUT/'ordinary_feedback_request_v34.json',request)
    manifest=register(jobs,request['reason'],rolling=True)
    print(manifest['manifest_path'])
if __name__=='__main__':main()
