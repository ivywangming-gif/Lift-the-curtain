"""Register the finite standing-workspace, RGB-D and hidden-wall revision."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from run_sim5090_v1 import ROOT,read,write,sha
from run_sim5090_falcon_skill_queue import OUT,HERE
from register_sim5090_standing import append_batch
from sim5090_falcon_foundation import ArmKinematics
from lift_curtain.control.falcon_contract import (
    OFFICIAL_POLICY_JOINT_ORDER,JOINT_POS_LOWER,JOINT_POS_UPPER,
)

SCENES=ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs'


def make_protocols():
    parent=OUT/'standing_protocol_v5_brake_measured.json'
    protocol=read(parent)
    bank=read(OUT/'foundation_reference_bank_v2.json')
    kin=ArmKinematics(bank['urdf'])
    initial=[]
    for hand,side in enumerate(('left','right')):
        names=OFFICIAL_POLICY_JOINT_ORDER[15+7*hand:22+7*hand]
        source=np.asarray(protocol['initial_upper_reference'][hand*7:(hand+1)*7],dtype=float)
        target=np.asarray([.34,.20 if hand==0 else -.20,.34])

        def palm(q):
            pose=kin.pose(side+'_rubber_hand',dict(zip(names,q)))
            return pose[:3,3]+pose[:3,:3]@bank['palm_offsets'][hand]

        lower=JOINT_POS_LOWER[15+7*hand:22+7*hand]+.03
        upper=JOINT_POS_UPPER[15+7*hand:22+7*hand]-.03
        fit=least_squares(lambda q:np.r_[30*(palm(q)-target),.2*(q-source),
                                          1.2*(q[3]-.70)],
                          source,bounds=(lower,upper),max_nfev=400)
        if not fit.success or np.linalg.norm(palm(fit.x)-target)>.002:
            raise RuntimeError(f'NO_LEGAL_INITIAL_POSTURE:{side}')
        initial.extend(fit.x.tolist())

    common=deepcopy(protocol)
    common.update(schema='SIM5090_STANDING_PROTOCOL_V6',
        revision_parent=str(parent),revision_parent_sha256=sha(parent),
        initial_upper_reference=initial,
        initial_palm_root_m=[[.34,.20,.34],[.34,-.20,.34]],
        initial_elbow_rad=[initial[3],initial[10]],
        initial_posture_change='Keep the 40 cm palm spacing and current endpoint; solve legal FK with increased initial elbow reserve.',
        controlled_initial_stance=True,controlled_stand_off_m=.44,
        measured_tip_braking_bound_m_at_022=.065,future_control_delay_s=.02,
        stop_uncertainty_margin_m=.005,target_stand_off_gap_m=.025,
        distance_rule='Current gap is reprojected from the captured RGB-D plane through legal encoder/IMU odometry; image wall age is freshness only and is not multiplied by speed.',
        mask_rule='Initial DINO/SAM localization; visible depth-plane tracking while supported; DINO/SAM relocalization after tracking loss.',
        isolated_stationary_contact=False,
        no_checkpoint192=True,no_PPO=True,unchanged_native_speed_and_effort_limits=True)
    rgbd=OUT/'standing_protocol_v6_rgbd.json';write(rgbd,common)
    isolated=deepcopy(common);isolated['isolated_stationary_contact']=True
    isolated['rgbd_control_used']=False
    isolated_path=OUT/'standing_protocol_v6_controlled_stance.json';write(isolated_path,isolated)
    return rgbd,isolated_path,common


def job(base,job_id,seed,*,test,protocol,kind='normal',scene=None,stand_off=.44,episode_s=42.,rate=.25):
    out=dict(base)
    out.update(id=job_id,seed=seed,standing_test=test,standing_protocol=str(protocol),
        foundation_contact=kind,cloth_stand_off_m=stand_off,episode_s=episode_s,
        upper_target_rate=rate,task='standing_probe',height=.77,
        record=True,record_200hz=True,diagnostic_revision='legacy')
    out.pop('checkpoint',None);out.pop('updates',None)
    if scene is None:out.pop('scene_config',None)
    else:out['scene_config']=str(SCENES/f'{scene}.json')
    return out


def register():
    if (OUT/'skill_queue_v57.json').exists():
        return read(OUT/'skill_queue_v57.json')
    rgbd,isolated,_=make_protocols()
    prior=read(OUT/'skill_queue_v56.json')
    base=next(deepcopy(j) for j in prior['jobs'] if j['id']=='standing_v55_E3_measured_brake_contact')
    jobs=[
        job(base,'standing_v57_E1_baseline_pose_empty',7100,test='reach',
            protocol=OUT/'standing_protocol_v5_brake_measured.json',kind='empty',stand_off=.44),
        job(base,'standing_v57_E1_flexed_start_empty',7100,test='reach',
            protocol=isolated,kind='empty',stand_off=.44),
        job(base,'standing_v57_E3_rgbd_tracked_dock',7101,test='dock',
            protocol=rgbd,scene='BI_A01_BASIC_CLOTH',stand_off=1.20,episode_s=65.),
        job(base,'standing_v57_E4_empty_pair',7110,test='contact',
            protocol=isolated,kind='empty'),
        job(base,'standing_v57_E4_normal_curtain',7110,test='contact',
            protocol=isolated,scene='BI_A01_BASIC_CLOTH'),
        job(base,'standing_v57_E4_rigid_board',7110,test='contact',
            protocol=isolated,kind='rigid',scene='BI_A01_BASIC_CLOTH'),
        job(base,'standing_v57_E4_left_fixed',7111,test='contact',
            protocol=isolated,scene='BI_C_LEFT_EDGE_FIXED'),
        job(base,'standing_v57_E4_right_fixed',7111,test='contact',
            protocol=isolated,scene='BI_C_RIGHT_EDGE_FIXED'),
    ]
    for name in ('BI_B_WALL_NOWALL','BI_B_WALL_02CM','BI_B_WALL_04CM',
                 'BI_B_WALL_06CM','BI_B_WALL_08CM'):
        jobs.append(job(base,'standing_v57_E5_'+name.lower(),7120,test='contact',
                        protocol=isolated,scene=name))
    jobs.extend([
        job(base,'standing_v57_E5_nowall_repeat_seed7121',7121,test='contact',
            protocol=isolated,scene='BI_B_WALL_NOWALL'),
        job(base,'standing_v57_E5_wall02_repeat_seed7121',7121,test='contact',
            protocol=isolated,scene='BI_B_WALL_02CM'),
    ])
    reason=('V57 owner-authorized finite real-physics revision: paired old/new elbow-reserve posture at matched controlled stance; '
            'RGB-D depth-plane docking with age freshness separated from braking; isolated response/STOP/retract on empty, '
            'curtain, board and mirrored anchors; matched no-wall/2/4/6/8cm hidden-wall mechanism trials. '
            'Original FALCON only, .25 rad/s command-target slew, all motor/surface caps unchanged, no labels or PPO.')
    manifest=append_batch(jobs,reason)
    manifest['budget_window']=dict(new_native_cap=24,registered_now=len(jobs),
        remaining_within_cap=24-len(jobs),conditional_repair_reserve=8,
        conditional_reserve_requires_a_new_specific_failure_reason=True,
        previous_cumulative_native_budget_preserved=True,ppo_updates_added=0)
    manifest['controlled_stance_protocol_sha256']=sha(isolated)
    manifest['rgbd_protocol_sha256']=sha(rgbd)
    write(OUT/'skill_queue_v57.json',manifest)
    ledger=read(OUT/'budget_ledger.json')
    ledger['events'][-1]['registered_new_batch_cap']=24
    ledger['events'][-1]['uncommitted_conditional_repair_reserve']=8
    ledger['events'][-1]['ppo_updates_added']=0
    ledger['events'][-1]['scope']='V57 only; new total counts registered actual Native invocations, never resets earlier ledger.'
    write(OUT/'budget_ledger.json',ledger)
    return manifest


if __name__=='__main__':
    m=register()
    print(m['schema'],len(m['jobs']),m['new_native_invocations'],m['budget_window'])
