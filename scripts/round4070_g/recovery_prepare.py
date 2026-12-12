"""Small Windows Native probe replica, from tracked v1 paths and a new recorded stance."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from run_sim5090_v1 import ROOT, sha, read, write
from sim5090_falcon_foundation import make_bank
from lift_curtain.control.falcon_contract import ISAACLAB_JOINT_ORDER

OUT = ROOT / 'outputs/recovery'
BASE = ROOT / 'research/round4070_comprehensive_traversability'
SOURCES = BASE / 'bimanual_v1_assets/scene_specs'
ARCHIVE = BASE / 'sim5090_core_v1/CONFIGURATION_SNAPSHOTS.json.gz'
LIB = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def template():
    assert sha(ARCHIVE) == '00e8f2db33069b33c1256de5f03214b20538518cd2081e1e8b0f02ace5f26436'
    files = json.loads(gzip.decompress(ARCHIVE.read_bytes()))['files']
    p = next(v['content'] for k,v in files.items() if k.endswith('/pilot250_BI_B_WALL_NOWALL_probe.json'))
    q = np.array(p['joint_reference_path'])
    sign = np.array([1,-1,-1,1,-1,1,-1])
    mean = (q[:,:7]+q[:,7:]*sign)/2
    path = np.c_[mean,mean*sign].tolist()
    p.update(initial_upper_reference=path[0],extended_upper_reference=path[-1],
             joint_reference_path=path,walking_upper_reference=path[0])
    return p


def design():
    # First train/REFERENCE row of R5, exactly the same draw order as design/register_dr.
    r=np.random.default_rng(int(digest([5090501,'train',0])[:12],16))
    u=r.uniform
    outer=dict(family='expa_r5_train_000_outer',split='train',width_m=u(1.22,1.58),
               damping=u(.045,.06),static_friction=u(.44,.54))
    visual=dict(seed=int(r.integers(10000,999999)),cloth_rgb=u(.25,.85,3).tolist(),
                roughness=u(.65,.9),light_intensity=u(1500,2100),light_rgb=u(.85,1.,3).tolist(),
                exposure=u(.95,1.05),rgb_noise_std=1.,depth_noise_std_m=.001,depth_dropout=.002,
                focal_scale=u(.998,1.002))
    phy=dict(stretch_scale=u(.9,1.1),bend_scale=u(.9,1.1),thickness_scale=u(.95,1.05),
             pleat_amplitude_m=u(.001,.004),ankle_hem_m=u(.02,.04))
    u(.22,.29)
    heavy=u(.32,.39)
    r=np.random.default_rng(int(digest([outer,'R2M_FINAL_DEVELOPMENT_V1'])[:8],16))
    dr=dict(hardware_calibrated=False,initial_yaw_rad=r.uniform(-.0087,.0087),
            initial_joint_offset_rad=r.uniform(-.0005,.0005,29).tolist(),
            robot_mass_scale=r.uniform(.99,1.01),control_delay_updates=int(r.integers(0,2)))
    return outer,visual,phy,heavy,dr


def visual_dr():
    # Continued draw order in sim5090_r2m_final.register_dr.
    outer,_,_,_,dr=design()
    r=np.random.default_rng(int(digest([outer,'R2M_FINAL_DEVELOPMENT_V1'])[:8],16))
    r.uniform(-.0087,.0087)
    r.uniform(-.0005,.0005,29)
    assert r.uniform(.99,1.01)==dr['robot_mass_scale']
    assert int(r.integers(0,2))==dr['control_delay_updates']
    return dict(camera_translation_error_m=r.uniform(-.001,.001,3).tolist(),
                camera_rotation_error_rad=r.uniform(-.0017,.0017,3).tolist(),
                depth_patch_missing=bool(r.integers(0,2)),camera_delay_frames=int(r.integers(0,2)),
                camera_transport_revision='R2M_CAUSAL_RGBD_TRANSPORT_V1')


def measured_stance(source, dr, yaw_adjustment=0.):
    data=source/'native_states.npz'
    assert read(source/'final_physics_state.json')['control_failure_count']==0
    lib=read(LIB)
    with np.load(data) as d:
        x={k:d[k][-1,0].copy() for k in ('root','q','qdot','q_cmd','body')}
    root=x['root'].astype(float)
    assert np.linalg.norm(root[7:10])<.05 and np.linalg.norm(root[10:])<.15
    rot=Rotation.from_euler('z',dr['initial_yaw_rad'])
    root[[4,5,6,3]]=(rot*Rotation.from_quat(root[[4,5,6,3]])).as_quat()
    if yaw_adjustment:
        adjust=Rotation.from_euler('z',yaw_adjustment)
        root[[4,5,6,3]]=(adjust*Rotation.from_quat(root[[4,5,6,3]])).as_quat()
        root[7:10]=adjust.apply(root[7:10])
        root[10:13]=adjust.apply(root[10:13])
        rot=adjust*rot
    gap=.3511
    envelope={}
    for part in lib['parts']:
        b=x['body'][part['body_index']]
        R=rot*Rotation.from_quat(b[[4,5,6,3]])
        extent=(rot.apply(b[:3]-root[:3]))[0]
        if part['type']=='convex':
            extent+=R.apply(part['vertices_body_m'])[:,0].max()
        else:
            extent+=R.apply(part['center_body_m'])[0]+part['radius_m']+part.get('half_height_m',0.)
        name=part['body_name']
        envelope[name]=min(envelope.get(name,100.),float(gap-extent))
    print('Measured clearance',min(envelope.values()),'standoff',gap)
    assert min(envelope.values())>.01
    return dict(schema='SIM5090_RECORDED_STANDING_INITIALIZATION_V1',
                source_sha256={str(data):sha(data),str(source/'telemetry.json'):sha(source/'telemetry.json')},
                joint_names=list(ISAACLAB_JOINT_ORDER),q=(x['q']+dr['initial_joint_offset_rad']).tolist(),
                qdot=x['qdot'].tolist(),q_cmd=x['q_cmd'].tolist(),root_state=root.tolist(),
                upper_reference=read(source/'telemetry.json')[-1]['upper_reference_q'],
                chosen_stand_off_m=gap,offline_native_envelope_initial_clearance_m=envelope,
                minimum_initial_clearance_m=min(envelope.values()),r2m_final_dr=dr)


def build(output, urdf, source):
    output.mkdir(parents=True,exist_ok=False)
    make_bank(output/'bank.json',True,urdf)
    # Only read by an unrelated FoundationContact program. Ordinary runs use
    # their existing acceptance code, never these metrics.
    write(output/'criteria.json',dict(limits={},scope='No FoundationContact score requested'))
    outer,visual,phy,heavy,dr=design()
    print('R5',outer,phy,heavy,dr['robot_mass_scale'],dr['control_delay_updates'])
    initial=measured_stance(source,dr)
    write(output/'initial.json',initial)
    aligned=measured_stance(source,dr,.077)
    aligned['fixed_initial_heading_adjustment_rad']=.077
    write(output/'initial_aligned.json',aligned)
    p=template()
    assert np.allclose(initial['upper_reference'],p['initial_upper_reference'],atol=1e-5)
    p.update(core_protocol_data_version='RECOVERY_4070_RECONSTRUCTION_1',core_role='probe',
             r2m_execution_mode='A1-Probe',isolated_stationary_contact=True,core_rgbd_approach=False,
             recovery_trace_v1=True,formal_eligible=False,no_reference_label=True,no_model_training=True,
             deployment_consistent_online_v1=True,privileged_geometry_diagnostic_only=True,
             expa_r5_revision='EXPA_R5_FINAL_V1',advance_budget_s=5.5,hold_s=.3,
             core_v4_first_response_hold_grace_s=.2,expa_reference_response_revision='EXPA_R4_EARLY_REFERENCE_HOLD_V1',
             r2m_response_envelope_revision='R2M_FREE_RESPONSE_ENVELOPE_V2',
             r5_domain_randomization=dict(visual=visual,physical=phy),r2m_final_dr=dr,
             infrastructure_closure_diagnostics=True,infrastructure_closure_foot_tensor=True,
             closure_settle_revision='LEGAL_PROPRIO_STABILITY_V1',closure_stability_timeout_s=12.,
             closure_stop_revision='IMMEDIATE_RELEASE_NO_FIXED_HOLD_V1',core_geometry_audit_v1=True,
             goal_behind_visible_plane_m=3.,side_then_pass=False,passage_side='center')
    write(output/'protocol.json',p)
    for name,sid in dict(empty='BI_B_WALL_02CM',wall='BI_B_WALL_02CM',legacy='BI_B_WALL_02CM',
                         S1='BI_B_WALL_NOWALL',S2='BI_D_DENSITY_HIGH',S4='BI_B_WALL_02CM',
                         S5='BI_B_WALL_04CM',S6='BI_B_WALL_06CM').items():
        asset=read(SOURCES/(sid+'.json'))
        spec=asset['scene_config']
        spec.pop('bimanual_metadata',None)
        spec.pop('physical_config_id',None)
        spec['core_protocol_asset']=True
        spec['geometry'].update(width_m=outer['width_m'],bottom_z_m=phy['ankle_hem_m'],
            height_m=2.02-phy['ankle_hem_m'],pleat_amplitude_m=phy['pleat_amplitude_m'],
            center_x_m=.72,columns=49,rows=65)
        if spec['wall']:spec['wall']['width_m']=outer['width_m']
        ph=spec['physics']
        ph['thickness_m']*=phy['thickness_scale']
        ph['density_kg_m3']=(heavy if name=='S2' else .225)/ph['thickness_m']
        ph['stretch_stiffness']*=phy['stretch_scale']
        ph['bend_stiffness']*=phy['bend_scale']
        ph.update(damping=outer['damping'],static_friction=outer['static_friction'],
                  dynamic_friction=.8*outer['static_friction'],surface_rest_offset_m=.0010270995,
                  surface_contact_offset_m=.0060270995,attachment_overlap_offset_m=.01,
                  physx_solver_position_iterations=16)
        if name in ('wall','legacy'):
            spec['geometry']['kind']='rigid_board'
            spec['wall']['initial_gap_m']=.02 if name=='wall' else 0.
        if name=='empty':
            spec['wall']=None
            spec['geometry']['kind']='empty'
            spec['scene_id']=asset['scene_id']='BI_A03_EMPTY_CONTROL'
        spec['physical_config_id']=asset['physical_config_id']=digest(spec)[:16]
        write(output/(name+'.json'),asset)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--output',type=Path,default=OUT/'inputs')
    a.add_argument('--source',type=Path,default=OUT/'bent')
    a.add_argument('--urdf',type=Path)
    a.add_argument('--seed-reference',action='store_true')
    args=a.parse_args()
    if args.seed_reference:write(args.output,template()['initial_upper_reference'])
    else:build(args.output,args.urdf,args.source)
