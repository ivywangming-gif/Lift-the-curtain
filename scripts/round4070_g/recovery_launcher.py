"""Finite local diagnostic runs. No historical registrations, labels or training."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_sim5090_v1 import read, write, sha, ROOT

HERE=Path(__file__).resolve().parent
BASE=ROOT/'outputs/recovery'
REL=Path('outputs/round4070_comprehensive_traversability')
LIB=REL/'sim5090_v2/native_calibration01/native_collision_library_5090.json'
SOURCES={
    'S4':'expa_infrastructure_closure_v1_S4_fine_2c27e2b286314de9',
    'S6':'expa_infrastructure_closure_v1_S6_fine_873df3e7af10d234',
    'S5':'expa_infrastructure_closure_v1_S5_46312f4c3a9d0aa7',
    'S1':'expa_infrastructure_closure_v1_S1_passage_a6ed07f09e3c6bdc',
    'S2':'expa_infrastructure_closure_v1_S2_passage_083fdcb9240442bf'}
VALUES='num_envs height episode_s perturbation_n seed side swept_width_m robot_mass_scale solver_position_iterations solver_velocity_iterations sim_velocity_scale physics_dt command_speed_scale cloth_stand_off_m arm_task upper_target_rate upper_tracking_weight upper_residual_bound foundation_level foundation_contact diagnostic_revision motion_profile hand_speed_penalty normal_hand_speed_penalty velocity_tracking_weight velocity_tracking_scale upper_anchor_coef force_profile_offset actuator_mode visible_width_m candidate_margin_m'.split()
FLAGS='record record_200hz disable_periodic_stack_dump official_upper_residual fixed_height goal_feedback goal_integral_feedback'.split()


def stage_4070(old,upstream):
    # No writes under the original project, including the historical queue.
    lib=old/REL/'g1_native_collision_library_v3.json'
    meta=read(lib)
    paths=[(old/k, ROOT/k, h) for k,h in meta['source_files'].items()]
    paths.extend([(lib,ROOT/LIB,'03dfddb9dd026ef461130372fc1d59bc499deb7ada4314bdc2b793f8d0067fa8'),
                  (upstream/'sim2real/models/falcon/g1_29dof.onnx',ROOT/'external_inputs/falcon/g1_29dof.onnx',
                   '8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0')])
    for src,dst,h in paths:
        if sha(src)!=h:raise ValueError('Asset mismatch: '+str(src))
        if dst.exists():
            if sha(dst)!=h:raise FileExistsError(dst)
        else:
            dst.parent.mkdir(exist_ok=True,parents=True)
            with dst.open('xb') as fp:fp.write(src.read_bytes())
    os.environ.update(LTC_G1_USD=str(old/'assets/generated/g1_29dof_falcon_rubberhand.usd'),
                      LTC_CALIBRATION_VERIFIER=str(old/REL/'native_calibration/physics_native_bind_verifier_v3.py'))


def historic(root,scene,dest):
    if root.resolve()==ROOT.resolve():raise ValueError('Use a separate copy for recovery runs')
    name=SOURCES.get(scene,SOURCES['S4'])
    cfg=root/REL/'sim5090_skills_v1/ordinary_skills_queue'/name/'run_config.json'
    job=read(cfg)
    if job.get('checkpoint') or job['mode']!='eval' or job['num_envs']!=1:raise ValueError('Unexpected actor or batch')
    bank=read(job['foundation_bank'])
    initial=read(job['initial_pose'])
    library=read(root/LIB)
    files=[str(cfg),job['standing_protocol'],job['scene_config'],job['initial_pose'],
           job['foundation_bank'],job['foundation_criteria'],bank['urdf'],*initial['source_sha256'],
           str(root/LIB),str(root/'external_inputs/falcon/g1_29dof.onnx'),*library['source_asset_layers'],
           library['runtime_physx_binding']['module_path']]
    if scene in ('S1','S2'):files.append(job['rgbd_config'])
    for k,v in library['source_files'].items():
        src=root/k
        files.append(str(src))
        if sha(src)!=v:raise ValueError('Historical asset mismatch')
        dst=ROOT/k
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.symlink_to(src)
        if sha(dst)!=v:raise ValueError('Staged asset mismatch')
    for rel in (LIB,Path('external_inputs/falcon/g1_29dof.onnx')):
        dst=ROOT/rel
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.symlink_to(root/rel)
        if sha(dst)!=sha(root/rel):raise ValueError(str(dst))
    os.environ['LTC_G1_USD']=str(root/'external_inputs/g1_5090_generated/g1_29dof_falcon_rubberhand.usd')
    write(dest/'source_manifest.json',{f:sha(f) for f in files})
    asset,p=read(job['scene_config']),read(job['standing_protocol'])
    return job,asset,p


def prepare(args,dest):
    scene=args.scene
    passage=args.passage
    if passage and scene not in ('S1','S2'):raise ValueError('Controlled S1/S2 passage only')
    if args.aligned and args.historical:raise ValueError('Historical pose must remain unmodified')
    if args.historical:
        job,asset,p=historic(args.historical.resolve(),scene,dest)
    else:
        src=BASE/'inputs'
        asset,p=read(src/(scene+'.json')),read(src/'protocol.json')
        job=dict(height=.77,physics_dt=.005,solver_position_iterations=32,solver_velocity_iterations=8,
                 sim_velocity_scale=.9,upper_target_rate=.5,upper_residual_bound=.12,actuator_mode='implicit',
                 robot_mass_scale=p['r2m_final_dr']['robot_mass_scale'],cloth_stand_off_m=.3511,
                 foundation_bank=str(src/'bank.json'),foundation_criteria=str(src/'criteria.json'),
                 initial_pose=str(src/'initial.json'),foundation_contact='normal',swept_width_m=.76)
    if passage and not args.historical:
        from recovery_prepare import visual_dr
        p['r2m_final_dr'].update(visual_dr())
        p['recovery_sensor_mount_v1']=True
        rgbd=read(ROOT/'configs/sim5090_skills/rgbd_sim_replaceable_v2.json')
        rgbd.pop('python_overlay_path',None)
        if args.stationary_map:
            p['recovery_stationary_map_v1']=True
            rgbd['vision_device']='cpu'
        models=ROOT/'external_inputs/rgbd_models_v1'
        for key,name,expected in (
                ('grounding_dino_local_path','grounding_dino_tiny','1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3'),
                ('sam_local_path','sam_vit_base','892c410e496344e527255ccdcb2cb7244a609acb5389c7c4fdba1288f861c579')):
            if sha(models/name/'model.safetensors')!=expected:raise ValueError('Wrong vision weights')
            rgbd[key]=str(models/name)
        job['rgbd_config']=str(dest/'camera.json')
        write(dest/'camera.json',rgbd)
    if args.aligned:
        job['initial_pose']=str(src/'initial_aligned.json')
        p['fixed_initial_heading_adjustment_rad']=.077
    if p.get('core_online_controller') or p.get('core_rgbd_approach') or not p.get('deployment_consistent_online_v1'):
        raise ValueError('Requires original controlled initialization and model-free controller')
    spec=asset['scene_config']
    if scene=='empty':
        spec['wall']=None
        spec['geometry']['kind']='empty'
        spec['scene_id']=asset['scene_id']='BI_A03_EMPTY_CONTROL'
    if scene in ('wall','legacy'):
        spec['geometry'].update(kind='rigid_board',center_x_m=.72)
        spec['wall']['initial_gap_m']=.02 if scene=='wall' else 0.
    if spec['wall']:
        p['recovery_wall_front_m']=dict(wall=.74,legacy=.72,S4=.74,S5=.76,S6=.78)[scene]
    # Hold the physical protocol fixed across all new replicas.
    spec['geometry'].update(columns=49,rows=65)
    spec['physics'].update(attachment_overlap_offset_m=.01,physx_solver_position_iterations=16,
                           surface_rest_offset_m=.0010270995,surface_contact_offset_m=.0060270995)
    spec.pop('physical_config_id',None)
    spec['physical_config_id']=asset['physical_config_id']=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:16]
    p.update(recovery_trace_v1=True,core_role='reference_pass' if passage else 'probe',
             r2m_execution_mode='A1-Passage' if passage else 'A1-Probe',isolated_stationary_contact=not passage,
             closure_stop_revision='IMMEDIATE_RELEASE_NO_FIXED_HOLD_V1',closure_stability_timeout_s=12.,
             closure_settle_revision='LEGAL_PROPRIO_STABILITY_V1',formal_eligible=False,
             infrastructure_closure_diagnostics=True,infrastructure_closure_foot_tensor=True,
             core_geometry_audit_v1=True,no_reference_label=True,no_model_training=True)
    if args.limit is not None:
        if args.variant!='old' or not 0<args.limit<=5.5:raise ValueError('Fixed time for bounded diagnostics only')
        p['engineering_forced_retract_after_s']=args.limit
    if args.variant!='old':
        p.update(recovery_governor=args.variant,core_protocol_data_version='RECOVERY_'+args.variant)
    if args.walk:
        if passage:raise ValueError('Separate mobility test required')
        p.update(closure_recovery_walk_s=.8,closure_recovery_walk_speed_mps=.25,
                 closure_recovery_walk_direction=-1.,closure_recovery_walk_stop_s=1.)
    job.update(seed=args.seed,episode_s=160 if passage else 80,num_envs=1,record=True,record_200hz=True,
               official_upper_residual=True,fixed_height=True,disable_periodic_stack_dump=True)
    files={'standing_protocol':dest/'protocol.json','scene_config':dest/'scene.json'}
    write(files['standing_protocol'],p)
    write(files['scene_config'],asset)
    for k in ('initial_pose','foundation_bank','foundation_criteria'):files[k]=Path(job[k]).resolve()
    if passage:files['rgbd_config']=Path(job['rgbd_config']).resolve()
    cmd=[sys.executable,'-u',str(HERE/'sim5090_falcon_skills.py'),'--mode','eval','--task','ordinary_skills',
         '--ordinary-test','workflow' if passage else 'reach','--run-root',str(dest/'native'),'--wall-limit-s','7200']
    for k,v in files.items():cmd.extend(['--'+k.replace('_','-'),str(v)])
    for k in VALUES:
        if job.get(k) is not None:cmd.extend(['--'+k.replace('_','-'),str(job[k])])
    for k in FLAGS:
        if job.get(k):cmd.append('--'+k.replace('_','-'))
    return cmd,files


def main():
    a=argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('scene',choices=[*SOURCES,'empty','legacy','wall'])
    a.add_argument('--variant',default='old',choices=('old','COUPLED_V1','COUPLED_V2','COUPLED_V3'))
    a.add_argument('--limit',type=float)
    a.add_argument('--seed',type=int,choices=(8500,8501,8502),default=8501)
    a.add_argument('--aligned',action='store_true')
    a.add_argument('--walk',action='store_true')
    a.add_argument('--passage',action='store_true')
    a.add_argument('--stationary-map',action='store_true',
                   help='Local controlled center passage, CPU DINO/SAM, freeze actual observed route before probing')
    a.add_argument('--dry',action='store_true')
    a.add_argument('--historical',type=Path)
    a.add_argument('--old',type=Path,default=Path('C:/Robotics/Lift-the-curtain'))
    a.add_argument('--upstream',type=Path,default=Path('C:/Robotics/FALCON-upstream'))
    args=a.parse_args()
    if args.stationary_map and (args.historical or not args.passage):a.error('Local controlled passage only')
    if not args.name.replace('-','').replace('_','').isalnum():raise ValueError(args.name)
    os.chdir(ROOT)
    os.environ['PYTHONPATH']=os.pathsep.join((str(ROOT),str(HERE),os.getenv('PYTHONPATH','')))
    dest=BASE/args.name
    dest.mkdir(exist_ok=False,parents=True)
    if not args.historical:stage_4070(args.old,args.upstream)
    cmd,files=prepare(args,dest)
    if args.dry:cmd.append('--preflight-only')
    log=dict(utc=datetime.now(timezone.utc).isoformat(),command=cmd,files={k:sha(v) for k,v in files.items()},
             code={f.name:sha(f) for f in HERE.glob('*.py')},pid=os.getpid(),formal=False)
    write(dest/'preregistered.json',log)
    with (dest/'worker.log').open('xb') as f:
        rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
    native=dest/'native'
    status={'exit':rc,'worker_pid':None,'dry':args.dry}
    for key in ('summary','failure','final_physics_state','ordinary_skill_result','ordinary_progress'):
        path=native/(key+'.json')
        if path.exists():status[key]=read(path)
    write(dest/'finished.json',status)
    if rc or (not args.dry and ('failure' in status or 'ordinary_skill_result' not in status)):
        raise SystemExit('Native technical failure, see '+str(dest))
    if not args.dry and (native/'core_trial_result.json').exists() and (read(native/'core_trial_result.json')['probe_complete'] or status['ordinary_skill_result'].get('technical_error')=='LEGAL_PROPRIO_POST_RETRACT_STABILITY_TIMEOUT'):
        from recovery_audit import audit
        audit(native)


if __name__=='__main__':main()
