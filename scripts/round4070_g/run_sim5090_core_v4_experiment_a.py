"""Recoverable Experiment A: references first, causal online comparisons, no bypass.

Uses the existing single-Kit queue/append-only resource ledger. Test and
Confirmation are reserved, never opened by this development executor.
"""
from __future__ import annotations
import argparse, copy, fcntl, os
from pathlib import Path
import numpy as np
from run_sim5090_core_v4 import V, BASE, ROOT, REP, prepare, queue, preflight
from run_sim5090_core_v4_online import controller_spec, training_identity
from run_sim5090_v1 import read, write, sha

A=V/'experiment_a'
REV='CORE_V4_DOCK_40_Q06_HOLD80_EXPA1R5'
REFERENCE='EXPERIMENT_A_RGBD_CENTER_DIRECT_3M_V1'
REQUEST=Path('/home/ivy/.codex/attachments/39a995de-0d6e-4314-ab02-ee4901c76781/Pasted text.txt')
SCENES=[('S1','BI_B_WALL_NOWALL',.252),('S2','BI_D_DENSITY_HIGH',.350),('S3','BI_A02_RIGID_BOARD',.252),('S4','BI_B_WALL_02CM',.252),('S5','BI_B_WALL_04CM',.252),('S6','BI_B_WALL_06CM',.252),('S7','BI_E_PVC_INDEPENDENT_PROXY',.26),('S8','BI_E_OPEN_MESH_PROXY',.26),('S9','BI_F_TOP_RAIL',.26)]
METHODS=['E1','E2','MLP-S','MLP-H','Causal-TCN','R1','R2-M','R2-P','R2','R1_FIXED','R2_FIXED']
LOCAL_VISUAL_PREREQUISITES={'CORE_ALIGNMENT_NO_VISIBLE_PLANE','CORE_FAR_RGBD_MAP_UNAVAILABLE'}


def local_prerequisite_faults(cp,items):
    """A missing visible plane after real stepping isolates its scene, not Kit."""
    by_id={i['id']:i for i in items}
    return [dict(scene_id=by_id[r['id']]['scene_id'],task=r['id'],reason=r.get('technical_error')or r.get('reason'),
                 initialization_adapter=by_id[r['id']].get('initialization_adapter','LEGACY_SVD'))
            for r in cp['completed'] if r['id']in by_id
            and (r.get('technical_error')or r.get('reason'))in LOCAL_VISUAL_PREREQUISITES
            and r.get('native_physics_steps',0)>1]


def isolate_unstarted_visual_dependents():
    """Retain all jobs/attempts; never charge or retry an unobservable scene."""
    with queue.queue_lock():
        path=BASE/'ORDINARY_SKILLS_CHECKPOINT.json';cp=read(path)
        items=[i for i in read(A/'CATALOG.json')['jobs']if i['protocol_revision']==REV]
        faults=local_prerequisite_faults(cp,items)
        if not faults:return
        if cp.get('worker_pid')or cp.get('current_job'):
            raise RuntimeError('LOCAL_ISOLATION_REQUIRES_IDLE_TASK_BOUNDARY')
        blocked={(f['scene_id'],f['initialization_adapter'])for f in faults};done={r['id']for r in cp['completed']}
        for item in items:
            task=item['id']
            if task in done or (item['scene_id'],item.get('initialization_adapter','LEGACY_SVD'))not in blocked:continue
            if any(a['id']==task for a in cp.get('attempts',[]))or Path(item['run']).exists():
                raise RuntimeError('PRESERVE_UNDISPOSED_ATTEMPT_BEFORE_LOCAL_ISOLATION:'+task)
            cp['completed'].append(dict(id=task,status='CANCELLED_BEFORE_NATIVE',
                reason='SCENE_LOCAL_VISIBLE_PLANE_PREREQUISITE_FAILED_NO_IDENTICAL_RETRY',
                utc=queue.now(),native_physics_steps=0,native_charged=False,
                prerequisite_evidence=[f for f in faults if f['scene_id']==item['scene_id']]))
        disposed={r['id']for r in cp['completed']}
        cp['remaining_jobs']=[j['id']for j in cp['manifest_jobs']if j['id']not in disposed]
        write(path,cp)
        write(A/'LOCAL_VISUAL_PREREQUISITE_ISOLATION.json',dict(utc=queue.now(),faults=faults,
              isolated_scene_adapters=sorted(blocked),preserve_prior_common_stop=True,
              policy='Scene-local after actual stepping; zero-step, shared imports and resource faults still stop executor'))

def immutable(p,d):
    if p.exists():
        if read(p)!=d:raise ValueError('IMMUTABLE_EXPERIMENT_INPUT:'+str(p))
    else:write(p,d)


def plan():
    A.mkdir(parents=True,exist_ok=True)
    p=A/'PLAN.json'
    if p.exists():return read(p)
    rng=np.random.default_rng(509041203)
    groups=[]
    for k,split in enumerate(['train']*4+['validation']*3+['calibration']*3+['test']*2+['confirmation']*2):
        mass=float(rng.uniform(.21,.29) if k%2==0 else rng.uniform(.31,.39))
        groups.append(dict(family=f'expa_outer_{k:02d}_{split}',split=split,mass_kg_m2=mass,width_m=float(rng.uniform(1.25,1.55)),damping=float(rng.uniform(.045,.065)),static_friction=float(rng.uniform(.42,.56)),conditions=['BI_B_WALL_NOWALL','BI_B_WALL_02CM','BI_B_WALL_04CM','BI_B_WALL_06CM'],seeds=[7600+2*k,7601+2*k]))
    d=dict(schema='EXPERIMENT_A_REGISTERED_MATRIX_V1',request=dict(path=str(REQUEST),sha256=sha(REQUEST)),protocol=REV,reference_protocol=REFERENCE,initial_stance='CONTROLLED_INITIAL_STANCE + onboard RGB-D/encoder alignment',models=METHODS+['R3_PENDING_VALUE_TRAINING'],stage='A1_DEVELOPMENT_ONLINE_UNCALIBRATED',early_pass_enabled=False,budget_pass_enabled=True,goal_behind_plane_m=3.,families=groups,scenes=[dict(family=f,scene_id=s,mass_kg_m2=m)for f,s,m in SCENES],additional_proxy_configs_per_family=3,test_confirmation_reserved=True,selection_splits=['train','validation'],calibration_split='calibration',no_truth_in_predictor=True,blocked_success='DECISION_COMPLETE_AND_RETRACTED',bypass='NOT_REQUIRED_IN_FAST_MODE',registered_metrics=['Accuracy','BalancedAccuracy','FalsePass','FalseReject','TCDR_P','TCDR_B','BalancedTCDR','BudgetFallback','SafetyOverride','NoDecision','ReferenceCoverage','ExecutionSuccess','DecisionTime','ReactionTime','RetractTime','CDR_by_deadline'],fault_policy='No identical-ID retries; isolate scene branch after two identical technical faults; global resource faults stop queue',native_limits=dict(gpu_mib=24576,rss_mib=36864,free_ram_mib=4096,disk_gib=80),old_56_and_evidence_preserved=True)
    immutable(p,d)
    return d


def task_id(name):
    """Keep new semantic IDs within the existing immutable queue contract."""
    return name if len(name)<=120 else name[:98]+'_'+queue.digest(name)[:16]


def pair(family,sid,mass,method='REFERENCE',seed=7550,outer=None,adapter=None,passage_leg_s=None,
         scene_overrides=None,registry_revision=None,alignment_revision=None):
    outer=outer or {}
    family_id=outer.get('family','expa_panel_'+family)
    width=outer.get('width_m',1.4);split=outer.get('split','train')
    tag='expa1r5_'+family+('_'+outer['family']if outer else'')
    if registry_revision:
        from sim5090_expa_registry import REVISION
        if registry_revision!=REVISION:raise ValueError('UNREGISTERED_EXPA_REGISTRY_REVISION')
        tag+='_registryv2'
    if adapter:tag+='_rgbd_consensus_v1'
    if alignment_revision:
        if alignment_revision!='EXPA_CONTROLLED_STATIONARY_ALIGNMENT_V2':raise ValueError('UNREGISTERED_ALIGNMENT_REVISION')
        tag+='_stationaryv2'
    if passage_leg_s is not None:
        if passage_leg_s!=50.:raise ValueError('UNREGISTERED_POSTDECISION_ROUTE_TIME')
        tag+='_route50s_v1'
    is_wall=family in ('S3','S4','S5','S6')
    role='probe' if is_wall or method!='REFERENCE' else 'reference_right'
    job,item=prepare(sid,.04,mass=mass,width=width,role=role,seed=seed,split=split,tag=tag,family=family_id,quality='q06_h80')
    p=read(job['standing_protocol'])
    task=task_id(job['id']+'_'+method.lower().replace('-','_'))
    # Explicit mechanical/material revision; source proxy properties are not
    # replaced by a fabric-density guess. All source topology is retained.
    asset=read(job['scene_config']);s=asset['scene_config']
    if family=='S3':
        s['wall']=dict(initial_gap_m=0.,width_m=width,height_m=2.02,thickness_m=.04,center_y_m=0.,bottom_z_m=0.,fixed=True)
    if family in ('S7','S8','S9'):
        src=read(ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs'/f'{sid}.json')
        s['physics']=copy.deepcopy(src['scene_config']['physics'])
        if family=='S9':s['physics']['density_kg_m3']=mass/s['physics']['thickness_m']
        asset['core_material']=dict(source_physics_preserved=True,surrogate=True,material_calibrated=False)
    for key in ('damping','static_friction'):
        if key in outer:s['physics'][key]=outer[key]
    if 'static_friction'in outer:s['physics']['dynamic_friction']=.8*outer['static_friction']
    from sim5090_expa_registry import changed_scene,asset_path,identities
    # All physical changes precede hashing, including far-control placement.
    s=changed_scene(s,scene_overrides);asset['scene_config']=s
    cfgid=queue.digest(s)[:16];s['physical_config_id']=asset['physical_config_id']=cfgid
    cfg=asset_path(A/'configs',family,cfgid,asset,read);immutable(cfg,asset)
    p.update(core_protocol_data_version=REV,core_rgbd_approach=False,experiment_a_controlled_alignment=True,experiment_a_fast_mode=True,experiment_a_phase='A1',core_v4_unified_reference_protocol=REFERENCE,goal_behind_visible_plane_m=3.,passage_side='center',side_then_pass=False)
    if registry_revision:
        p.update(experiment_a_registry_revision=registry_revision,core_geometry_audit_v1=True)
    if alignment_revision:p['core_controlled_stationary_alignment_revision']=alignment_revision
    if passage_leg_s is not None:
        p.update(feedback_leg_time_budget_s=passage_leg_s,
                 postdecision_execution_revision='EXPA_ROUTE_LEG_50S_V1')
    if adapter:
        if adapter!='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1':raise ValueError('UNREGISTERED_INITIALIZATION_ADAPTER')
        p.update(core_visible_plane_adapter=adapter,core_initialization_revision=adapter)
    initial=A/'controlled_docked_initial_v2.json';init=read(initial)
    # Preserve the successful registered path plus its existing legal FK trim.
    offset=np.asarray(init['upper_reference'])-np.asarray(p['initial_upper_reference'])
    p['initial_upper_reference']=init['upper_reference']
    p['joint_reference_path']=(np.asarray(p['joint_reference_path'])+offset).tolist()
    p['extended_upper_reference']=(np.asarray(p['extended_upper_reference'])+offset).tolist()
    if method!='REFERENCE':
        actual=method.removesuffix('_FIXED');kind='FIXED_BUDGET' if method.endswith('_FIXED') else actual
        spec=controller_spec(method,kind,actual,training_identity())
        spec.update(decision_source_schema='EXPERIMENT_A_V1',status='DEVELOPMENT_ONLINE_UNCALIBRATED',experiment_a_phase='A1')
        p['core_online_controller']=spec
    pp=A/'protocols'/f'{task}.json';immutable(pp,p)
    job.update(id=task,scene_config=str(cfg),standing_protocol=str(pp),initial_pose=str(initial),cloth_stand_off_m=init['chosen_stand_off_m'],controlled_initialization=True,episode_s=150.)
    item.update(id=task,run=str(BASE/'ordinary_skills_queue'/task),protocol=str(pp),scene_config=str(cfg),physical_config_id=cfgid,physical_family=family_id,split=split,role='reference'if method=='REFERENCE'else'online',method=method,scene_family=family,protocol_revision=REV,acquisition_contract=REV,reference_protocol=REFERENCE,formal_eligible=False,physical_parameters=dict(mass_kg_m2=mass,width_m=width,damping=s['physics']['damping'],static_friction=s['physics']['static_friction']))
    if registry_revision:
        item.update(registry_revision=registry_revision,file_identity=queue.digest(asset),**identities(s))
    if adapter:
        item['initialization_adapter']=adapter
        item['physical_parameters'].update(requested_mass_parameter_kg_m2=mass,
            mass_kg_m2=float(s['physics']['density_kg_m3']*s['physics']['thickness_m']),
            mass_value_is_authored_density_times_thickness=True,native_total_mass_verified=False)
    if passage_leg_s is not None:item['postdecision_execution_revision']='EXPA_ROUTE_LEG_50S_V1'
    return job,item


def catalog(pairs,persist=True):
    p=A/'CATALOG.json';d=read(p)if p.exists()else dict(schema='EXPERIMENT_A_JOB_CATALOG',jobs=[])
    old={x['id']:x for x in d['jobs']}
    for j,i in pairs:
        if i['id']in old and old[i['id']]!=i:raise ValueError('CATALOG_ID_CHANGED')
        old[i['id']]=i
    d['jobs']=list(old.values())
    from sim5090_expa_registry import validate_partitions
    validate_partitions([i for i in d['jobs']if i['protocol_revision']==REV],read)
    if persist:write(p,d)


def execute(group,pairs):
    mark=A/(group+'_registration.json')
    if mark.exists():reg=read(mark)
    else:
        catalog(pairs,persist=False)
        for j,i in pairs:
            # Validate the identical execution-time route contract before Kit,
            # including the optional 50s revision flag; no native charge.
            from sim5090_expa_route_budget import leg_budget_s
            leg_budget_s(read(j['standing_protocol']))
            preflight(j)
        m=queue.register([j for j,i in pairs], 'Experiment A '+group+': nine-family reference/online panel; B retract/end, P center direct 3m; no bypass/PPO; '+str(REQUEST),repair_reason='Versioned Experiment A terminal semantics, local prerequisite circuits and independently capped reference validation. Opt-in fragmented-mask RGB-D adapter is recorded per task; old default behavior and native physical protections retained.',rolling=True)
        reg=dict(manifest=m['manifest_path'],ids=[j['id']for j,i in pairs]);catalog(pairs);immutable(mark,reg)
    while True:
        isolate_unstarted_visual_dependents()
        cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');done={r['id']for r in cp['completed']};todo=[s for s in reg['ids']if s not in done]
        write(A/'CHECKPOINT.json',dict(status='RUNNING_ACTUAL_ISAAC'if todo else'GROUP_FINISHED_RESEARCH_CONTINUES',group=group,remaining=todo,research_complete=False,pid=os.getpid(),utc=queue.now(),manifest=reg['manifest']))
        if not todo:return
        manifest=reg['manifest']
        old=read(manifest)
        if any(sha(ROOT/name)!=digest for name,digest in old['sources'].items()):
            # A documented source-only compatible repair never rewrites the
            # frozen group registration. Require identical job/input bindings
            # in a newer registered manifest and preserve the rebinding.
            if not(A/'POSTDECISION_ROUTE_TIME_REVISION_V1.json').exists():
                raise ValueError('UNDOCUMENTED_SOURCE_REBINDING')
            latest=queue.versions()[-1];new=queue.validate_manifest(latest)
            before={j['id']:j for j in old['jobs']};after={j['id']:j for j in new['jobs']}
            if any(after.get(k)!=v for k,v in before.items()) or any(new['inputs'].get(k)!=v for k,v in old['inputs'].items()):
                raise ValueError('SOURCE_REPAIR_CANNOT_REVISE_FROZEN_JOBS_OR_INPUTS')
            for name,digest in new['sources'].items():
                if sha(ROOT/name)!=digest:raise ValueError('NEW_SOURCE_REBINDING_HASH_MISMATCH')
            binding=A/'source_manifest_bindings'/(group+'_'+sha(latest)[:16]+'.json')
            immutable(binding,dict(original_registration_sha256=sha(mark),
                original_manifest_sha256=sha(manifest),execution_manifest=str(latest),
                execution_manifest_sha256=sha(latest),jobs_and_inputs_unchanged=True,
                reason='Versioned optional postdecision route timeout; existing tasks keep original35s default'))
            manifest=str(latest)
        queue.run_queue(manifest,recover=True,max_jobs=1)
        from report_sim5090_experiment_a import report
        report()
        for task in reg['ids']:
            result=BASE/'ordinary_skills_queue'/task/'ordinary_skill_result.json'
            if result.exists():
                rr=read(result)
                if rr.get('physical_error') and rr.get('native_steps',0)<=1:
                    write(A/'COMMON_INITIALIZATION_STOP.json',dict(task=task,reason=rr.get('physical_error')or rr.get('technical_error'),source=sha(result),no_identical_retry=True))
                    raise RuntimeError('COMMON_FIRST_STEP_INITIALIZATION_FAULT')
        cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
        common=[r for r in cp['completed']if r['id']in reg['ids']and r['status']=='TECHNICAL_FAILURE'and (r.get('native_physics_steps',0)==0 or 'NoneType'in str(r.get('reason')))]
        if common:raise RuntimeError('ISOLATE_TECHNICAL_FAILURE_BEFORE_NEXT_SHARED_TASK:'+common[-1]['reason'])
        if cp.get('boundary_stop_requested')or cp['status']in('GLOBAL_RESOURCE_STOP','ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):raise RuntimeError(cp['status'])


def main(stage):
    plan()
    with (V/'coordinator.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|(0 if stage=='expand'else fcntl.LOCK_NB))
        if stage=='expand':
            from continue_sim5090_experiment_a import expand
            expand();return
        if stage=='recovery-control':
            from continue_sim5090_experiment_a import free_response_controls
            free_response_controls(count=1);return
        if stage=='preflight':
            pairs=[pair(f,s,m,'R2')for f,s,m in SCENES]
            for j,i in pairs:preflight(j)
            write(A/'PREFLIGHT.json',dict(resources=queue.resources(),jobs=[j['id']for j,i in pairs],status='PREFLIGHT_OK_NO_KIT',research_complete=False));return
        # First real check of B terminal semantics, then independent positive
        # references and new online runs in all nine enabled research families.
        def disposed(group):
            marker=A/(group+'_registration.json')
            if not marker.exists():return False
            done={r['id']for r in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']}
            return set(read(marker)['ids'])<=done
        group='a0r5_real_blocked_smoke'
        if not disposed(group):execute(group,[pair('S6','BI_B_WALL_06CM',.252,'R2')])
        smoke_id=read(A/(group+'_registration.json'))['ids'][0]
        smoke=read(BASE/'ordinary_skills_queue'/smoke_id/'experiment_a_execution.json')
        if smoke['status']!='DECISION_COMPLETE_AND_RETRACTED':
            raise RuntimeError('A0_TERMINAL_SEMANTICS_NOT_YET_VERIFIED')
        for f,s,m in SCENES:
            if disposed('a1r5_'+f):continue
            execute('a1r5_'+f,[pair(f,s,m,'REFERENCE'),pair(f,s,m,'R2')]if f!='S6'else[pair(f,s,m,'REFERENCE')])
        write(A/'CHECKPOINT.json',dict(status='A1_INITIAL_NINE_FAMILY_PANEL_FINISHED',utc=queue.now(),research_complete=False,next='Review independent references and local faults before scaling; A2 requires supported P/B Calibration and frozen models',no_automatic_test_open=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['preflight','run','expand','recovery-control'],default='preflight');a=p.parse_args();main(a.stage)
