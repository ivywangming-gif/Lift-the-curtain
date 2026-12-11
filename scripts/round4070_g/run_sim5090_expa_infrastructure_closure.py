"""Bounded hypothesis-driven engineering groups; no research data or training."""
from __future__ import annotations
import argparse
import copy
import fcntl
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/round4070_g')]
import run_sim5090_expa_physical_modeling_patch3 as old

OUT=old.OUT.parent/'INFRASTRUCTURE_CLOSURE_20261211'
REV='EXPA_INFRASTRUCTURE_CLOSURE_V1'
EVAL=dict(schema='RETRACT_RECOVERY_EVALUATION_V1',frozen_before_new_runs=True,
    scope='Engineering evaluation only; preserve all historical acceptance fields',
    baseline_s=[13.,14.],final_window_s=1.,
    body_relative_tip_return_m=.020,body_relative_hand_orientation_deg=5.,
    final_root_planar_speed_p95_mps=.05,final_root_angular_speed_p95_rps=.15,
    final_hand_speed_p95_mps=.10,final_root_xy_span_m=.010,
    native_guards_required=True,body_translation_is_separate_cost=True,
    foot_contact='Native rigid contact reports and link trajectories; absent reports are not proof of flight',
    release='Report saved geometric separation from hand/forearm colliders and cloth/rigid wall offline, not a deployment input',
    continuation='Task recovery and actual mobility are separate claims; do not certify unexecuted walking')

def build(scene,*,mesh=None,physx_iterations=None,cutoff=None,passage=False,measured_return=False,immediate_release=False,stability_timeout=None):
    sources={str(p.relative_to(ROOT)):old.expa.sha(p) for p in old.queue.source_files()}
    sources[str(Path(__file__).resolve().relative_to(ROOT))]=old.expa.sha(Path(__file__))
    source_revision=old.queue.digest(sources)[:16]
    job,item=old.build_deployment_task('S1' if scene=='EMPTY' else scene,
                                      revision=REV+'_SRC_'+source_revision)
    asset=old.expa.read(job['scene_config'])
    spec=asset['scene_config']
    if scene=='EMPTY':
        asset['scene_id']=spec['scene_id']='BI_A03_EMPTY_CONTROL'
        spec['geometry']['kind']='empty';spec['wall']=None
    p=spec['physics']
    p.update(surface_rest_offset_m=.0010270995,surface_contact_offset_m=.0060270995)
    if scene=='S7':
        # Use the already tested PVC thickness-based explicit offsets. The
        # fabric baseline is unchanged; no material property is retuned.
        rest=float(p['thickness_m'])/2
        p.update(surface_rest_offset_m=rest,surface_contact_offset_m=rest+.005)
    if mesh:
        spec['geometry'].update(columns=49,rows=65)
        p['attachment_overlap_offset_m']=.01
    if physx_iterations is not None:p['physx_solver_position_iterations']=int(physx_iterations)
    protocol=old.expa.read(job['standing_protocol'])
    protocol.update(core_role='reference_pass' if passage else 'probe',
        r2m_execution_mode='A1-Passage' if passage else 'A1-Probe',
        engineering_material_smoke=scene in ('S7','S8','S9'),
        infrastructure_closure_diagnostics=True,infrastructure_closure_foot_tensor=True,
        closure_settle_revision='LEGAL_PROPRIO_STABILITY_V1',
        formal_eligible=False,no_reference_label=True,no_model_training=True,
        physics_model_revision='PATCH3_EXPLICIT_OFFSETS',
        evaluation_revision=EVAL['schema'])
    protocol['closure_source_revision']=source_revision
    if cutoff is not None:protocol['engineering_forced_retract_after_s']=float(cutoff)
    if measured_return:protocol['closure_return_revision']='MEASURED_ANCHOR_RETURN_V1'
    if immediate_release:protocol['closure_stop_revision']='IMMEDIATE_RELEASE_NO_FIXED_HOLD_V1'
    if stability_timeout is not None:
        if not 8<=stability_timeout<=12:raise ValueError('BOUNDED_DIAGNOSTIC_SETTLE_WINDOW')
        protocol['closure_stability_timeout_s']=stability_timeout
    spec.pop('physical_config_id',None)
    cfg=old.queue.digest(spec)[:16]
    spec['physical_config_id']=asset['physical_config_id']=cfg
    name=REV.lower()+'_'+scene+('_fine' if mesh else '')+('_passage' if passage else '')+'_'+old.queue.digest([cfg,protocol])[:16]
    asset_path=OUT/'scene_configs'/f'{name}.json';protocol_path=OUT/'protocols'/f'{name}.json'
    old.immutable(asset_path,asset);old.immutable(protocol_path,protocol)
    job.update(id=name,scene_config=str(asset_path),standing_protocol=str(protocol_path),requires_acceptance=[])
    item.update(id=name,scene_family=scene,run=str(old.BASE/'ordinary_skills_queue'/name),
        scene_id=asset['scene_id'],physical_config_id=cfg,scene_config=str(asset_path),
        protocol=str(protocol_path),protocol_sha256=old.expa.sha(protocol_path),formal_eligible=False)
    return job,item

HYPOTHESES={
 'mechanism':('Separate rigid-wall reaction, cloth constraint release and empty-space FALCON recovery; old runs lacked ground contacts and CoM', [('EMPTY',{}),('S3',{}),('S6',{})]),
 'fine':('Test whether loaded G1 6cm-wall response and recovery persist under one physical mesh refinement; minimal-probe screen first', [('S6',dict(mesh=True))]),
 'fine_solver16':('Validate the refined G1 6cm-wall interaction with the installed PhysxSurfaceDeformableBodyAPI explicitly authored at the read-back value 16; same refined mesh, offsets, controller and native actuator limits', [('S6',dict(mesh=True,physx_iterations=16))]),
 'fine_2cm_return':('Confirm the candidate no-fixed-hold, 12s legal-settle recovery on the 2cm hidden-wall condition after physically resolving the cloth mesh to 49x65 and explicitly authoring PhysX surface solver iterations=16; no limits or thresholds change', [('S4',dict(mesh=True,physx_iterations=16,immediate_release=True,stability_timeout=12.))]),
 's4':('Determine whether 2cm loaded instability persists with correct geometry, explicit offsets and legal final stability completion', [('S4',{})]),
 'return':('Test whether continuous encoder-anchored unloading reduces loaded wrist error and recovery motion versus the old nominal reversed path; same physical and exploration configuration', [('EMPTY',dict(measured_return=True)),('S3',dict(measured_return=True)),('S6',dict(measured_return=True)),('S4',dict(measured_return=True))]),
 'immediate_release':('Test whether the fixed 0.32s hold after motor response amplifies wrist error and standing recovery; keep the original return path and all native actuator guards', [('S3',dict(immediate_release=True)),('S4',dict(immediate_release=True)),('S6',dict(immediate_release=True))]),
 'immediate_release_12s':('On bare rigid wall S3, isolate stop policy from settle horizon: keep immediate release and original return path, extend only the maximum observation horizon from 8s to 12s with the unchanged 1s quiet criterion', [('S3',dict(immediate_release=True,stability_timeout=12.))]),
 'settle_boundary':('Original loaded path: distinguish finite 8s timeout from nonconvergent recovery; extend only the maximum observation horizon to 12s, finish immediately after the same 1s quiet criterion; all thresholds and loads unchanged', [('S3',dict(stability_timeout=12.)),('S4',dict(stability_timeout=12.))]),
 'settle_4cm':('Run the omitted 4cm hidden-wall condition under the same 12s legal proprioceptive quiet criterion; preserve the original loaded probe and return path, no threshold changes', [('S5',dict(stability_timeout=12.))]),
 'regression':('Check unchanged S1/S2 physical passage under the versioned recovery completion; no model or new labels', [('S1',dict(passage=True)),('S2',dict(passage=True))]),
 'proxies':('Actual full-body passage under onboard geometry and legal odometry, not probe completion; preserve proxy material identity', [('S7',dict(passage=True)),('S8',dict(passage=True)),('S9',dict(passage=True))]),
 'proxy_remaining':('Resume unexecuted S8 passage with current archived source hashes after an intentional implementation boundary; S7/S9 completed and are not replayed', [('S8',dict(passage=True))]),
}

def execute(group):
    OUT.mkdir(parents=True,exist_ok=True)
    old.immutable(OUT/'EVALUATION_DEFINITION.json',EVAL)
    reason,design=HYPOTHESES[group]
    saved=OUT/f'REGISTRATION_{group.upper()}.json'
    with (old.V/'coordinator.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=old.expa.read(old.BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
        if state.get('worker_pid') or state.get('current_job'):raise RuntimeError('KIT_NOT_IDLE')
        if saved.exists():
            reg=old.expa.read(saved);manifest=Path(reg['manifest'])
            if old.expa.sha(manifest)!=reg['manifest_sha256']:raise ValueError('MANIFEST_HASH_MISMATCH')
        else:
            pairs=[build(scene,**kwargs) for scene,kwargs in design]
            for job,_ in pairs:old.expa.preflight(job)
            r=old.queue.register([j for j,_ in pairs],REV+': '+reason,
                repair_reason='Targeted engineering resolution under current owner instruction; zero training updates',rolling=True)
            manifest=Path(r['manifest_path'])
            reg=dict(schema=REV,group=group,hypothesis=reason,
                prior_evidence_insufficient='Missing rigid-wall/empty matched recovery and convergence/contact observations',
                changed='Known explicit offsets fixed; diagnostic sensors and legal convergence completion; mesh only when specified',
                interpretation='Stable relative return with foot adjustment supports balance recovery; material-specific instability requires physical isolation',
                action_after='Only distinguish the registered mechanism; no automatic formal collection or training',
                manifest=str(manifest),manifest_sha256=old.expa.sha(manifest),tasks=[i for _,i in pairs],
                evaluation_sha256=old.expa.sha(OUT/'EVALUATION_DEFINITION.json'),formal_eligible=False,
                native_budget_increment=r['budget_event']['additional_native_invocations'],training_updates=0)
            old.immutable(saved,reg)
        ids={i['id'] for i in reg['tasks']}
        while True:
            state=old.expa.read(old.BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
            complete={x['id'] for x in state.get('completed',[])}
            if ids<=complete:break
            old.queue.run_queue(manifest,recover=True,max_jobs=1)
            state=old.expa.read(old.BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
            old.expa.write(OUT/f'CHECKPOINT_{group.upper()}.json',dict(status=state['status'],
                tasks=[x for x in state.get('completed',[]) if x['id'] in ids],
                worker_pid=state.get('worker_pid'),current_job=state.get('current_job'),formal_collection=False))
            if state['status'] in ('GLOBAL_RESOURCE_STOP','GLOBAL_RESOURCE_LIMIT','ZERO_STEP_CIRCUIT_BREAKER','NATIVE_BUDGET_EXHAUSTED','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):break
        print(group,state['status'],state['native_invocations_used'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',choices=HYPOTHESES,nargs='+',required=True)
    for group in p.parse_args().group:execute(group)
