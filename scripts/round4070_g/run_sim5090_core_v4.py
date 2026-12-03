"""Core V4: same physical worker, bounded docking comparisons, binary evidence.

Reuses the historical single-Kit queue and append-only budget. No old trial,
matrix, checkpoint or label is rewritten. Every executed task has a new ID.
"""
import argparse,copy,csv,fcntl,os
from pathlib import Path
from run_sim5090_core_recovery import asset
from run_sim5090_core_research import ROOT,BASE,OUT,REP,queue,preflight
from run_sim5090_v1 import read,write,sha

V=OUT/'core_v4'
STATE=V/'CHECKPOINT.json'
CAT=V/'job_catalog.json'
TEMPLATE=OUT/'protocols/ordinary_core_align_v3_BI_B_WALL_NOWALL_rgbd_r6_s7364.json'

def scope():
    V.mkdir(exist_ok=True,parents=True)
    if (V/'SCOPE.json').exists():return
    matrix=ROOT/'research/round4070_comprehensive_traversability/BIMANUAL_V1_SCENE_MATRIX.csv'
    with matrix.open()as f:rows=[r for r in csv.DictReader(f)if r['bimanual_scene_id'].startswith('BI_')]
    assert len(rows)==56
    priority={'BI_A01_BASIC_CLOTH','BI_A02_RIGID_BOARD','BI_B_WALL_NOWALL','BI_B_WALL_02CM','BI_B_WALL_04CM','BI_B_WALL_06CM','BI_D_DENSITY_HIGH','BI_E_PVC_INDEPENDENT_PROXY','BI_E_OPEN_MESH_PROXY','BI_E_DENSE_MESH_PROXY','BI_F_TOP_RAIL'}
    scenes=[]
    for r in rows:
        sid=r['bimanual_scene_id'];state='PAUSED_CURRENT_PROTOCOL'if sid.startswith('BI_C_')else'MISSING_REAL_ASSET_PRESERVED'if sid in('BI_E_REAL_CLOTH','BI_E_REAL_MESH','BI_E_REAL_PVC')else'ACTIVE_PRIORITY'if sid in priority else'AVAILABLE_DEFERRED'
        scenes.append(dict(scene_id=sid,current_scope=state,original_builder=r['dynamic_builder_status'],old_evidence_preserved=True))
    value=dict(schema='CORE_V4_SCOPE',utc=queue.now(),authorization='Owner Core V4 explicit simulation instruction, obstacle-level complementary bimanual information; no new FALCON/PPO or asymmetric topology research',scenes=scenes,matrix_sha256=sha(matrix),old_v3_new_tasks_paused=True,inference_target='One obstacle binary p_trav; no per-side class or BB/PB/BP/PP',reference_protocol=dict(id='CORE_V4_RGBD_DIRECT_RIGHT_V1',policy='Same registered RGB-D geometry right-inside direct path for every method. No material/model-conditioned side selection or fallback; infeasible geometry stays U.',full_body_PointGoal_and_release_required=True),old_protocols_not_pooled=True)
    write(V/'SCOPE.json',value);write(REP/'CORE_V4_SCOPE.json',value)

def prepare(sid,shift,mass=.252,width=1.28,role='probe',seed=7364,split='train',tag='range',family=None,quality='q05'):
    scope()
    if sid.startswith('BI_C_'):raise ValueError('CURRENT_PROTOCOL_TOPOLOGY_PAUSED')
    family=family or ('v4_development_heavy350'if mass>.3 else'v4_development_matched252')
    job,item=asset(sid,family,split,mass,width,role,seed)
    tag=tag+('_q06_h80'if quality=='q06_h80'else'_q06'if quality=='q06'else'')
    name=f'ordinary_core_v4_{tag}_{sid}_d{round(shift*1000):03d}_{role}_s{seed}'
    p=copy.deepcopy(read(TEMPLATE));p.update(core_role='probe'if role=='probe'else'reference_pass',passage_side='center'if role=='probe'else'right',core_protocol_data_version='CORE_V4_DOCK_'+str(round(shift*1000)),core_dock_stand_off_m=.405-shift,core_v4_obstacle_binary=True,core_v4_unified_reference_protocol='CORE_V4_RGBD_DIRECT_RIGHT_V1',core_v4_dock_shift_m=shift)
    if quality in('q06','q06_h80'):
        p.update(core_alignment_heading_readiness_rad=.06,core_protocol_data_version=p['core_protocol_data_version']+'_Q06',core_v4_readiness_revision='Observed2.91deg settled error triggered unnecessary calibrated turning and25s timeout.3.44deg readiness remains a quality tolerance, not a physics/motor safety limit. Encoder-FK precontact trim and all physical protections unchanged.')
    if quality=='q06_h80':
        p.update(core_v4_first_response_hold_grace_s=.8,core_protocol_data_version=p['core_protocol_data_version']+'_HOLD80',core_v4_response_budget_revision='New wall6 Q06: right motor HOLD at41.56s, left continued until conservative overlap at43.165s. Bound remaining exploration to0.8s from first legal motor HOLD, then original0.4s HOLD/continuous return. Applies identically to every material; no wall truth or higher safety limit.')
    path=V/'protocols'/(name+'.json')
    if path.exists()and read(path)!=p:raise ValueError('PRESERVE_REGISTERED_PROTOCOL:'+name)
    write(path,p)
    job.update(id=name,standing_protocol=str(path),episode_s=180.,controlled_initialization=False,requires_acceptance=[])
    item.update(id=name,run=str(BASE/'ordinary_skills_queue'/name),protocol=str(path),protocol_revision=p['core_protocol_data_version'],role=role,physical_family=family,dock_shift_m=shift,formal_eligible=False,acquisition_contract=p['core_protocol_data_version'],physical_parameters=dict(mass_kg_m2=mass,width_m=width),reference_protocol=p['core_v4_unified_reference_protocol'],scene_config=job['scene_config'])
    return job,item

def register(group,pairs):
    marker=V/(group+'_registration.json')
    if marker.exists():return read(marker)
    for j,i in pairs:preflight(j)
    m=queue.register([j for j,i in pairs],'Core V4 '+group+': measured docking range and complementary obstacle-level histories, original frozen FALCON, no topology collection/PPO',repair_reason='Owner Core V4 versioned protocol; same physical protections and native worker, no change of safety limits.',rolling=True)
    c=read(CAT)if CAT.exists()else dict(schema='CORE_V4_JOB_CATALOG',jobs=[])
    assert not {i['id']for j,i in pairs}&{i['id']for i in c['jobs']}
    c['jobs'] +=[i for j,i in pairs];write(CAT,c)
    result=dict(manifest=m['manifest_path'],ids=[j['id']for j,i in pairs]);write(marker,result);return result

def run_group(group,pairs):
    reg=register(group,pairs);ids=reg['ids']
    while True:
        cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');done={r['id']for r in cp['completed']};todo=[i for i in ids if i not in done]
        write(STATE,dict(utc=queue.now(),pid=os.getpid(),status='RUNNING_NATIVE_V4'if todo else'GROUP_COMPLETED_RESEARCH_CONTINUES',group=group,registration=reg,pending_ids=todo,research_complete=False))
        if not todo:return reg
        queue.run_queue(reg['manifest'],recover=True,max_jobs=1)
        cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
        if (V/'STOP_AFTER_CURRENT.json').exists():raise SystemExit('VERSIONED_CONTROL_REPAIR_AT_NATIVE_BOUNDARY')
        if cp.get('boundary_stop_requested')or cp['status']in('GLOBAL_RESOURCE_STOP','ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):raise SystemExit(cp['status'])

def run(mode,shift,quality='q05'):
    scope()
    with (V/'coordinator.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='range':
            if quality in('q06','q06_h80'):run_group('range_'+quality+'_cloth_04',[prepare('BI_B_WALL_NOWALL',.04,quality=quality)])
            else:run_group('range_cloth_02_04',[prepare('BI_B_WALL_NOWALL',x)for x in(.02,.04)])
        elif mode=='matched':
            run_group('matched_'+quality+'_'+str(round(shift*1000)),[prepare(s,shift,tag='matched',quality=quality)for s in('BI_B_WALL_06CM','BI_B_WALL_02CM','BI_B_WALL_04CM')]+[prepare('BI_D_DENSITY_HIGH',shift,mass=.35,tag='heavy',quality=quality)])
        elif mode=='references':
            run_group('references_'+quality+'_'+str(round(shift*1000)),[prepare('BI_B_WALL_NOWALL',shift,role='reference_right',tag='ref',quality=quality),prepare('BI_D_DENSITY_HIGH',shift,mass=.35,role='reference_right',tag='ref',quality=quality)])
        elif mode=='safe-pair':
            run_group('safe_pair_'+quality,[prepare(s,shift,tag='safepair',quality=quality)for s in('BI_B_WALL_NOWALL','BI_B_WALL_06CM')])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('range','matched','references','safe-pair'),required=True);p.add_argument('--shift',type=float,default=.04);p.add_argument('--quality',choices=('q05','q06','q06_h80'),default='q05');a=p.parse_args()
    if a.shift not in(0.,.02,.04):p.error('Only the finite registered0/2/4cm comparison is implemented')
    run(a.mode,a.shift,a.quality)
