"""Diagnosis-first opt-in queue. No old labels, weights or ledger are rewritten."""
import os,sys,json,copy,time,fcntl,subprocess,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'scripts/round4070_g')]
from run_sim5090_expa_r5 import D,V,BASE,read,write,sha,queue,immutable,catalog,done,build,run_task,design,heartbeat
from sim5090_r2m_final import register_dr
OUT=D/'r2m_final_v1/quality_repair_v2';REV='R2M_EFFECTIVE_PROBE_V2'
REQUEST=Path('/home/ivy/.codex/attachments/9e721fc9-af2d-444a-b23c-6f7d9d66f2a7/Pasted text.txt')

def state(phase,**kwargs):write(OUT/'CHECKPOINT.json',dict(utc=queue.now(),status='RUNNING',phase=phase,coordinator_pid=os.getpid(),research_complete=False,**kwargs))

def prepare(row,free=False):
 row=copy.deepcopy(row);row['execution_revision']=REV;register_dr(row)
 if row.get('quality_dock_offset_m') is not None:row['execution_revision']=REV+f'_RGBD_DOCK_{round(float(row["quality_dock_offset_m"])*100):02d}CM'
 if row.get('quality_stance_response'):row['execution_revision']+='_STANCE_V1'
 if row.get('quality_visible_start_extra_m') is not None:row['execution_revision']+=f'_FAR{round(float(row["quality_visible_start_extra_m"])*100):02d}CM'
 if row['scene'] in ('S3','S4','S5','S6'):row['mode']='rgbd'
 row['r2m_final_dr']['camera_delay_frames']=0 if free else row['r2m_final_dr']['camera_delay_frames']
 j,i=build(row);p=read(j['standing_protocol']);p.update(core_protocol_data_version=REV,expa_reference_response_revision='R2M_FREE_RESPONSE_ENVELOPE_V2',free_response_envelope_rad=[.02378111,.02378111],free_response_margin_rad=.012,free_response_source='ordinary_core_align_v3_BI_A03_EMPTY_CONTROL_controlled_s7364; measured maximum empty tracking increase, conservative common envelope; new paired validation required')
 p.pop('core_v4_first_response_hold_grace_s',None)
 # All nine branches use the same already verified stopped-shoulder revision.
 p['core_alignment_readiness_revision']='R2M_STANDING_SHOULDER_TARGET_V1'
 contract=REV
 if row.get('quality_dock_offset_m') is not None:
  offset=float(row['quality_dock_offset_m'])
  if offset not in (.02,.04):raise ValueError('UNREGISTERED_RGBD_DOCK_CLOSURE')
  contract=REV+f'_RGBD_DOCK_{round(offset*100):02d}CM'
  p.update(core_dock_stand_off_m=.405-offset,core_protocol_data_version=contract,
      rgbd_dock_closure_revision='EXPLICIT_VISIBLE_PLANE_STANDOFF_V1',
      docking_offset_m=offset,docking_geometry_truth_input=False)
 if row.get('quality_stance_response'):
  contract+='_STANCE_V1'
  p.update(core_protocol_data_version=contract,standing_retreat_response_revision='R2M_LEGAL_STANCE_RESPONSE_V1',standing_retreat_reference_limit_m=.04,standing_retreat_persistence_s=.15)
 if row.get('quality_visible_start_extra_m') is not None:
  extra=float(row['quality_visible_start_extra_m'])
  if extra!=.55 or row['mode']!='rgbd':raise ValueError('UNREGISTERED_VISIBLE_RGBD_START')
  # Authored task initialization only. The close PVC camera clipped both
  # aperture edges; begin farther away so the existing sensor can observe them.
  # The subsequent dock/heading controller still receives no native geometry.
  j['cloth_stand_off_m']+=extra
  contract+=f'_FAR{round(extra*100):02d}CM'
  p.update(core_protocol_data_version=contract,visible_start_revision='ONBOARD_APERTURE_VISIBILITY_START_V1',visible_start_extra_m=extra)
 if row['scene']=='S7':
  p.update(feedback_leg_time_budget_s=50.,postdecision_execution_revision='EXPA_ROUTE_LEG_50S_V1')
  i['postdecision_execution_revision']='EXPA_ROUTE_LEG_50S_V1'
 tag=queue.digest([row,REV,'free' if free else 'contact'])[:20];name=f'r2m_quality_v2_{row["split"]}_{row["scene"]}_{"free" if free else "reference"}_{tag}'
 if free:
  a=read(j['scene_config']);a=copy.deepcopy(a);g=a['scene_config']['geometry'];shift=.45;g['center_x_m']+=shift
  if a['scene_config'].get('wall'):a['scene_config']['wall']['fixed']=False
  a['scene_config'].pop('physical_config_id',None);a['physical_config_id']=a['scene_config']['physical_config_id']=queue.digest(a['scene_config'])[:16]
  path=OUT/'configs'/f'{name}.json';immutable(path,a);j['scene_config']=i['scene_config']=str(path)
  # Foundation reset computes root x = plane - standoff. Moving both by shift
  # preserves the actual authored robot state while moving the cloth away.
  j['cloth_stand_off_m']+=shift;p['core_role']='probe';p['core_rgbd_approach']=False;p['diagnostic_no_contact_control']=True
  i['role']='diagnostic_no_contact';i['no_supervision']=True;i['physical_config_id']=a['physical_config_id']
  from sim5090_expa_registry import identities
  i.update(**identities(a['scene_config']))
 pp=OUT/'protocols'/f'{name}.json';immutable(pp,p)
 j.update(id=name,standing_protocol=str(pp));i.update(id=name,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),protocol_revision=contract,acquisition_contract=contract,r5_design=row,repair_revision=REV)
 return j,i

def execute(row,free=False):
 j,i=prepare(row,free)
 def save_actual(wall):
  target=OUT/'actual'/f'{i["id"]}.json';run=Path(i['run'])
  if not target.exists() and (run/'ordinary_skill_result.json').exists() and (run/'summary.json').exists():
   result=read(run/'ordinary_skill_result.json');summary=read(run/'summary.json')
   write(target,dict(item=i,wall_clock_total_s=wall,recovered_from_original_result_without_physics_replay=wall is None,result_summary={k:result.get(k) for k in ['phase','physical_error','technical_error','acceptance','native_steps']},summary=summary))
 if i['id'] in done():save_actual(None);return i
 state('actual paired physics',task=i['id'],scene=row['scene'],free_control=free)
 start=time.time()
 try:run_task(j,i)
 finally:save_actual(time.time()-start)
 return i

def run():
 OUT.mkdir(parents=True,exist_ok=True)
 if os.environ.get('R2M_NATIVE_RUNTIME_INITIALIZED')!='1':
  env=queue.runtime_environment();env['R2M_NATIVE_RUNTIME_INITIALIZED']='1';os.execve(sys.executable,[sys.executable,'-u',__file__],env)
 from pxr import Usd
 with (V/'coordinator.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with queue.queue_lock():
   p=BASE/'ORDINARY_SKILLS_CHECKPOINT.json';c=read(p)
   if c.get('worker_pid') or c.get('current_job'):raise RuntimeError('LIVE_WORKER_MUST_FINISH')
   c['boundary_stop_requested']=False;write(p,c)
  threading.Thread(target=heartbeat,daemon=True).start()
  immutable(OUT/'OWNER_REQUEST.json',dict(path=str(REQUEST),sha256=sha(REQUEST),no_PPO=True,network_parameters=195457,old_protocol_evidence_preserved=True))
  path=OUT/'PRIORITY_REGISTRATION.json'
  if path.exists():rows=read(path)['rows']
  else:
   # Train/development conditions only. Calibration error families stay out.
   existing=[i for i in catalog() if i['method']=='REFERENCE' and i['split']=='train' and i['scene_family'] in ('S1','S2','S3','S4','S5','S6','S7','S8','S9')]
   rows=[]
   for scene in ('S1','S2','S4','S5','S6','S3','S7','S8','S9'):
    r=copy.deepcopy(next(i['r5_design'] for i in existing if i['scene_family']==scene));r['mode']='controlled' if scene in ('S1','S2') else 'rgbd';rows.append(r)
   immutable(path,dict(revision=REV,rows=rows,priority='paired no-contact; ordinary; heavy; wall2/4/6; bare/PVC/mesh/rail; quality before any retraining',old_and_new_exploration_protocols_not_pooled=True))
  execute(rows[0],free=True)
  for row in rows:execute(row)
  state('paired batch completed; evaluate actual motion before scaling',completed_ids=[i['id'] for i in catalog() if i.get('repair_revision')==REV],next='quality evaluation, causal feature export and quality-specific cohort; no automatic blind retraining')

if __name__=='__main__':run()
