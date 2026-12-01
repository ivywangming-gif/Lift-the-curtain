import sys,json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
sys.path[:0]=['scripts/round4070_g','.']
from run_sim5090_v1 import ROOT,read,write,sha
out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1';rep=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
lib=read(out.parent/'sim5090_v2/native_calibration01/native_collision_library_5090.json');hand_vertices=[np.array(next(p for p in lib['parts']if p['body_name']==s+'_rubber_hand')['vertices_body_m'])for s in ('left','right')]
rows=[]
def load_trace(path):
 # Cache each compressed column once; repeated NpzFile indexing inside every
 # 50Hz command previously re-decompressed the entire column thousands of times.
 with np.load(path,allow_pickle=False)as data:return {key:data[key]for key in data.files}
ids=[j['id'] for v in (28,30,32,33) if (out/f'ordinary_rolling_request_v{v}.json').exists() for j in read(out/f'ordinary_rolling_request_v{v}.json')['jobs']]
for id in ids:
 r=out/'ordinary_skills_queue'/id
 if not(r/'ordinary_skill_result.json').exists():continue
 result=read(r/'ordinary_skill_result.json');tr=load_trace(r/'standing_trace.npz');contract=read(r/'native_contract.json');names=contract['body_names'];hids=[names.index(s+'_rubber_hand')for s in ('left','right')]
 surface_vx=[];surface_norm=[];relative_vx=[];translation=[];rotation=[]
 for h,v in enumerate(hand_vertices):
  quats=tr['body_quat'][:,hids[h]][:,[1,2,3,0]];rot=Rotation.from_quat(quats).as_matrix();offset=np.einsum('nij,vj->nvi',rot,v)
  velocity=tr['hand_link_velocity'][:,h,None,:]+np.cross(tr['hand_link_angular_velocity'][:,h,None,:],offset)
  points=tr['body_pos'][:,hids[h],None,:]+offset;root=tr['root'];bodyrot=np.cross(root[:,None,10:13],points-root[:,None,:3]);rel=velocity-root[:,None,7:10]-bodyrot
  surface_vx.append(abs(velocity[:,:,0]).max(1));surface_norm.append(np.linalg.norm(velocity,axis=-1).max(1));relative_vx.append(abs(rel[:,:,0]).max(1))
 surface_vx=np.array(surface_vx).T;surface_norm=np.array(surface_norm).T;relative_vx=np.array(relative_vx).T
 commands=read(r/'ordinary_commands.json')['rows'];phases=[]
 for phase in dict.fromkeys(tr['phase']):
  w=tr['phase']==phase;select=[c for c in commands if c['phase']==phase]
  phases.append(dict(phase=str(phase),observed_start_s=float(tr['time_s'][w].min()),observed_end_s=float(tr['time_s'][w].max()),surface_world_abs_x_peak_mps=surface_vx[w].max(0).tolist(),surface_norm_peak_mps=surface_norm[w].max(0).tolist(),surface_body_relative_x_peak_mps=relative_vx[w].max(0).tolist(),reference_governed_commands=sum(c.get('governor_scale',1)<.999 for c in select),command_rows=len(select)))
 failure=read(r/'standing_result.json').get('failure_sample');decomposition=[]
 if failure and 'hand_surface_velocity_mps'in failure:
  root=np.asarray(failure['root_state'])
  for h in range(2):
   vs=np.asarray(failure['hand_surface_velocity_mps'][h]);pts=np.asarray(failure['hand_surface_vertices_w'][h]);coherent=root[7:10]+np.cross(root[10:13],pts-root[:3]);rel=vs-coherent;j=int(np.argmax(abs(rel[:,0])));
   decomposition.append(dict(hand=h,relative_x_peak_mps=float(abs(rel[:,0]).max()),world_x_at_relative_witness_mps=float(vs[j,0]),coherent_body_x_at_witness_mps=float(coherent[j,0]),surface_total_peak_mps=float(np.linalg.norm(vs,axis=-1).max())))
 # Node motion difference against same-time paired empty is unavailable here; actual cloth nodal history retained.
 cloth=np.load(r/'cloth_states.npz') if (r/'cloth_states.npz').exists() else None;deform=np.linalg.norm(cloth['positions']-cloth['positions'][0],axis=-1) if cloth is not None else None
 rows.append(dict(id=id,run_config_sha256=sha(r/'run_config.json'),result_sha256=sha(r/'ordinary_skill_result.json'),trace_sha256=sha(r/'standing_trace.npz'),result=result,phases=phases,final_root=tr['root'][-1].tolist(),initial_root=tr['root'][0].tolist(),failure=failure,approximate_legacy_root_failure_decomposition=decomposition,relative_decomposition_scope='Recorded legacy root_state_w mixes actor pose and COM velocity; all body-relative components in this retrospective table are approximate, not corrected V3 physical proof. V30/V32/V33 actual guard uses consistent root_link_state_w. Absolute native hand velocities are exact.',cloth_peak_displacement_from_initial_m=float(deform.max()) if deform is not None else None,cloth_displacement_note='Includes gravity settling; inspect actual synchronized interaction, displacement alone not certification',actual_physics_duration_s=float(tr['time_s'][-1]),raw_physics_hz=200))
write(rep/'ORDINARY_V28_ACTUAL_EVIDENCE.json',dict(schema='ORDINARY_V28_REAL_EVIDENCE_V1',rows=rows,no_traversability_labels=True,physical_truth_for_audit_only=True))
print([(r['id'],r['result']['physical_error'],r['result']['acceptance'],r['actual_physics_duration_s'])for r in rows])

# Online own-robot estimates against same timestamp native surface audit.
# This is accuracy evidence, not proof of a causal improvement from one governor.
for row in rows:
 r=out/'ordinary_skills_queue'/row['id'];tr=load_trace(r/'standing_trace.npz');commands=read(r/'ordinary_commands.json')['rows'];names=read(r/'native_contract.json')['body_names'];ids=[names.index(s+'_rubber_hand')for s in ('left','right')]
 legal=[];native=[];stamps=[]
 for c in commands:
  if c['phase']not in ('extend','hold','retract') or'legal_surface_abs_x_mps'not in c:continue
  j=int(np.argmin(abs(tr['time_s']-c['time_s'])))
  if abs(tr['time_s'][j]-c['time_s'])>1e-6:continue
  vals=[]
  for h,v in enumerate(hand_vertices):
   rot=Rotation.from_quat(tr['body_quat'][j,ids[h]][[1,2,3,0]]).as_matrix();offset=v@rot.T
   velocity=tr['hand_link_velocity'][j,h]+np.cross(tr['hand_link_angular_velocity'][j,h],offset);vals.append(abs(velocity[:,0]).max())
  legal.append(c['legal_surface_abs_x_mps']);native.append(vals);stamps.append(c['time_s'])
 if legal:
  legal=np.array(legal);native=np.array(native);error=legal-native
  row['online_encoder_IMU_surface_estimate_audit']=dict(samples=len(legal),matched_timestamp_tolerance_s=1e-6,mean_abs_error_each_mps=np.mean(abs(error),axis=0).tolist(),max_underestimate_each_mps=np.maximum(-error,0).max(0).tolist(),native_x_peak_each_mps=native.max(0).tolist(),legal_x_peak_each_mps=legal.max(0).tolist(),causal_governor_benefit_proven=False,reason='Time parameterization and online estimator both changed; no single-factor causal ablation')
write(rep/'ORDINARY_V28_ACTUAL_EVIDENCE.json',dict(schema='ORDINARY_V28_REAL_EVIDENCE_V1',rows=rows,no_traversability_labels=True,physical_truth_for_audit_only=True))
