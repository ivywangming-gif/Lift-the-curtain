import sys,json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
sys.path[:0]=['scripts/round4070_g','.']
from run_sim5090_v1 import ROOT,read,write,sha
out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1';rep=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
ids=['ordinary_v15_instant_surface_probe_s7341','ordinary_v22_rgbd_governed_raise_dock_s7351']
loaded=[]
for name in ids:
 r=out/'ordinary_skills_queue'/name;d={};idx=read(r/'proprio_200hz/index.json')
 for ch in idx['chunks']:
  assert sha(ch['path'])==ch['sha256']
  with np.load(ch['path']) as z:
   for k in ('time','root','q','qdot','q_cmd','action','upper_ref','palm_velocity','imu_ang_vel','torso_quat'):d.setdefault(k,[]).append(z[k])
 d={k:np.concatenate(v) for k,v in d.items()};cmd=read(r/'ordinary_commands.json')['rows'];motion=next(x['time_s'] for x in cmd if x['phase']=='extend');d['relative']=d['time']-motion
 loaded.append((r,d,cmd,motion))
rows=[]
for r,d,cmd,motion in loaded:
 t=d['time'];sel=(t>=motion-1)&(t<motion)
 conf=read(r/'run_config.json');tele=read(r/'native_contract.json');names=read(r/'native_body_inventory.json')
 res=read(r/'ordinary_skill_result.json');qt=d['root'][sel,0,3:7].mean(0);yaw=Rotation.from_quat(qt[[1,2,3,0]]).as_euler('xyz')[2]
 row=dict(id=r.name,motion_origin_s=motion,actual_initial_root=d['root'][sel,0,:7].mean(0).tolist(),yaw_rad=float(yaw),initial_tip_gap_m=res.get('initial_tip_gap_m'),initial_joint_q=d['q'][sel,0].mean(0).tolist(),initial_qdot_rms=float(np.sqrt((d['qdot'][sel,0]**2).mean())),
 initial_torso_quat=d['torso_quat'][sel,0].mean(0).tolist(),protocol_sha256=sha(conf['standing_protocol']),
 physical_stop=res.get('physical_error'),maximum_depth_before_observed_end_m=res['peak_depth_behind_initial_plane_m'])
 for prefix in (2.,4.,6.):
  w=(d['relative']>=0)&(d['relative']<=prefix)
  row[f'prefix_{prefix:g}s']=dict(actual_pd_tracking_rmse_rad=float(np.sqrt(((d['q_cmd'][w,0]-d['q'][w,0])**2).mean())),actor_rms=float(np.sqrt((d['action'][w,0]**2).mean())),reference_last_progress=max(x['alpha'] for x in cmd if x['time_s']<=motion+prefix))
 rows.append(row)
# Match both by actual commanded spatial-path alpha, and separately by relative time.
pairs=[]
a=loaded[0];b=loaded[1]
for alpha in (.1,.2,.3,.347):
 values=[]
 for r,d,cmd,motion in loaded:
  seq=[x for x in cmd if x['phase']=='extend'];c=min(seq,key=lambda x:abs(x['alpha']-alpha));i=np.argmin(abs(d['time']-c['time_s']))
  values.append(dict(id=r.name,alpha=c['alpha'],relative_time_s=c['time_s']-motion,governor_scale=c.get('governor_scale'),root=d['root'][i,0,:7].tolist(),tracking_rms_rad=float(np.sqrt(((d['q_cmd'][i,0]-d['q'][i,0])**2).mean())),actor_rms=float(np.sqrt((d['action'][i,0]**2).mean()))))
 pairs.append(dict(requested_alpha=alpha,observations=values))
report=dict(schema='CONTROLLED_VS_AUTODOCK_PREFIX_PROGRESS_V1',rows=rows,matched_reference_progress=pairs,
 conclusion='V22 stopped at alpha~.347 by a right-hand surface-speed technical guard while governor0. Its truncated5.46/8.46cm is not workspace maximum. Initial gaps comparable; root yaw/torso and actual dynamic states differ. Full final position comparison is invalid.',
 truth_scope='Native body/world states retrospective only, excluded from deployed input',no_causal_uniqueness_claim=True)
write(rep/'CONTROLLED_VS_RGBD_V22_PREFIX_AUDIT.json',report)

# Full orientation and joint-group comparisons, using matching actual progress.
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
for row,(r,d,cmd,motion) in zip(rows,loaded):
 tr=np.load(r/'standing_trace.npz');contract=read(r/'native_contract.json');names=contract['joint_names'];body_names=contract['body_names']
 initial_window=(d['time']>=motion-1)&(d['time']<motion)
 initial_index=int(np.argmin(abs(tr['time_s']-(motion-.1))))
 hand_ids=[body_names.index(s+'_rubber_hand') for s in ('left','right')]
 row['initial_hand_quat_wxyz']=tr['body_quat'][initial_index,hand_ids].tolist()
 row['joint_groups']={}
 for side in ('left','right'):
  indices=[i for i,n in enumerate(names) if n.startswith(side) and any(s in n for s in ('shoulder','elbow','wrist'))]
  row['joint_groups'][side]=dict(names=[names[i]for i in indices],q_mean=d['q'][initial_window,0][:,indices].mean(0).tolist(),q_cmd_mean=d['q_cmd'][initial_window,0][:,indices].mean(0).tolist())
 row['requested_final_reference_14']=read(read(r/'run_config.json')['standing_protocol'])['joint_reference_path'][-1]
 row['reference_governed_samples']=sum(c.get('governor_scale',1)<.999 for c in cmd if c['phase']=='extend')
 for pair in pairs:
  item=next(v for v in pair['observations']if v['id']==r.name);target_time=motion+item['relative_time_s'];i=int(np.argmin(abs(d['time']-target_time)));j=int(np.argmin(abs(tr['time_s']-target_time)))
  item.update(hand_tip_world_m=tr['tip'][j].tolist(),hand_quat_wxyz=tr['body_quat'][j,hand_ids].tolist(),hand_link_velocity_mps=tr['hand_link_velocity'][j].tolist(),hand_angular_velocity_radps=tr['hand_link_angular_velocity'][j].tolist(),q=d['q'][i,0].tolist(),q_cmd=d['q_cmd'][i,0].tolist(),actor_action=d['action'][i,0].tolist(),upper_reference=next(c['upper_reference']for c in cmd if abs(c['time_s']-target_time)<.001))
# Exact failed native step: decompose each surface vertex, not palm-center speed.
r,d,cmd,motion=loaded[1];sample=read(r/'standing_result.json')['failure_sample'];root=np.asarray(sample['root_state']);components=[]
for h in range(2):
 vertices=np.asarray(sample['hand_surface_vertices_w'][h]);vel=np.asarray(sample['hand_surface_velocity_mps'][h]);j=int(np.argmax(abs(vel[:,0])));rotation=np.cross(root[10:13],vertices[j]-root[:3]);rel=vel[j]-root[7:10]-rotation
 components.append(dict(hand=h,vertex_index=j,world_velocity_mps=vel[j].tolist(),body_translation_mps=root[7:10].tolist(),body_rotation_at_vertex_mps=rotation.tolist(),hand_relative_component_mps=rel.tolist(),surface_total_norm_mps=float(np.linalg.norm(vel[j]))))
report.update(exact_failure_decomposition=dict(time_s=sample['time_s'],phase=sample['phase'],components=components,scope='Absolute native velocities exact; legacy root_state_w uses COM velocity with actor pose, body decomposition approximate. New V3 uses root_link_state_w.'),source_trace_sha256={r.name:sha(r/'standing_trace.npz')for r,_,_,_ in loaded})
report['historical_motor_limits']=read(r/'native_motor_limit_readback.json')
write(rep/'CONTROLLED_VS_RGBD_V22_PREFIX_AUDIT.json',report)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(4,1,figsize=(11,11),sharex=True)
for r,d,cmd,motion in loaded:
 tr=np.load(r/'standing_trace.npz');relative=tr['time_s']-motion;w=(relative>=0)&(relative<=7.1);label='controlled success'if'v15_'in r.name else'RGBD dock truncated'
 axes[0].plot(relative[w],100*(tr['tip'][w,0,0]-.72),label=label+' L');axes[0].plot(relative[w],100*(tr['tip'][w,1,0]-.72),'--',label=label+' R')
 t=np.array([c['time_s']-motion for c in cmd]);x=(t>=0)&(t<=7.1)
 axes[1].plot(t[x],np.array([c['alpha']for c in cmd])[x],label=label);axes[1].plot(t[x],np.array([c.get('governor_scale',1)for c in cmd])[x],':',alpha=.6,label=label+' governor')
 w=(d['relative']>=0)&(d['relative']<=7.1)
 axes[2].plot(d['relative'][w],np.sqrt(((d['q_cmd'][w,0]-d['q'][w,0])**2).mean(-1)),label=label)
 axes[3].plot(d['relative'][w],np.sqrt((d['action'][w,0]**2).mean(-1)),label=label)
for ax,title in zip(axes,['Fixed native tip depth (cm), no post-stop samples','Actual reference alpha and governor','PD tracking RMS (rad),29 joints','Actual actor action RMS']):ax.set_ylabel(title);ax.legend(fontsize=8);ax.grid(alpha=.25)
axes[-1].set_xlabel('Seconds from first EXTEND command (matched prefix)');fig.tight_layout();folder=rep/'ORDINARY_SKILL_FIGURES';folder.mkdir(exist_ok=True);fig.savefig(folder/'CONTROLLED_V22_MATCHED_PREFIX.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
tr=np.load(loaded[1][0]/'standing_trace.npz');axes[0].plot(tr['time_s'],tr['root'][:,0],label='native X (audit only)');axes[0].legend();axes[0].set_ylabel('world X (m)')
c=loaded[1][2];t=np.array([v['time_s']for v in c]);axes[1].plot(t,[v['body_command'][0]for v in c],label='actual commanded vx');axes[1].plot(t,[v['body_command'][2]for v in c],label='yaw rate command');axes[1].legend();axes[1].set_ylabel('commands')
axes[2].plot(t,[v['alpha']for v in c],label='probe alpha');axes[2].plot(t,[v.get('governor_scale',1)for v in c],label='governor');axes[2].legend();axes[2].set_xlabel('Actual simulation time (s)')
for ax in axes:ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(folder/'V22_APPROACH_REFERENCE_AND_BODY_MOTION.png',dpi=160);plt.close(fig)
print('Updated exact failure decomposition:',components)
