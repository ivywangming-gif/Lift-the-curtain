"""Register actual-state matched mechanisms after two safe empty calibrations."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from analyze_sim5090_foundation import load_raw
from register_sim5090_standing import append_batch
from register_sim5090_standing_v57 import job
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha


def initialization():
    source=OUT/'queue/standing_v64_E1_native_tip_empty'
    result=read(source/'standing_result.json')
    if result['physical_error'] or not result['program_complete']:
        raise ValueError('ACTUAL_EMPTY_CALIBRATION_REQUIRED')
    raw=load_raw(source);z=np.load(source/'standing_trace.npz')
    i=int(np.argmin(abs(raw['time']-13.5)));root=raw['root'][i,0];step=int(raw['step'][i])
    if abs(z['time_s'][i]-raw['time'][i])>1.e-8:raise ValueError('UNALIGNED_SOURCE')
    library_path=OUT.parent/'sim5090_v2/native_calibration01/native_collision_library_5090.json'
    front={}
    for part in read(library_path)['parts']:
        b=part['body_index'];rot=Rotation.from_quat(z['body_quat'][i,b][[1,2,3,0]]).as_matrix();pos=z['body_pos'][i,b]
        if part['type']=='convex':support=np.max((np.asarray(part['vertices_body_m'])@rot.T+pos)[:,0])
        elif part['type']=='sphere':support=(rot@part['center_body_m']+pos)[0]+part['radius_m']
        else:
            axis=rot@part['axis_body'];center=rot@part['center_body_m']+pos
            support=center[0]+abs(axis[0])*part['half_height_m']+part['radius_m']*np.sqrt(max(0,1-axis[0]**2))
        name=part['body_name'];front[name]=max(front.get(name,-np.inf),float(support-root[0]))
    stand=.420;gaps={k:stand-v for k,v in front.items()}
    if min(gaps.values())<.024:raise ValueError('NATIVE_ENVELOPE_INITIAL_CLEARANCE')
    sources={str(source/p):sha(source/p) for p in ('summary.json','native_contract.json','standing_trace.npz')}
    sources[str(library_path)]=sha(library_path)
    for chunk in read(source/'proprio_200hz/index.json')['chunks']:
        p=Path(chunk['path']);a=np.load(p)
        if int(a['step'].min())<=step<=int(a['step'].max()):sources[str(p)]=sha(p)
    path=OUT/'standing_native_tip_initial_v65.json'
    write(path,dict(schema='SIM5090_RECORDED_STANDING_INITIALIZATION_V1',source_sha256=sources,
        source_env=0,source_time_s=float(raw['time'][i]),source_physics_step=step,
        joint_names=read(source/'native_contract.json')['joint_names'],root_state=root.tolist(),
        q=raw['q'][i,0].tolist(),qdot=raw['qdot'][i,0].tolist(),q_cmd=raw['q_cmd'][i,0].tolist(),
        upper_reference=raw['upper_ref'][i,0].tolist(),
        note='Actual safe V64 empty calibration state. Standard x/y curriculum relocation only; no root-z/orientation/velocity editing.',
        offline_native_envelope_initial_clearance_m=gaps,chosen_stand_off_m=stand,
        minimum_initial_clearance_m=min(gaps.values()),source_fixed_tip_world_m=z['tip'][i].tolist()))
    return path


def register():
    target=OUT/'skill_queue_v65.json'
    if target.exists():return read(target)
    init=initialization();protocol=OUT/'standing_protocol_v8_aligned_native_tip.json'
    base=deepcopy(next(j for j in read(OUT/'skill_queue_v64.json')['jobs'] if j['id']=='standing_v64_E1_native_tip_empty'))
    base['initial_pose']=str(init);base.pop('requires_standing_motion_jobs',None)
    jobs=[]
    for name,kind,scene,stand in [
        ('empty_pair','empty',None,.420),('nowall','normal','BI_B_WALL_NOWALL',.420),
        ('rigid','rigid','BI_A01_BASIC_CLOTH',.440),
        *[(f'wall{gap:02d}','normal',f'BI_B_WALL_{gap:02d}CM',.420) for gap in (2,4,6,8)],
        ('left_fixed','normal','BI_C_LEFT_EDGE_FIXED',.420),
        ('right_fixed','normal','BI_C_RIGHT_EDGE_FIXED',.420)]:
        task=job(base,'standing_v65_'+name,7210,test='contact',protocol=protocol,kind=kind,scene=scene,stand_off=stand,episode_s=55.,rate=.15)
        task['requires_standing_motion_jobs']=['standing_v64_E1_native_tip_empty']
        if kind!='empty':task['requires_standing_motion_jobs'].append('standing_v65_empty_pair')
        jobs.append(task)
    m=append_batch(jobs,'Owner current concrete repair request: actual-state matched empty/no-wall/board/2/4/6/8cm/mirrored anchors. Fixed native foremost tip, aligned initial hands, unchanged motor/surface guards, bounded actual PD-load release. Board uses actual front0.70 rather than cloth plane0.72. No PPO and no supervised traversability labels. Nine finite physics jobs after two completed empty calibrations; within additional16-call repair window.')
    snapshot=Path(m['source_snapshot']);(snapshot/'sim5090_standing_preflight.py').write_bytes((HERE/'sim5090_standing_preflight.py').read_bytes())
    m['sources']={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()}
    m['startup_preflight_required']=True;m['zero_step_circuit_breaker']=True
    m['owner_current_bounded_window']=dict(previous_ceiling=163,max_additional_native=16,registered_physics_to_date=11,render_allowance=2,PPO_added=0)
    write(target,m);return m


if __name__=='__main__':
    m=register();print(m['schema'],m['new_native_invocations'])
