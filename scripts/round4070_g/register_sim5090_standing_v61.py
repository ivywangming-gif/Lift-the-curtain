"""Rescope eight unstarted slots after an evidenced initial-envelope failure."""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from analyze_sim5090_foundation import load_raw
from register_sim5090_standing_v57 import job
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha


def recorded_initialization():
    source=OUT/'queue/standing_v60_E1_flexed_empty'
    summary=read(source/'summary.json')
    if summary.get('failures') or summary.get('status')!='COMPLETED':
        raise RuntimeError('NO_SAFE_ACTUAL_EMPTY_SOURCE')
    raw=load_raw(source);index=int(np.argmin(abs(raw['time']-13.5)))
    stamp=float(raw['time'][index]);step=int(raw['step'][index])
    contract=read(source/'native_contract.json')
    trace=np.load(source/'standing_trace.npz');root=raw['root'][index,0]
    if abs(float(trace['time_s'][index])-stamp)>1.e-8:
        raise RuntimeError('INITIALIZATION_RAW_TRACE_ALIGNMENT')
    library_path=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
    library=read(library_path);front={}
    for part in library['parts']:
        body=part['body_index'];rot=Rotation.from_quat(trace['body_quat'][index,body][[1,2,3,0]]).as_matrix()
        pos=trace['body_pos'][index,body]
        if part['type']=='convex':
            support=float(np.max((np.asarray(part['vertices_body_m'])@rot.T+pos)[:,0]))
        elif part['type']=='sphere':
            support=float((rot@part['center_body_m']+pos)[0]+part['radius_m'])
        else:
            axis=rot@part['axis_body'];center=rot@part['center_body_m']+pos
            support=float(center[0]+abs(axis[0])*part['half_height_m']+
                          part['radius_m']*np.sqrt(max(0.,1-axis[0]**2)))
        front[part['body_name']]=max(front.get(part['body_name'],-np.inf),support-float(root[0]))
    stand_off=.46
    gaps={name:stand_off-value for name,value in front.items()}
    if min(gaps.values())<.01:
        raise RuntimeError('NO_INITIAL_NATIVE_ENVELOPE_CLEARANCE')
    source_hashes={str(source/'summary.json'):sha(source/'summary.json'),
        str(source/'native_contract.json'):sha(source/'native_contract.json'),
        str(library_path):sha(library_path)}
    for chunk in read(source/'proprio_200hz/index.json')['chunks']:
        path=Path(chunk['path']);z=np.load(path)
        if int(z['step'].min())<=step<=int(z['step'].max()):source_hashes[str(path)]=sha(path)
    path=OUT/'standing_flexed_initial_v61.json'
    write(path,dict(schema='SIM5090_RECORDED_STANDING_INITIALIZATION_V1',
        source_sha256=source_hashes,source_env=0,source_time_s=stamp,source_physics_step=step,
        joint_names=contract['joint_names'],root_state=root.tolist(),q=raw['q'][index,0].tolist(),
        qdot=raw['qdot'][index,0].tolist(),q_cmd=raw['q_cmd'][index,0].tolist(),
        upper_reference=raw['upper_ref'][index,0].tolist(),
        note='Actual empty-trial encoder state, velocity, target and reference. Only standard curriculum x/y relocation; no root-z or orientation editing.',
        offline_native_envelope_initial_clearance_m=gaps,
        chosen_stand_off_m=stand_off,minimum_initial_clearance_m=min(gaps.values())))
    return path


def register():
    target=OUT/'skill_queue_v61.json'
    if target.exists():return read(target)
    statepath=OUT/'PROGRESS_CHECKPOINT.json';state=read(statepath)
    if state.get('current_job'):raise RuntimeError('WAIT_FOR_ACTUAL_TASK_BOUNDARY')
    previous=OUT/'skill_queue_v60.json';manifest=deepcopy(read(previous))
    completed={r['id'] for r in state['completed']}
    pending=[j for j in manifest['jobs'] if j['id'] not in completed]
    if len(pending)!=8 or any((OUT/'queue'/j['id']).exists() for j in pending):
        raise RuntimeError('ONLY_RESCOPE_EIGHT_UNSTARTED_SLOTS')
    init=recorded_initialization();base=deepcopy(pending[0]);base.pop('requires_standing_motion_jobs',None)
    base['initial_pose']=str(init)
    protocol=OUT/'standing_protocol_v6_controlled_stance.json'
    new=[job(base,'standing_v61_E5_nowall_control',7130,test='contact',protocol=protocol,
             scene='BI_B_WALL_NOWALL',stand_off=.46),
         job(base,'standing_v61_E4_rigid',7130,test='contact',protocol=protocol,
             kind='rigid',scene='BI_A01_BASIC_CLOTH',stand_off=.46),
         job(base,'standing_v61_E4_left_fixed',7131,test='contact',protocol=protocol,
             scene='BI_C_LEFT_EDGE_FIXED',stand_off=.46),
         job(base,'standing_v61_E4_right_fixed',7131,test='contact',protocol=protocol,
             scene='BI_C_RIGHT_EDGE_FIXED',stand_off=.46)]
    for gap in (2,4,6,8):
        new.append(job(base,f'standing_v61_E5_wall{gap:02d}',7130,test='contact',protocol=protocol,
                       scene=f'BI_B_WALL_{gap:02d}CM',stand_off=.46))
    for j in new:
        j['requires_standing_motion_jobs']=['standing_v60_E1_flexed_empty']
        if j['id'].startswith('standing_v61_E5_wall'):
            j['requires_standing_motion_jobs'].append('standing_v61_E5_nowall_control')
    reason=('Replace8 unstarted unsafe-initialization slots after actual first-step overlap in ordinary and left-fixed curtains, '
            'and initial rigid speed guard. Use an actual stable13.5s empty-trial state with preserved q/qdot/q_cmd/root-z/orientation, '
            'audit all native collider envelopes before standard curriculum x/y relocation, stand-off.46m. '
            'Drop unstarted repeats to prioritize no-wall and2/4/6/8cm mechanisms, rigid and mirrored anchors within the unchanged163 ceiling. '
            'No old run is replayed, relabeled or deleted; prior unstarted IDs receive explicit technical supersession records.')
    timestamp=datetime.now(timezone.utc).isoformat()
    for old in pending:
        state['completed'].append(dict(id=old['id'],status='SUPERSEDED_UNSTARTED_INITIAL_STATE_FIX',
            reason=reason,actual_updates=0,native_physics_steps=0,native_launch_occurred=False,
            superseding_manifest=str(target)))
    snapshot=OUT/'queue_sources_v61';snapshot.mkdir()
    for path in Path(manifest['source_snapshot']).iterdir():
        if path.is_file():shutil.copy2(path,snapshot/path.name)
    for name in ('sim5090_falcon_foundation_contact.py','sim5090_standing_probe.py',
                 'sim5090_rgbd_validation.py','sim5090_standing_surface.py'):
        shutil.copy2(HERE/name,snapshot/name)
    manifest['jobs']+=new
    manifest.update(schema='SIM5090_STANDING_V61',revision_utc=timestamp,reason=reason,
        supersedes_manifest_sha256=sha(previous),source_snapshot=str(snapshot),
        sources={str(p.relative_to(ROOT)):sha(p) for p in snapshot.iterdir() if p.is_file()},
        queue_runner_sha256=sha(HERE/'run_sim5090_falcon_skill_queue.py'),
        new_native_invocations=8,additional_budget_native_invocations=0,
        rescheduled_unstarted_job_ids=[j['id'] for j in pending],
        new_initial_pose_sha256=sha(init),budget_ceiling=163,
        state_disposition='Superseded unstarted records are bookkeeping only, never completed experiments.')
    write(target,manifest)
    state.update(status='READY_AFTER_VERSIONED_INITIAL_STATE_REPAIR',remaining_jobs=[j['id'] for j in new],
                 last_registration_utc=timestamp,current_job=None,child_pid=None)
    write(statepath,state)
    ledgerpath=OUT/'budget_ledger.json';ledger=read(ledgerpath);last=ledger['events'][-1]
    ledger['events'].append(dict(version=last['version']+1,utc=timestamp,additional_native_invocations=0,
        new_total_native_invocations=163,additional_training_updates=0,
        new_total_training_updates=last['new_total_training_updates'],used_training_updates_before_increment=1418,
        used_native_invocations_before_increment=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log'))),
        authorization='Owner current bounded revision, rescope only within already approved remaining8 calls',reason=reason))
    write(ledgerpath,ledger)
    return manifest


if __name__=='__main__':
    m=register();print(m['schema'],m['additional_budget_native_invocations'],m['source_snapshot'])
