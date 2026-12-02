"""Verify Core-v1 native runs and assemble legal causal histories and labels."""
from pathlib import Path
import json,hashlib
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_core_v1'
RUNS=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue'
REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_core_v1'
ROLES={'train','validation','calibration','test','confirmation'}

def _source(row):
    if not row.get('path') or sha(row['path'])!=row.get('sha256'):raise ValueError('CORE_CHUNK_HASH_MISMATCH')
    return np.load(row['path'],allow_pickle=False)

def history(run):
    result=read(run/'core_trial_result.json');index=read(run/'legal_proprio_200hz/index.json')
    if result['schema']!='CORE_V1_PHYSICAL_TRIAL' or index['schema']!='CORE_V1_LEGAL_PROPRIO':raise ValueError('CORE_SCHEMA_MISMATCH')
    chunks=[]
    for m in index['chunks']:
        p=Path(m['path'])
        if not p.is_absolute():p=run/p
        if sha(p)!=m['sha256']:raise ValueError('CORE_RAW_SHA_MISMATCH')
        with np.load(p,allow_pickle=False)as d:chunks.append({k:d[k].copy()for k in d.files})
    if not chunks:raise ValueError('CORE_NO_RAW_CHUNKS')
    raw={k:np.concatenate([c[k]for c in chunks])for k in chunks[0]}
    if len(np.unique(raw['step']))!=len(raw['step']) or np.any(np.diff(raw['step'])!=1):raise ValueError('CORE_PHYSICS_STEPS_GAPPED_OR_DUPLICATE')
    if not np.allclose(np.diff(raw['time']),.005,atol=1e-7):raise ValueError('CORE_NOT_NATIVE_200HZ')
    truncated=result['observation_cutoff_step'] is None
    cutoff=int(raw['step'][-1])if truncated else int(result['observation_cutoff_step'])
    keep=(raw['step']<=cutoff) & np.isin(raw['phase'],['ADVANCE','HOLD'])
    if keep.sum()<4:raise ValueError('CORE_INSUFFICIENT_PROBE_HISTORY')
    raw={k:v[keep]for k,v in raw.items()}
    # Encoder FK + legal foot/IMU odometry creates the only hand trajectory used by models.
    if 'own_pose' in raw:pose=raw['own_pose']
    else:
        commands=read(run/'ordinary_commands.json')['rows'];stamps=np.array([r['time_s']for r in commands]);at=np.maximum(0,np.searchsorted(stamps,raw['time'],side='right')-1)
        pose=np.array([commands[j]['odometry']for j in at])
    fk=raw['fk'];world=np.einsum('nij,nhj->nhi',pose[:,:3,:3],fk)+pose[:,None,:3,3]
    vel=np.zeros_like(world);vel[1:]=(world[1:]-world[:-1])/.005
    use=np.arange(0,len(raw['step']),10)
    phases=('STAND_SETTLE','ADVANCE','HOLD','RETRACT','REFERENCE_PASSAGE')
    names=[];groups=[];cols=[]
    def add(name,group,value):names.append(name);groups.append(group);cols.append(np.asarray(value).reshape(len(use),-1))
    joint_names=index['joint_names']
    if len(joint_names)!=raw['q'].shape[1]:raise ValueError('CORE_JOINT_SCHEMA_MISMATCH')
    for label,key in (('position','q'),('velocity','qdot'),('target','q_cmd'),('effort','effort')):
        for j,name in enumerate(joint_names):
            arm=any(k in name for k in ('shoulder','elbow','wrist'))
            side=('left'if name.startswith('left_')else'right')if arm else'body'
            add(f'{label}/{name}',side,raw[key][use,j])
    for j,name in enumerate(joint_names):
        arm=any(k in name for k in ('shoulder','elbow','wrist'))
        side=('left'if name.startswith('left_')else'right')if arm else'body'
        add(f'tracking_error/{name}',side,raw['q_cmd'][use,j]-raw['q'][use,j])
    initial=world[0]
    from sim5090_falcon_foundation import ArmKinematics
    from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
    bank=read(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1/foundation_reference_bank_v2.json');kin=ArmKinematics(bank['urdf'])
    protocol=read(read(run/'run_config.json')['standing_protocol'])
    refs=[]
    for i in use:
        qmap=dict(zip(joint_names,raw['q'][i]));qmap.update(zip(OFFICIAL_POLICY_JOINT_ORDER[15:],raw['upper_ref'][i]));points=[]
        for h,side in enumerate(('left','right')):
            tr=kin.pose(side+'_rubber_hand',qmap);point=tr[:3,3]+tr[:3,:3]@np.asarray(protocol['fixed_tip_offsets_m'][h]);points.append(pose[i,:3,:3]@point+pose[i,:3,3])
        refs.append(points)
    refs=np.asarray(refs);refs-=refs[:1]
    for h,side in enumerate(('left','right')):
        add(f'{side}/reference_progress/x',side,refs[:,h,0])
        for axis,dim in zip(('x','y','z'),range(3)):
            add(f'{side}/hand_fk/{axis}',side,raw['fk'][use,h,dim])
            add(f'{side}/delta/{axis}',side,world[use,h,dim]-initial[h,dim])
            add(f'{side}/velocity/{axis}',side,vel[use,h,dim])
    for i,label in enumerate(('x','y','z')):
        add(f'body/imu_angular_velocity_{label}','body',raw['imu_ang_vel'][use,i])
        add(f'body/projected_gravity_{label}','body',raw['gravity'][use,i])
        if i<raw['own_velocity'].shape[1]:add(f'body/odometry_velocity_{label}','body',raw['own_velocity'][use,i])
    add('body/ankle_fk_height','body',raw['own_height'][use])
    for i,label in enumerate(('forward','lateral','yaw_rate')):add(f'action/base_{label}','action',raw['base_command'][use,i])
    for j in range(raw['upper_ref'].shape[1]):add(f'action/upper_reference_{j}','action',raw['upper_ref'][use,j])
    plan=raw['planned_upper'][use]
    for h,hname in enumerate(('100ms','250ms','500ms')):
        for j in range(plan.shape[2]):add(f'known_plan/{hname}/upper_reference_{j}','action',plan[:,h,j])
    for phase in phases:add(f'v5_phase/{phase}','body',(raw['phase'][use]==phase).astype(np.float32))
    for c,label in ((1,'left'),(2,'right')):add(f'candidate/{label}','action',(raw['candidate'][use]==c).astype(np.float32))
    add('observation/valid','body',raw['valid'][use].astype(np.float32))
    x=np.column_stack(cols).astype(np.float32)
    t=raw['time'][use].astype(np.float64)
    target=OUT/'histories'/f'{run.name}_probe_prefix.npz';target.parent.mkdir(parents=True,exist_ok=True)
    content=dict(observations=x,timestamps=t,feature_names=np.array(names),feature_groups=np.array(groups),phase=raw['phase'][use])
    same=False
    if target.exists():
        with np.load(target,allow_pickle=False)as old:
            same=set(old.files)==set(content)and all(np.array_equal(old[k],v)for k,v in content.items())
    # Re-ingestion must not change ZIP timestamps and thus invalidate a frozen
    # training manifest when the actual observations have not changed.
    if not same:
        tmp=target.with_suffix('.tmp')
        with tmp.open('wb')as f:np.savez_compressed(f,**content)
        tmp.replace(target)
    return dict(observations_path=str(target.relative_to(ROOT)),observations_sha256=sha(target),
        samples=len(use),cutoff_step=cutoff,truncated_technical=truncated,cutoff_s=float(t[-1]),
        feature_count=len(names),schema='CORE_V1_LEGAL_CAUSAL_20HZ',probe_complete=result['probe_complete'])

def _passage_proof(run):
    r=read(run/'ordinary_skill_result.json');c=read(run/'core_trial_result.json')
    ok=(r.get('phase')=='complete' and not r.get('technical_error') and not r.get('physical_error')
        and not r.get('failures') and r.get('acceptance',{}).get('passage') is True
        and bool(r.get('full_body_passage_records')))
    if not ok:return None
    fb=read(run/'feedback_navigation.json');commands=read(run/'ordinary_commands.json')
    records=commands.get('rows',[]);target=next((q.get('visual_target_odom_m')for q in reversed(records)if q.get('visual_target_odom_m')is not None),None)
    position=next((np.asarray(q['odometry'])[:3,3]for q in reversed(records)if q.get('odometry')is not None),None)
    if target is None or position is None or np.linalg.norm(position[:2]-np.asarray(target)[:2])>.10:return None
    native=np.load(run/'native_states.npz',allow_pickle=False);cloth=np.load(run/'cloth_states.npz',allow_pickle=False)
    from audit_sim5090_cloth import prepared_parts
    from audit_sim5090_cloth import world_aabb
    from collision_clearance import _rotations
    library=read(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
    body=native['body'][-1,0];rot,_=_rotations(body[:,3:7],1e-4)
    minimum=min(world_aabb(g['aabb'],rot[p['body_index']],body[p['body_index'],:3])[0][0]for p,g in prepared_parts(library))
    separation=float(minimum-np.max(cloth['positions'][-1,:,0]))
    if separation<.05:return None
    return dict(valid=True,complete_cloth_behind_native_body_gap_m=separation,full_body_record=r['full_body_passage_records'][-1],goal_error_m=float(np.linalg.norm(position[:2]-np.asarray(target)[:2])),map_source=fb.get('map',{}).get('source'))

def update():
    catalog=read(OUT/'job_catalog_v1.json')['jobs'];records=[]
    for item in catalog:
        run=Path(item['run']);record={**item,'status':'NOT_RUN'}
        if item.get('cancelled_before_native'):record['status']='CANCELLED_BEFORE_NATIVE';records.append(record);continue
        if not (run/'core_trial_result.json').exists():records.append(record);continue
        try:
            raw=history(run);r=read(run/'ordinary_skill_result.json')
            clean=not(r.get('physical_error')or r.get('technical_error')or r.get('failures'))
            record.update(status='PHYSICS_VALID_UNLABELLED'if clean else'TECHNICALLY_BLOCKED',history=raw,run_result_sha256=sha(run/'ordinary_skill_result.json'),technical_reason=r.get('physical_error')or r.get('technical_error')or r.get('failures'))
            if item['role'].startswith('reference_'):
                proof=_passage_proof(run);record['passage_proof']=proof
                if proof:record['label']=1
                else:record['label']='U'
            elif item['role']=='probe':
                initial=read(run/'core_initial_rigid_clearance.json')if(run/'core_initial_rigid_clearance.json').exists()else None
                contacts=read(run/'native_contact_audit.json')if(run/'native_contact_audit.json').exists()else{}
                record['independent_block_proof']=dict(initial_clearance=initial,contact_audit=contacts)
            records.append(record)
        except Exception as exc:record.update(status='TECHNICALLY_BLOCKED',error=f'{type(exc).__name__}:{exc}');records.append(record)
    write(OUT/'run_audit_v1.json',dict(schema='CORE_V1_RUN_AUDIT',jobs=records,updated_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),labels_are_independent=True,technical_failures_never_become_blocked=True))
    return records

def assemble():
    audit=read(OUT/'run_audit_v1.json')['jobs'];catalog=read(OUT/'job_catalog_v1.json')['jobs']
    rows={r['id']:r for r in audit};groups={}
    family_roles={};physical_roles={}
    for item in catalog:
        role=item['split'].lower()
        for identity,table in ((item['matched_family'],family_roles),(item['physical_config_id'],physical_roles)):
            if identity in table and table[identity]!=role:raise ValueError('CORE_PHYSICAL_OR_MATCHED_FAMILY_SPLIT_LEAKAGE')
            table[identity]=role
        groups.setdefault((item['matched_family'],item['seed'],item['scene_id']),[]).append(item)
    episodes=[];partial=[];label_evidence=[]
    for (family,seed,sid),items in sorted(groups.items()):
        split=items[0]['split'].lower()
        if split not in ROLES or any(x['split'].lower()!=split for x in items):raise ValueError('MATCHED_FAMILY_CROSSES_SPLIT')
        byrole={x['role']:x for x in items}
        probe=byrole.get('probe');probe_row=rows.get(probe['id'])if probe else None
        if probe_row and probe_row.get('history'):
            run=Path(probe['run']);scene=read(run/'effective_scene.json')['asset']['scene_config'];wall=scene.get('wall')
            quality=probe_row['status']=='PHYSICS_VALID_UNLABELLED' and probe_row['history']['probe_complete']
            blocked=False;proof={}
            if wall and quality:
                init=read(run/'core_initial_rigid_clearance.json')if(run/'core_initial_rigid_clearance.json').exists()else{}
                cloth=np.load(run/'cloth_states.npz',allow_pickle=False)if(run/'cloth_states.npz').exists()else None
                deformation=0.
                if cloth is not None and len(cloth['positions'])>2:
                    pos=cloth['positions'];t=cloth['time'];cut=probe_row['history']['cutoff_s'];pre=pos[np.argmin(abs(t-max(0.,cut-6.)))];end=pos[np.argmin(abs(t-cut))]
                    deformation=float(np.max(np.linalg.norm(end-pre,axis=-1)))
                result=read(run/'ordinary_skill_result.json');events=read(run/'core_trial_result.json').get('blocked_reference_events',[])
                contact=read(run/'native_contact_audit.json')if(run/'native_contact_audit.json').exists()else{}
                interaction=bool(events or contact.get('reported_contact_points',0)>0 or deformation>=.01)
                asset=read(run/'effective_scene.json')['asset'];geo=scene['geometry']
                spans=bool(wall.get('fixed') and wall['width_m']+1e-6>=geo['width_m'] and wall['height_m']>=geo['height_m']+geo['bottom_z_m']-.02)
                valid=bool(result.get('acceptance',{}).get('full_return') and init.get('minimum_native_AABB_gap_m',-1)>=.005 and interaction and spans)
                blocked=valid
                proof=dict(valid_physical_interaction=interaction,motor_response_events=len(events),native_contact_points=contact.get('reported_contact_points',0),cloth_displacement_m=deformation,fixed_wall_spans_curtain=spans,initial_rigid_clearance_m=init.get('minimum_native_AABB_gap_m'),rigid_geometry_from=asset.get('scene_id'))
            if blocked:
                meta=probe_row['history'];entry=dict(episode_id=f'core_{family}_{sid}_{seed}_rigid_probe',group=probe['physical_config_id'],matched_family=family,split=split,scene_id=probe['scene_id'],labels=dict(left=0,right=0),histories=dict(probe=meta),source_runs=[probe['id']],label_evidence=proof)
                entry['formal_eligible']=probe.get('acquisition_contract')=='MATCHED_ALL_RGBD_V2'
                if split=='confirmation':partial.append(entry)
                else:episodes.append(entry)
                label_evidence.append(dict(episode_id=entry['episode_id'],labels=entry['labels'],proof=proof))
        refs=[]
        for side in ('left','right'):
            item=byrole.get('reference_'+side);row=rows.get(item['id'])if item else None
            if row and row.get('history'):refs.append((side,item,row))
        valid_refs=[(side,item,row)for side,item,row in refs if row.get('label')==1 and row.get('passage_proof')]
        for side,item,row in valid_refs:
            labels={'left':-1,'right':-1};labels[side]=1
            entry=dict(episode_id=f'core_{family}_{sid}_{seed}_{side}_reference',group=item['physical_config_id'],matched_family=family,split=split,scene_id=sid,labels=labels,histories=dict(probe=row['history']),source_runs=[item['id']],reference_proofs={side:row['passage_proof']},other_replay_label_not_transferred=True)
            entry['formal_eligible']=item.get('acquisition_contract')=='MATCHED_ALL_RGBD_V2'
            if split=='confirmation':partial.append(entry)
            else:episodes.append(entry)
            label_evidence.append(dict(episode_id=entry['episode_id'],labels=labels,proof=entry['reference_proofs']))
    cohort=dict(schema='SIM5090_CORE_V1_COHORT',episodes=episodes,partial=partial,auxiliary_train=[],unknown_is_not_negative=True,
        original400_and_old_test_not_confirmation=True,roles_are_physical_family_grouped=True,
        role_counts={r:sum(e['split']==r for e in episodes)for r in sorted(ROLES)},
        side_label_counts={r:{'P':sum(e['split']==r and any(v==1 for v in e['labels'].values())for e in episodes),'B':sum(e['split']==r and any(v==0 for v in e['labels'].values())for e in episodes)}for r in sorted(ROLES)},
        group_counts={r:len({e['group']for e in episodes if e['split']==r})for r in sorted(ROLES)},
        matched_family_counts={r:len({e['matched_family']for e in episodes if e['split']==r})for r in sorted(ROLES)},
        formal_role_counts={r:sum(e['split']==r and e.get('formal_eligible',False)for e in episodes)for r in sorted(ROLES)},
        source_audit_path=str((OUT/'run_audit_v1.json').relative_to(ROOT)),label_evidence=label_evidence)
    path=OUT/'cohort_v1.json';write(path,cohort)
    formal=[e for e in episodes if e.get('formal_eligible',False)]
    training_ready=all(len({e['matched_family']for e in formal if e['split']==r})>=2 and any(e['split']==r and 1 in e['labels'].values()for e in formal)and any(e['split']==r and set(e['labels'].values())=={0}for e in formal)for r in('train','validation'))
    write(REP/'CORE_V1_DATASET_STATUS.json',dict(schema='CORE_V1_DATASET_STATUS',cohort=str(path.relative_to(ROOT)),episodes=len(episodes),partial_confirmation=len(partial),side_label_counts=cohort['side_label_counts'],groups=cohort['group_counts'],formal_eligible_episodes=len(formal),training_ready=training_ready,updated_from_run_audit=True))
    return cohort
