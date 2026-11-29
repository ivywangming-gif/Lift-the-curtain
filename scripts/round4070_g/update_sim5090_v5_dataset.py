"""Append immutable paired/partial V5 manifests and maintain original 56 rows."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from run_sim5090_v1 import ROOT,read,sha,write
from sim5090_natural_v5_policy import PHASES,EXPLORATION_PHASES
from export_sim5090_v4_diagnostic_history import make_observations

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5'


def paired_initial_state(rows):
    """Check the actual first native state; no saved USD restoration claim."""
    states=[]
    for side in ('left','right'):
        run=ROOT/rows[side]['raw_path'];current={}
        with np.load(run/'synchronized_bilateral_diagnostic.npz',allow_pickle=False) as f:
            for k in ('q','qdot','root'):current[k]=f[k][0].copy()
        for filename,keys in (('synchronized_cloth_diagnostic.npz',('positions',)),
                              ('synchronized_scene_rigid_diagnostic.npz',('pose_world_xyz_wxyz',))):
            if (run/filename).exists():
                with np.load(run/filename,allow_pickle=False) as f:
                    for k in keys:
                        if k in f.files and len(f[k]):current[filename+'/'+k]=f[k][0].copy()
        states.append(current)
    left,right=states
    if left.keys()!=right.keys():return dict(valid=False,reason='INITIAL_NATIVE_STATE_SCHEMA_DIFFERENT')
    differences={k:float(np.max(abs(left[k]-right[k]))) if left[k].size else 0. for k in left}
    tolerances={k:(.005 if k=='q' else .05 if k=='qdot' else .001) for k in differences}
    valid=all(v<=tolerances[k] for k,v in differences.items())
    return dict(valid=valid,max_absolute_differences=differences,tolerances=tolerances,
        scope='Initial recorded native robot/deformable/dynamic poses where present; full initial reruns, no claim about inaccessible PhysX internal RNG')


def export(run):
    target=OUT/'legal_histories_v2'/run.name
    if (target/'metadata.json').exists():return read(target/'metadata.json')
    summary=read(run/'summary.json');start=summary.get('legal_observation_start_control_step');end=summary.get('legal_observation_cutoff_exclusive_control_step')
    if start is None or end is None:raise ValueError('No complete registered exploration cutoff')
    with np.load(run/'synchronized_bilateral_diagnostic.npz',allow_pickle=False) as f:raw={k:f[k] for k in f.files}
    rows=read(run/'steps.json');ids=np.flatnonzero((raw['step']>=start)&(raw['step']<end))
    phases=np.asarray([rows[i]['phase'] for i in ids]);x,names,groups=make_observations(raw,ids,phases,summary['scene_surface_estimate_x_m'])
    # Old phase flags are always zero on new phases; retain raw schema but add
    # explicit V5 stages, legal candidate side/position and physical time step.
    with np.load(run/'natural_v5_action_context.npz',allow_pickle=False) as f:context=f['context'][ids]
    extra=np.column_stack([phases==p for p in EXPLORATION_PHASES]+[context[:,1],context[:,2],np.full(len(ids),.005),np.ones(len(ids))]).astype(np.float32)
    x=np.concatenate((x,extra),-1)
    names+=['v5_phase/'+p for p in EXPLORATION_PHASES]+['candidate/side','candidate/y_visible_relative','sample_dt_s','observation_valid']
    groups+=['action']*extra.shape[-1]
    changed={k:v.copy() for k,v in raw.items()}
    for k in ('q','qdot','q_cmd','pd_effort_proxy','hand_pos','root','probe_command_world_m'):
        changed[k][end:]=np.nan
    check,_,_=make_observations(changed,ids,phases,summary['scene_surface_estimate_x_m'])
    if not np.array_equal(check,x[:,:check.shape[-1]]):raise ValueError('Future leakage regression')
    target.mkdir(parents=True,exist_ok=True)
    sources=target/'source_snapshot';sources.mkdir()
    for source in (Path(__file__),Path(__file__).with_name('export_sim5090_v4_diagnostic_history.py')):
        shutil.copyfile(source,sources/source.name)
    np.savez_compressed(target/'observations.npz',observations=x,feature_names=np.asarray(names),feature_groups=np.asarray(groups),
        timestamps=raw['physics_time_s'][ids],source_step=raw['step'][ids],phase=phases,prediction_mask=np.ones(len(ids),bool))
    meta=dict(run_id=run.name,feature_count=len(names),sample_count=len(ids),raw_dt=.005,
        observations_path=str((target/'observations.npz').relative_to(ROOT)),observations_sha256=sha(target/'observations.npz'),
        cutoff_step=end,future_invariance=True,source_summary_sha256=sha(run/'summary.json'),
        effort_proxy='Unclipped Kp*(previous executed q_cmd-q)-Kd*qdot; motor-current/PD estimate, not privileged external force.',
        privileged_forces_nodes_scene_metadata_used=False,exporter_sha256=sha(__file__),
        source_sha256={p.name:sha(p) for p in sources.iterdir()})
    write(target/'metadata.json',meta);return meta


def update(manifest,completed):
    from sim5090_v5_grouping import register
    identities=register(manifest,OUT)['entries']
    grouped={};counts=Counter()
    for row in completed:
        if row.get('protocol_retired_from_current_cohort'):continue
        if row.get('early_probe_s') is not None or row.get('decision_mode','reference')!='reference':continue
        protocol=ROOT/row['raw_path']/'natural_v5_protocol.json'
        if not protocol.exists() or read(protocol).get('id')!=manifest['protocol']['id']:continue
        key=(row['physical_config_id'],row['seed']);grouped.setdefault(key,[]).append(row)
    episodes=[];partial=[];missing=[];auxiliary=[]
    for key,rows in grouped.items():
        valid={r['reference_side']:r for r in rows if r.get('side_label') in (0,1) and r['status']=='REFERENCE_AUDITED'}
        if not valid:
            missing.extend(rows)
            for r in rows:
                identity=identities[r['physical_config_id']]
                if identity['split']!='train':continue
                run=ROOT/r['raw_path'];audit_path=run/'reference_audit_v3.json'
                if not audit_path.exists():continue
                checks=read(audit_path)['checks']
                physical=('no_technical_stop','finite','full_200hz_clock','position_limits','command_limits',
                    'velocity_limits','effort_limits','effort_recomputed','native_parameters','native_hand_speed_including_passage')
                if not all(checks.get(k,False) for k in physical):continue
                if (run/'synchronized_cloth_diagnostic.npz').exists() and not checks.get('independent_cloth_geometry'):continue
                try:meta=export(run)
                except (ValueError,KeyError,FileNotFoundError):continue
                auxiliary.append(dict(episode_id='aux_'+run.name,scene_id=r['scene_id'],group=identity['group'],
                    matched_family=identity['matched_family'],split='train',labels=dict(left=-1,right=-1),
                    histories={r['reference_side']:meta},reference_branches={r['reference_side']:r['raw_path']},
                    physical_validity_audit_sha256=sha(audit_path),supervised_episode=False))
            continue
        first=next(iter(valid.values()));labels={s:valid[s]['side_label'] if s in valid else -1 for s in ('left','right')}
        histories={}
        for side,row in valid.items():
            try:histories[side]=export(ROOT/row['raw_path'])
            except (ValueError,KeyError,FileNotFoundError):continue
        identity=identities[first['physical_config_id']]
        entry=dict(episode_id=key[0]+'_s'+str(key[1]),scene_id=first['scene_id'],group=identity['group'],
            matched_family=identity['matched_family'],split=identity['split'],labels=labels,
            parent_group=first['physical_configuration_group_sha256'],parent_split=first['frozen_split'],
            reference_branches={s:r['raw_path'] for s,r in valid.items()},histories=histories)
        pairing=paired_initial_state(valid) if len(valid)==2 else dict(valid=False,reason='ONE_SIDE_MISSING')
        entry['initial_comparability']=pairing
        if len(valid)==2 and len(histories)==2 and pairing['valid']:
            entry['overall']=int(any(labels.values()));episodes.append(entry);counts['PASSABLE' if entry['overall'] else 'BLOCKED']+=1
        else:partial.append(entry)
    cohort=dict(schema='SIM5090_NATURAL_V5_COHORT_V3',episodes=episodes,partial=partial,auxiliary_train=auxiliary,
        group_registration_sha256=sha(OUT/'physical_group_registration_v2.json'),
        missing_references=len(missing),labels=dict(counts),manifest_sha256=sha(OUT/'campaign_manifest.json'),
        no_old_v4_or_v2_mixing=True,unknown_is_not_negative=True)
    for field in ('group','matched_family'):
        roles={}
        for e in episodes+partial:
            if e[field] in roles and roles[e[field]]!=e['split']:raise ValueError('Cross-split '+field)
            roles[e[field]]=e['split']
    packed=json.dumps(cohort,ensure_ascii=False,indent=2,sort_keys=True)+'\n';digest=hashlib.sha256(packed.encode()).hexdigest()
    f=OUT/'cohorts'/(digest+'.json');f.parent.mkdir(exist_ok=True)
    if not f.exists():f.write_text(packed)
    state=dict(episodes=len(episodes),partial_episodes=len(partial),labels=dict(counts),
        asymmetric=sum(e['labels']['left']!=e['labels']['right'] for e in episodes),
        physical_configs=len({e['group'] for e in episodes}),cohort=str(f.relative_to(ROOT)),cohort_sha256=digest)
    write(OUT/'dataset_state.json',state)
    with (ROOT/'research/round4070_comprehensive_traversability/BIMANUAL_V1_SCENE_MATRIX.csv').open(encoding='utf-8-sig') as f:
        scenes=[r for r in csv.DictReader(f) if r.get('category')!='LEGACY_REFERENCE']
    assert len(scenes)==56
    with (ROOT/'research/round4070_comprehensive_traversability/sim5090_v2/SCENE56_COVERAGE_AND_VIDEO_INDEX.csv').open() as f:
        legacy400={r['scene_id']:r for r in csv.DictReader(f)}
    prior=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3/SCENE56_COVERAGE_AND_VIDEO_INDEX.csv'
    with prior.open() as f:legacy_v4={r['scene_id']:r for r in csv.DictReader(f)}
    table=[]
    for s in scenes:
        sid=s['bimanual_scene_id'];actual=[r for r in completed if r['scene_id']==sid];valid=[r for r in actual if r.get('side_label') in (0,1) and not r.get('protocol_retired_from_current_cohort') and r.get('early_probe_s') is None]
        table.append(dict(scene_id=sid,asset_status='MATERIAL_UNAVAILABLE' if s.get('dynamic_missing_reason') else 'ASSET_READY',
            legacy400_episodes=legacy400.get(sid,{}).get('valid_episode_count',0),
            legacy_v4_motion_passes=legacy_v4.get(sid,{}).get('natural_v4_motion_pass_count',0),
            legacy_v4_full_supervised=legacy_v4.get(sid,{}).get('natural_v4_supervised_valid_episode_count',0),
            legacy_v4_missing_supervision=legacy_v4.get(sid,{}).get('natural_v4_U_count',0),
            legacy_video=legacy_v4.get(sid,{}).get('front_video',''),
            legacy_counts_are_not_v5_admissions=True,
            builder_status=s['dynamic_builder_status'],native_readback_count=sum((ROOT/r['raw_path']/'native_physics_parameter_readback.json').exists() for r in actual),
            launched=len(actual),physics_valid=sum(r['status']=='REFERENCE_AUDITED' for r in actual),
            interaction_status='SEE_NATIVE_CONTACT_AND_CLOTH_RECORD' if actual else 'NOT_RUN_V5',
            candidate_status='INDEPENDENT_INITIAL_STATE_RERUN' if actual else 'PENDING',
            left_labels=sum(r['reference_side']=='left' for r in valid),right_labels=sum(r['reference_side']=='right' for r in valid),
            pass_labels=sum(r['side_label']==1 for r in valid),blocked_labels=sum(r['side_label']==0 for r in valid),
            physical_configs=len({r['physical_configuration_group_sha256'] for r in valid}),
            main_exploration_complete=sum((ROOT/r['raw_path']/'summary.json').exists() and read(ROOT/r['raw_path']/'summary.json').get('legal_observation_cutoff_exclusive_control_step') is not None for r in actual),
            reference_pointgoal=sum((ROOT/r['raw_path']/'summary.json').exists() and read(ROOT/r['raw_path']/'summary.json').get('motion_terminal_phase')=='GOAL_REACHED' for r in actual),
            closed_loop_complete=0,failures=';'.join(str(r.get('reason')) for r in actual if r['status']!='REFERENCE_AUDITED'),
            repairs='V5_UNLOAD_REPOSITION; FULL_PREFIX_RERUN; CONVEX_SUPPORT_DEPTH',
            pending=sum(t['scene_id']==sid for t in manifest['tasks'])-len(actual)))
    with (OUT/'SCENE56_STATUS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    return state
