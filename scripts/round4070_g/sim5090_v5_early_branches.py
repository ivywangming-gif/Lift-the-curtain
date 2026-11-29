"""Append bounded real prefix-replay tasks to the SAME serial campaign."""
import copy
import shutil
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_v5_readiness import readiness


def register_early(manifest,data,completed,out):
    marker=out/'early_branch_registration.json'
    if marker.exists():return read(marker)
    if not readiness(completed)['scale_allowed']:return dict(status='WAITING_FOR_VALIDATED_EXECUTOR')
    cohort=read(ROOT/data['cohort']);selected=[]
    # Six Train families for 3-fold OOF; two in each other frozen role.
    for role in ('train','validation','calibration','test'):
        candidates=sorted([e for e in cohort['episodes'] if e['split']==role and e['scene_id']!='BI_A03_EMPTY_CONTROL'],key=lambda e:e['episode_id'])
        seen=set();chosen=[]
        for e in candidates:
            if e['matched_family'] in seen:continue
            seen.add(e['matched_family']);chosen.append(e)
            if len(chosen)==(6 if role=='train' else 2):break
        if len(chosen)<(6 if role=='train' else 2):return dict(status='WAITING_FOR_TWELVE_ROLE_BALANCED_REAL_REFERENCE_FAMILIES')
        selected+=chosen
    tasks=[]
    for e in selected:
        for side in ('right','left'):
            source=next(c for c in completed if c['raw_path']==e['reference_branches'][side])
            original=next(t for t in manifest['tasks'] if t['task_id']==source['task_id'])
            for seconds in (2.,6.):
                t=copy.deepcopy(original);t.update(task_id=original['task_id']+f'_early{seconds:g}',
                    early_probe_s=seconds,stage='F_ACTUAL_EARLY_REFERENCE',label_kind='Y_now',
                    replay_source_reference=source['raw_path'])
                t['overall_reference']=e['overall']
                tasks.append(t)
    if len(tasks)>manifest['early_branch_budget']:raise ValueError('Early budget exceeded')
    path=out/'campaign_manifest.json';old=sha(path)
    shutil.copyfile(path,out/'registrations'/(old+'.json'))
    # Insert after the actual task boundary, not in a duplicate scheduling loop.
    index=next(i for i,t in enumerate(manifest['tasks']) if t['task_id']==completed[-1]['task_id'])+1
    manifest['tasks'][index:index]=tasks
    manifest['previous_manifest_sha256']=old;manifest['early_launches_registered']=len(tasks)
    write(path,manifest)
    result=dict(status='QUEUED',maximum_launches=manifest['early_branch_budget'],actual_registered=len(tasks),
        prefix_seconds=[2,6],forced_reference_not_model_choice=True,
        full_initial_state_rerun=True,Y_ref_reused_as_Y_now=False,tasks=[t['task_id'] for t in tasks])
    write(marker,result);return result


def now_cohort(manifest,completed,out):
    from update_sim5090_v5_dataset import export,paired_initial_state
    identities=read(out/'physical_group_registration_v2.json')['entries'];groups={}
    for r in completed:
        if r.get('early_probe_s') is None or r.get('status')!='REFERENCE_AUDITED':continue
        if r.get('side_label') not in (0,1):continue
        groups.setdefault((r['physical_config_id'],r['seed'],r['early_probe_s']),{})[r['reference_side']]=r
    episodes=[];partial=[]
    for (config,seed,seconds),sides in groups.items():
        first=next(iter(sides.values()));identity=identities[config]
        entry=dict(episode_id=f'{config}_s{seed}_now{seconds:g}',scene_id=first['scene_id'],
            group=identity['group'],matched_family=identity['matched_family'],split=identity['split'],
            labels={s:sides[s]['side_label'] if s in sides else -1 for s in ('left','right')},
            histories={s:export(ROOT/r['raw_path']) for s,r in sides.items()},
            reference_branches={s:r['raw_path'] for s,r in sides.items()},early_probe_s=seconds,
            label_kind='Y_now',truth_source='ACTUAL_INITIAL_STATE_PREFIX_REPLAY',
            overall_reference=first['overall_reference'],
            physical_sample_not_new_prefix=True)
        entry['actual_side_probe_s']={};entry['protected_confirmation_requested']={}
        for side,r in sides.items():
            summary=read(ROOT/r['raw_path']/'summary.json');events=summary['motion_phase_events']
            start=next(e['control_step'] for e in events if e['phase']=='SIDE_PROBE')
            entry['actual_side_probe_s'][side]=max(0.,(summary['legal_observation_cutoff_exclusive_control_step']-start)*.005)
            entry['protected_confirmation_requested'][side]=bool(summary.get('release_proposal'))
        if len(sides)==2 and paired_initial_state(sides)['valid']:
            entry['overall']=int(any(entry['labels'].values()));episodes.append(entry)
        else:partial.append(entry)
    result=dict(schema='SIM5090_V5_ACTUAL_NOW_V1',episodes=episodes,partial=partial,
        prediction_target='Y_now AT THE ACTUAL EXECUTED PREFIX ONLY',unknown=-1,
        full_reference_episode_count=0,early_physical_runs=sum(len(e['histories']) for e in episodes+partial))
    path=out/'early_now_cohort.json';write(path,result)
    return result


def verify_common_prefix(run,task):
    """Actual re-execution, not a claim that PhysX internal RNG is controlled."""
    import numpy as np
    summary=read(run/'summary.json');end=summary.get('legal_observation_cutoff_exclusive_control_step')
    if end is None:return dict(valid=False,reason='NO_ACTUAL_PREFIX_CUTOFF')
    source=ROOT/task['replay_source_reference']
    tolerances=dict(q=.005,qdot=.05,q_cmd=.005,root=.001)
    differences={}
    with np.load(run/'synchronized_bilateral_diagnostic.npz') as a,np.load(source/'synchronized_bilateral_diagnostic.npz') as b:
        if len(b['step'])<end:return dict(valid=False,reason='REFERENCE_PREFIX_NOT_COVERED')
        for k in tolerances:differences[k]=float(np.max(abs(a[k][:end]-b[k][:end])))
    return dict(valid=all(differences[k]<=tolerances[k] for k in tolerances),
        maximum_difference=differences,tolerances=tolerances,
        source_summary_sha256=sha(source/'summary.json'),actual_initial_rerun=True)


def register_online(manifest,data,completed,out):
    if not readiness(completed)['scale_allowed']:return dict(status='WAITING_FOR_VALIDATED_EXECUTOR')
    cohort=read(ROOT/data['cohort']);selected=[]
    for scene in ('BI_A01_BASIC_CLOTH','BI_A02_RIGID_BOARD','BI_B_WALL_02CM','BI_D_DENSITY_VERY_HIGH'):
        choices=sorted([e for e in cohort['episodes'] if e['scene_id']==scene],key=lambda e:e['episode_id'])
        if not choices:return dict(status='WAITING_FOR_FOUR_REAL_REFERENCE_SCENES')
        selected.append(choices[0])
    result={}
    for mode in ('e1','model'):
        marker=out/f'online_{mode}_registration.json'
        if marker.exists():result[mode]=read(marker);continue
        policy=out/'learning/actual_now_v1/online_policy_registration.json'
        if mode=='model' and (not policy.exists() or not read(policy).get('selector_checkpoint')):
            result[mode]=dict(status='WAITING_FOR_ACTUAL_Y_NOW_EPISODE_RISK_SUPPORT');continue
        tasks=[]
        for e in selected:
            source=next(c for c in completed if c['raw_path']==e['reference_branches']['right'])
            original=next(t for t in manifest['tasks'] if t['task_id']==source['task_id'])
            for repeat in range(2):
                t=copy.deepcopy(original);t.update(task_id=original['task_id']+f'_online_{mode}_{repeat}',
                    seed=source['seed'],stage='F_ONLINE_DEVELOPMENT_EVALUATION',decision_mode=mode,
                    reference_truth=e['labels'],reference_overall=e['overall'],
                    source_reference_branches=e['reference_branches'],
                    autonomous_candidate_choice=True,development_evaluation_not_confirmation=True)
                if mode=='model':t['online_registration']=str(policy.relative_to(ROOT));t['online_registration_sha256']=sha(policy)
                tasks.append(t)
        already=sum(t.get('stage')=='F_ONLINE_DEVELOPMENT_EVALUATION' for t in manifest['tasks'])
        if already+len(tasks)>manifest.get('online_evaluation_budget',0):raise ValueError('Online evaluation budget exceeded')
        path=out/'campaign_manifest.json';old=sha(path);shutil.copyfile(path,out/'registrations'/(old+'.json'))
        index=next(i for i,t in enumerate(manifest['tasks']) if t['task_id']==completed[-1]['task_id'])+1
        manifest['tasks'][index:index]=tasks;manifest['previous_manifest_sha256']=old;write(path,manifest)
        result[mode]=dict(status='QUEUED',tasks=[t['task_id'] for t in tasks],
            real_initial_runs=True,no_confirmation_claim=True)
        write(marker,result[mode])
    return result
