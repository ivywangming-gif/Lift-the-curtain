"""Actual probe sweep metrics and explicit dataset/model gaps, without guessed labels."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from run_sim5090_v1 import ROOT, OUTPUT, REPORT, read, sha, write, physics_key
from analyze_sim5090_probe import rpy
from lift_curtain.control.falcon_contract import JOINT_EFFORT_LIMIT, JOINT_KP, JOINT_KD

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'
DEST = REPORT/'sim5090_v2'


def csv_report(name, rows, fields=None):
    DEST.mkdir(parents=True,exist_ok=True)
    fields = fields or list(rows[0])
    with (DEST/name).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def queue_snapshot(path):
    state = read(path)
    completed = state.get('completed',[])
    return dict(raw_state_path=str(path.relative_to(ROOT)),raw_state_sha256=sha(path),
        status=state.get('status'),active=state.get('active'),worker_entry=state.get('worker_entry'),
        completed_records=len(completed),
        completed_status_counts=dict(Counter(r.get('status','UNSPECIFIED') for r in completed)),
        pending_cpu_audits=state.get('pending_cpu_audits',[]),
        remaining_records=len(state.get('remaining',[])),quarantined=state.get('quarantined',{}),
        runner_sha256=state.get('runner_sha256'),source_sha256=state.get('source_sha256'))


def probe_metrics(root):
    summary = read(root/'summary.json') if (root/'summary.json').exists() else {}
    config = read(root/'run_config.json')
    row = dict(run_id=root.name,scene_id=config.get('scene_id') or ('RIGID_DIAGNOSTIC' if config.get('obstacle') else 'FREE'),
        nominal_mm=1000*config.get('probe_depth_m',summary.get('technical_limits',{}).get('nominal_probe_m',0)),seed=config.get('seed',0),
        worker_sha256=summary.get('source_sha256',config.get('source_sha256',{}).get(str(ROOT/'scripts/round4070_g/sim5090_g1_safety.py'))),
        probe_mode=config.get('probe_mode','legacy'),rise_ratio=config.get('probe_rise_ratio',0),
        status=summary.get('status','INCOMPLETE'),stop_reason=summary.get('hard_stop') or summary.get('coordinated_stop_reason'),
        retract_verified=summary.get('retract_return_verified',False),recorded_steps=0,
        nominal_depth_reached=False,mechanical_rigid_contact_samples=summary.get('mechanical_hand_contact_samples',0),
        label='LABEL_UNKNOWN',formal_learning_admitted=False)
    resources = [r for name in ('resource_telemetry.json','followup_resources.json')
        if (root/name).exists() for r in read(root/name)]
    row['observed_gpu_peak_mib'] = max((r['gpu_mib'] for r in resources),default=0)
    row['observed_process_rss_peak_mib'] = max((r['rss_mib'] for r in resources),default=0)
    path = root/'synchronized_bilateral_diagnostic.npz'
    if not path.exists():
        return row
    a = np.load(path,allow_pickle=False)
    row['recorded_steps'] = len(a['q'])
    row['raw_npz_sha256'] = sha(path)
    if not len(a['q']):
        return row
    steps = read(root/'steps.json')
    active = [i for i,s in enumerate(steps[:len(a['q'])]) if s['phase']=='bilateral_bounded_probe']
    stopped = [i for i,s in enumerate(steps[:len(a['q'])]) if s['phase']=='coordinated_retract']
    row['physics_dt_max_error_s'] = float(abs(np.diff(a['physics_time_s'])-.005).max()) if 'physics_time_s' in a and len(a['q'])>1 else ''
    if not active or not stopped:
        return row
    entry, stop = active[0],stopped[0]
    window = np.arange(entry,stop+1)
    forward = a['hand_pos'][window,:,0]-a['hand_pos'][entry,:,0]
    stop_depth = forward[-1]*1000
    for h,side in enumerate(('left','right')):
        row[side+'_stop_forward_mm'] = float(stop_depth[h])
        row[side+'_peak_forward_mm'] = float(forward[:,h].max()*1000)
        row[side+'_tracking_peak_rad'] = float(abs(a['q'][window,15+7*h:22+7*h]-a['q_cmd'][window,15+7*h:22+7*h]).max())
        row[side+'_retract_error_mm'] = 1000*summary.get('retract_position_error_each_hand_m',[np.nan,np.nan])[h]
    effort = a['pd_effort_proxy'] if 'pd_effort_proxy' in a else JOINT_KP*(a['q_cmd']-a['q'])-JOINT_KD*a['qdot']
    ratio = abs(effort[window,15:])/JOINT_EFFORT_LIMIT[15:]
    incoming = abs(a['projected_joint_force'][window,15:])/JOINT_EFFORT_LIMIT[15:]
    row['arm_pd_effort_peak_ratio'] = float(ratio.max())
    row['arm_pd_effort_p95_ratio'] = float(np.quantile(ratio.max(1),.95))
    row['arm_effort_above_80pct_seconds'] = float((ratio.max(1)>.8).sum()*.005)
    row['arm_incoming_load_peak_ratio_not_motor_torque'] = float(incoming.max())
    row['base_drift_from_probe_entry_peak_mm'] = float(np.linalg.norm(a['root'][window,:2]-a['root'][entry,:2],axis=1).max()*1000)
    row['base_xy_from_world_origin_peak_mm'] = float(np.linalg.norm(a['root'][:,:2],axis=1).max()*1000)
    euler = np.degrees(rpy(a['root'][window,3:]))
    row['base_roll_abs_peak_deg'],row['base_pitch_abs_peak_deg'] = map(float,abs(euler[:,:2]).max(0))
    row['stop_command_jump_rad'] = float(abs(a['q_cmd'][stop,15:]-a['q_cmd'][stop-1,15:]).max())
    row['post_stop_300ms_drop_left_mm'],row['post_stop_300ms_drop_right_mm'] = map(float,1000*(a['hand_pos'][stop,:,2]-a['hand_pos'][stop:stop+61,:,2].min(0)))
    row['nominal_depth_reached'] = bool(row['status']=='MOTION_DIAGNOSTIC_PASS' and row['retract_verified']
        and min(stop_depth)>=row['nominal_mm']-5. and forward.max()<=.100 and ratio.max()<=1.
        and max(row['left_tracking_peak_rad'],row['right_tracking_peak_rad'])<=.25)
    cloth_path = root/'synchronized_cloth_diagnostic.npz'
    if cloth_path.exists():
        c = np.load(cloth_path,allow_pickle=False)
        if len(c['step']):
            ref = np.argmin(abs(c['step']-entry))
            ix = (c['step']>=entry)&(c['step']<=stop)
            if ix.any():
                row['cloth_max_node_motion_since_probe_entry_mm'] = float(np.linalg.norm(c['positions'][ix]-c['positions'][ref],axis=-1).max()*1000)
        row['cloth_contact_certification'] = 'NOT_VERIFIED_BY_RIGID_CONTACT_API'
        audits = sorted(root.glob('*cloth_audit_v*.json'))
        audits = [p for p in audits if not p.name.startswith(('followup','static_wall'))]
        if audits:
            audit = read(audits[-1])
            row['discrete_cloth_penetration_audit'] = audit['status']
            row['cloth_penetration_audit_maximum_gap_s'] = audit['maximum_sample_gap_s']
    return row


def main():
    probes = [probe_metrics(p.parent) for p in sorted((OUT/'g1').glob('*/run_config.json'))]
    fields = list(dict.fromkeys(k for r in probes for k in r))
    csv_report('STABLE_PROBE_DEPTH.csv',probes,fields)
    protocols = {sha(p):read(p) for p in (OUTPUT/'protocols').glob('*.json')}
    groups = defaultdict(list)
    launches = []
    for p in (OUTPUT/'runs').glob('*/invocation.json'):
        if not (p.parent/'summary.json').exists():
            continue
        s = read(p.parent/'summary.json')
        launches.append(s)
        if s.get('protocol_sha256') in protocols:
            version = hashlib.sha256(json.dumps(physics_key(protocols[s['protocol_sha256']]),sort_keys=True).encode()).hexdigest()[:12]
            groups[(s['scene_id'],version)].append((p.parent.name.rsplit('_',1)[-1],s))
    scenes = []
    for path in sorted((REPORT/'bimanual_v1_assets/dynamic_scene_plans').glob('*.json')):
        sid = path.stem
        versions = [(version,rows) for (scene,version),rows in groups.items() if scene==sid]
        if versions:
            version,rows = max(versions,key=lambda item:max(r[0] for r in item[1]))
            passed = [r[1] for r in rows if r[1].get('new_protocol_status')=='RUN_CHECKS_PASS']
            seeds = {r['seed'] for r in passed}
            failures = len(rows)-len(passed)
            status = 'MIXED_OR_FAILED' if failures else 'PHYSICS_STABLE_V1' if len(seeds)>=3 else 'SINGLE_CONDITION_CHECKS_PASS'
            scenes.append(dict(scene_id=sid,physics_version=version,status=status,pass_runs=len(passed),failed_runs=failures,
                distinct_initial_conditions_pass=len(seeds),native_usd_reopens=sum(bool(r[1].get('usd_saved_and_reopened')) for r in rows),
                g1_formal_labeled_episodes=0))
        else:
            scenes.append(dict(scene_id=sid,physics_version='',status='NOT_RUN_OR_MISSING_REAL_MATERIAL_ASSET',pass_runs=0,failed_runs=0,
                distinct_initial_conditions_pass=0,native_usd_reopens=0,g1_formal_labeled_episodes=0))
    followups = []
    followup_paths = list((OUT/'g1').glob('*/followup_result.json'))
    followup_paths += list((OUT/'g1').glob('*/candidate_branches/*/followup_result.json'))
    for path in sorted(followup_paths):
        r = read(path)
        config = read(path.parent/'run_config.json')
        paired_branch = path.parent.parent.name=='candidate_branches'
        label_path = path.parent/('episode_labels_paired_audit_v1.json' if paired_branch else
            'episode_labels_v4_audit.json' if (path.parent/'episode_labels_v4_audit.json').exists() else 'episode_labels_v3_audit.json')
        label = read(label_path) if label_path.exists() else {}
        followups.append(dict(run_id=path.parent.parent.parent.name if paired_branch else path.parent.name,
            branch_scope='shared_probe_explicit_state_branch' if paired_branch else 'single_candidate_probe',
            scene_id=config.get('scene_id') or 'FREE',
            action_id=r['action']['id'],candidate_side=r['action']['candidate_side'],
            status=r['status'],hard_stop=r.get('hard_stop'),
            actual_followup_steps=r.get('actual_physics_steps',0),
            independently_validated_candidate_outcome=label.get('independently_validated_candidate_outcome',False),
            left_label=label.get('labels',{}).get('left','LABEL_UNKNOWN'),
            right_label=label.get('labels',{}).get('right','LABEL_UNKNOWN'),
            overall_label=label.get('labels',{}).get('overall','LABEL_UNKNOWN'),
            learning_admitted=label.get('learning_admitted',False)))
    if followups:
        csv_report('FOLLOWUP_OUTCOME_STATUS.csv',followups)
    eligibility_paths = sorted(DEST.glob('CANDIDATE_SUPERVISION_INDEX*.json'))
    eligibility_path = eligibility_paths[-1] if eligibility_paths else None
    eligibility = read(eligibility_path) if eligibility_path else {}
    eligible = {e['run_id']:e for e in eligibility.get('episodes',[])}
    paired_exports = [dict(read(p),metadata_sha256=sha(p)) for p in (OUT/'paired_dataset_v1').glob('*/metadata.json')]
    complete_exports = [e for e in paired_exports if e['fully_labeled_left_right_overall']]
    category_counts = Counter(read(OUT/'g1'/e['run_id']/'effective_scene.json')['asset']['category']
        for e in complete_exports)
    exported_by_run = {e['run_id']:e for e in paired_exports}
    cohort_path = OUT/'exploratory_cohort01.json'
    original_groups = set(read(cohort_path)['group_roles']) if cohort_path.exists() else set()
    dr_rows = []
    for path in sorted((OUT/'g1').glob('*/parameter_dr_v*.json')):
        root = path.parent
        if not (root/'summary.json').exists():
            continue
        profile,summary = read(path),read(root/'summary.json')
        label_path = root/'episode_labels_paired_v1.json'
        label = read(label_path) if label_path.exists() else {}
        exported = exported_by_run.get(root.name,{})
        samples = [r for name in ('resource_telemetry.json',
            'candidate_branches/left/followup_resources.json',
            'candidate_branches/right/followup_resources.json')
            if (root/name).exists() for r in read(root/name)]
        row = dict(run_id=root.name,profile=profile['profile'],
            scene_id=profile['physical_parameters']['scene_id'],
            initial_condition_seed=read(root/'run_config.json').get('seed'),
            **profile['physical_parameters']['physics'],
            worker_status=summary['status'],hard_stop=summary.get('hard_stop') or summary.get('followup_hard_stop'),
            native_usd_path=str((root/'g1_safety_scene.usd').relative_to(ROOT)),
            native_usd_sha256=sha(root/'g1_safety_scene.usd'),
            physical_configuration_group=exported.get('physical_configuration_group',''),
            new_to_frozen_cohort=(exported['physical_configuration_group'] not in original_groups)
                if exported else 'UNRESOLVED',
            fully_labeled=exported.get('fully_labeled_left_right_overall',False),
            observed_gpu_peak_mib=max((r['gpu_mib'] for r in samples),default=0),
            observed_process_rss_peak_mib=max((r['rss_mib'] for r in samples),default=0),
            parameter_record_sha256=sha(path))
        for side in ('left','right','overall'):
            row[side+'_label'] = label.get('labels',{}).get(side,'LABEL_UNKNOWN')
        for side in ('left','right'):
            detail = label.get('details',{}).get(side,{})
            row[side+'_audit_reason'] = detail.get('reason','')
            row[side+'_failed_checks'] = json.dumps(detail.get('failed_checks',{}),sort_keys=True)
            result = root/'candidate_branches'/side/'followup_result.json'
            row[side+'_followup_stop'] = read(result).get('hard_stop') if result.exists() else 'NOT_RUN'
        dr_rows.append(row)
    if dr_rows:
        csv_report('PARAMETER_DR_STATUS.csv',dr_rows)
    for e in paired_exports:
        eligible[e['run_id']] = dict(e,supervision_mask=e['label_validity'])
    eligible_by_scene = defaultdict(list)
    for e in eligible.values():
        sid = read(OUT/'g1'/e['run_id']/'run_config.json')['scene_id']
        eligible_by_scene[sid].append(e)
    for scene in scenes:
        selected = [f for f in followups if f['scene_id']==scene['scene_id']]
        scene.update(actual_g1_followups=len(selected),
            independently_validated_candidate_outcomes=sum(f['independently_validated_candidate_outcome'] for f in selected),
            g1_technical_failures=sum(f['hard_stop'] is not None for f in selected),
            candidate_supervised_bilateral_episodes=len(eligible_by_scene[scene['scene_id']]))
        scene['g1_formal_labeled_episodes'] = sum(e['fully_labeled_left_right_overall']
            for e in eligible_by_scene[scene['scene_id']])
    csv_report('SCENE_PHYSICS_STATUS.csv',scenes)
    dataset = [dict(scene_id=r['scene_id'],physics_status=r['status'],
                    fully_labeled_left_right_overall=sum(e['fully_labeled_left_right_overall'] for e in eligible_by_scene[r['scene_id']]),
                    candidate_supervised_bilateral_episodes=len(eligible_by_scene[r['scene_id']]),
                    candidate_passable=sum(v=='PASSABLE' for e in eligible_by_scene[r['scene_id']] for k,v in e['labels'].items() if k in ('left','right')),
                    candidate_blocked=sum(v=='BLOCKED' for e in eligible_by_scene[r['scene_id']] for k,v in e['labels'].items() if k in ('left','right')),
                    overall_passable=sum(e['labels']['overall']=='PASSABLE' for e in eligible_by_scene[r['scene_id']]),
                    overall_blocked=sum(e['labels']['overall']=='BLOCKED' for e in eligible_by_scene[r['scene_id']]),
                    left_labeled=sum(e['supervision_mask']['left'] for e in eligible_by_scene[r['scene_id']]),
                    right_labeled=sum(e['supervision_mask']['right'] for e in eligible_by_scene[r['scene_id']]),
                    train_configurations=0,test_configurations=0,
                    status='CANDIDATE_TARGET_SUPERVISION_AVAILABLE' if eligible_by_scene[r['scene_id']] else 'NO_TARGET_SUPERVISION',
                    diagnostic_runs=sum(p['scene_id']==r['scene_id'] for p in probes),
                    pilot_candidate_outcomes=sum(f['independently_validated_candidate_outcome'] for f in followups
                        if f['scene_id']==r['scene_id'] or (f['scene_id']=='FREE' and r['scene_id']=='BI_A03_EMPTY_CONTROL'))) for r in scenes]
    cohort_path = OUT/'exploratory_cohort01.json'
    if cohort_path.exists():
        cohort = read(cohort_path)
        for row in dataset:
            members = [e for e in cohort['episodes'] if e['scene_id']==row['scene_id']]
            for role in ('train','validation','calibration','test'):
                selected = [e for e in members if e['split']==role]
                row[role+'_configurations'] = len({e['group'] for e in selected})
                row[role+'_episodes'] = len(selected)
    csv_report('BIMANUAL_DATASET_STATUS.csv',dataset)
    methods = [('M0','E1_FIXED_G_V1_REAL_DT symmetric bimanual adapter'),('M1','Bimanual GRU'),
               ('M2','TS2Vec-style CNN Fine-tune'),('M3','GRU + TS2Vec-style pretraining'),
               ('M4','M3 + Matched SupCon'),('M5','M2 + Matched SupCon'),('M6','M2 + Ordinary SupCon')]
    e1_paths = sorted(DEST.glob('E1_ADAPTER_DIAGNOSTIC*.json'))
    e1 = read(e1_paths[-1]) if e1_paths else {}
    e1_groups = defaultdict(list)
    for r in e1.get('rows',[]):
        e1_groups[r['scene_id']].append(r)
    if e1:
        csv_report('E1_CANDIDATE_DIAGNOSTIC_COUNTS.csv',[dict(scene_id=sid,episodes=len(rows),
            independent_physical_configurations=len({r['physical_configuration_group'] for r in rows}),
            **{k:sum(r['count_key']==k for r in rows) for k in ('tp','tn','fp','fn','uncertain')},
            scope='Selected candidate only; exploratory raw counts, no formal split or risk/OOD inference')
            for sid,rows in e1_groups.items()])
    model_rows = [dict(method=m,name=n,status='DIAGNOSTIC_ONLY_FORMAL_NOT_RUN' if m=='M0' else 'NOT_RUN_FORMAL_COHORT_NOT_AVAILABLE',episodes=0,trained_initializations=0,
        tp='',tn='',fp='',fn='',false_pass='',false_reject='',coverage='',balanced_accuracy='',left_right_accuracy='',rank='') for m,n in methods]
    csv_report('BIMANUAL_MODEL_SCREENING.csv',model_rows)
    csv_report('PER_SCENE_MODEL_RESULTS.csv',[dict(scene_id=s['scene_id'],**m) for s in scenes for m in model_rows])
    csv_report('SINGLE_VS_BIMANUAL_ABLATION.csv',[dict(input_view=v,status='NOT_RUN_CONFIGURATION_COHORT_INSUFFICIENT',episodes=0,metric='')
        for v in ('Left only','Right only','Left+Right','Left+Right+Body','Time-order permutation')])
    csv_report('OOD_SCREENING_RESULTS.csv',[dict(method=m,status='NOT_RUN',train_configurations=0,test_configurations=0,
        grouped_uncertainty='',reason='Candidate supervision exists; independent configuration/class cohort and held-out splits are insufficient') for m,_ in methods])
    candidate_groups = defaultdict(list)
    for r in probes:
        if r['scene_id']=='FREE' and r['probe_mode']=='cartesian' and r['rise_ratio']==.8:
            candidate_groups[(r['worker_sha256'],r['nominal_mm'])].append(r)
    stable = [dict(worker_sha256=k[0],nominal_mm=k[1],seeds=sorted({r['seed'] for r in rows}))
        for k,rows in candidate_groups.items() if len({r['seed'] for r in rows if r['nominal_depth_reached']})>=3
        and all(r['nominal_depth_reached'] for r in rows)]
    pilot_exports = [dict(read(p),metadata_sha256=sha(p)) for p in (OUT/'dataset_pilots_v1').glob('*/metadata.json')]
    csv_report('PARTIAL_LABEL_PILOT_DATASET.csv',[dict(run_id=p['run_id'],physical_configuration_group=p['physical_configuration_group'],
        initial_condition_seed=p['initial_condition_seed'],left=p['labels']['left'],right=p['labels']['right'],overall=p['labels']['overall'],
        actual_history_s=p['actual_history_s'],sample_count=p['sample_count'],metadata_sha256=p['metadata_sha256'],
        formal_learning_admitted=p['formal_learning_admitted']) for p in pilot_exports],
        ['run_id','physical_configuration_group','initial_condition_seed','left','right','overall',
            'actual_history_s','sample_count','metadata_sha256','formal_learning_admitted'])
    frozen_probe_path = DEST/'MEASURED_PROBE_V1.json'
    resources = [r for p in (OUT/'g1').glob('*/resource_telemetry.json') for r in read(p)]
    resources += [r for p in (OUT/'g1').glob('*/followup_resources.json') for r in read(p)]
    resources += [r for p in (OUT/'g1').glob('*/candidate_branches/*/followup_resources.json') for r in read(p)]
    resources += [r for p in (OUT/'videos').glob('*/video_quality.json') for r in read(p).get('resource_samples',[])]
    sweep = read(OUT/'probe_sweep_state.json') if (OUT/'probe_sweep_state.json').exists() else {}
    queue = dict(status=sweep.get('status'),worker_sha256=sweep.get('worker_sha256'),
        completed_jobs=len(sweep.get('completed',[])),remaining=sweep.get('remaining',[]))
    candidate_path = OUT/'candidate_pilot_state.json'
    candidate = read(candidate_path) if candidate_path.exists() else None
    videos = [dict(run_id=p.parent.name,**{k:v for k,v in read(p).items() if k in
        ('status','views','physics_steps_called','source_usd_unchanged','synchronized_cloth_replayed')})
        for p in (OUT/'videos').glob('*/video_quality.json')]
    paired_runs = [p.parent for p in (OUT/'g1').glob('paired_*/run_config.json')]
    child_exits = [read(p/'child_exit.json') for p in paired_runs if (p/'child_exit.json').exists()]
    status = dict(schema='round4070-g.sim5090.progress.v2',generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        completion='IN_PROGRESS_NOT_COMPLETE',phase='ACTUAL_SHARED_PROBE_COLLECTION',
        g1_new_launches=len(probes),g1_new_recorded_control_steps=sum(r['recorded_steps'] for r in probes),
        physics_only_launches=len(launches),physics_only_pass_runs=sum(s.get('new_protocol_status')=='RUN_CHECKS_PASS' for s in launches),
        physics_scene_status_counts=dict(Counter(r['status'] for r in scenes)),
        stable_free_space_depth_candidates=stable,
        measured_nominal_D_PROBE_m=read(frozen_probe_path)['nominal_depth_m'] if frozen_probe_path.exists() else None,
        measured_probe_contract_sha256=sha(frozen_probe_path) if frozen_probe_path.exists() else None,
        fully_labeled_bimanual_episodes=sum(e['fully_labeled_left_right_overall'] for e in paired_exports),
        fully_labeled_physical_configurations=len({e['physical_configuration_group'] for e in complete_exports}),
        fully_labeled_overall_counts=dict(Counter(e['labels']['overall'] for e in complete_exports)),
        fully_labeled_matrix_category_counts=dict(category_counts),
        fully_labeled_overall_class_configurations={label:len({e['physical_configuration_group']
            for e in complete_exports if e['labels']['overall']==label}) for label in ('PASSABLE','BLOCKED')},
        formal_valid_labeled_bimanual_episodes=sum(e['fully_labeled_left_right_overall'] for e in paired_exports),
        formal_screening_cohort_ready=False,train_physical_configurations=0,test_physical_configurations=0,
        formal_episode_count_scope='Technically valid three-target episodes, not a claim of 400-episode statistical sufficiency; partial candidate supervision separate',
        eligible_candidate_supervised_bilateral_episodes=len(eligible),
        eligible_candidate_label_counts=dict(Counter(v for e in eligible.values() for k,v in e['labels'].items()
            if k in ('left','right') and v!='LABEL_UNKNOWN')),
        eligible_candidate_physical_configurations=len({e['physical_configuration_group'] for e in eligible.values()}),
        prospective_candidate_episodes=eligibility.get('prospective_common_window_episodes',0)+len(paired_exports),
        exploratory_target=120,formal_screening_target=400,desired_target=600,
        methods_trained=0,ppo_runs=0,method_recommendation=None,
        actual_followup_action_launches=len(followups),
        actual_followup_physics_steps=sum(f['actual_followup_steps'] for f in followups),
        independently_validated_pilot_candidate_outcomes=sum(f['independently_validated_candidate_outcome'] for f in followups),
        partial_label_pilot_exports=len(pilot_exports),
        partial_label_pilot_physical_configurations=len({p['physical_configuration_group'] for p in pilot_exports}),
        partial_label_candidate_counts=dict(Counter(v for p in pilot_exports for k,v in p['labels'].items()
            if k in ('left','right') and v!='LABEL_UNKNOWN')),
        e1_adapter_diagnostic_runs=len(e1.get('rows',[])) if e1 else read(OUT/'e1_adapter_diagnostic01.json')['n'] if (OUT/'e1_adapter_diagnostic01.json').exists() else 0,
        e1_candidate_exploratory_counts=e1.get('counts',{}),
        observed_resource_peaks=dict(gpu_mib=max((r['gpu_mib'] for r in resources),default=0),
            process_rss_mib=max((r['rss_mib'] for r in resources),default=0)),
        raw_v2_size_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),
        videos=videos,
        paired_exports=len(paired_exports),
        paired_actual_probe_launches=len(paired_runs),
        paired_native_process_exits_with_code=dict(Counter(str(r['returncode']) for r in child_exits)),
        paired_recorded_child_exits=len(child_exits),
        paired_closed_runs=sum((p/'summary.json').exists() or (p/'child_exit.json').exists() for p in paired_runs),
        paired_overall_label_counts=dict(Counter(e['labels']['overall'] for e in paired_exports)),
        paired_physical_configurations=len({e['physical_configuration_group'] for e in paired_exports}),
        paired_candidate_side_disagreement=sum(e['labels']['left']!=e['labels']['right'] for e in paired_exports
            if e['fully_labeled_left_right_overall']),
        pilot_scope='Single-candidate histories retain the opposite UNKNOWN mask. Shared-probe episodes use actual '
            'explicit-state branches and count once, never twice; unexposed solver state is not serialized.',
        blocking_technical_gaps=['More independent physical configurations/families and class-balanced candidate labels are needed',
            'Partial labels require per-target masks; complete three-target labels are not an extra administrative admission gate',
            'Formal configuration-group Train/Validation/Calibration/Test splits and class coverage absent',
            'Cloth contact-force identity and continuous-time penetration remain unverified; current geometry evidence is discrete 200 Hz'],
        administrative_approvals_required=False,
        resume_command='env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_paired_pipeline.py --queue-name paired_pipeline03 --entry sim5090_g1_paired_fatal_trace_v2.py --scene-version mesh:v2 pleat_gentle:tracev2 stretch_high:tracev2 --stop-at-complete 120',
        freeze_exploratory_cohort_command='/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/freeze_sim5090_cohort.py --name exploratory_cohort01',
        screening_resume_command='env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/train_sim5090_screening.py --cohort outputs/round4070_comprehensive_traversability/sim5090_v2/exploratory_cohort01.json --run outputs/round4070_comprehensive_traversability/sim5090_v2/screening/exploratory01',
        depth_sweep_resume_command='env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_probe_sweep.py',
        queue_state=queue,candidate_queue_state=candidate,
        additional_candidate_queues={p.stem:queue_snapshot(p) for p in OUT.glob('candidate_diversity*_state.json')},
        paired_collection_queues={p.stem:queue_snapshot(p) for pattern in (
            'paired_collection*_state.json','paired_pipeline*_state.json','paired_parameter*_state.json')
            for p in OUT.glob(pattern)})
    write(DEST/'PROGRESS_CHECKPOINT.json',status)
    (DEST/'METHOD_SCREENING_DECISION_ZH.md').write_text(
        f'# 方法筛选实际状态\n\n本轮尚未完成。左右和整体三目标均完整的双手标签为 {status["fully_labeled_bimanual_episodes"]}，训练和测试配置为 0，M0–M6 正式比较未运行，'
        '不能排名，也不能判断双手优于单手。M6 固定为与 M5 相同的 CNN 编码器。\n\n'
        f'已执行 {len(followups)} 次独立后续动作，其中 {sum(f["independently_validated_candidate_outcome"] for f in followups)} 条候选结果通过独立审计。'
        '单候选试运行只标注实际执行的候选侧，另一侧保留 UNKNOWN。共享探测版本执行两侧实际分支，完整审计后成为一条三目标数据。'
        f'已导出 {len(pilot_exports)} 条带标签有效性掩码的双手试运行历史。'
        f'其中 {len(eligible)} 条已依据技术证据获得候选目标监督资格，不需要额外行政签名；'
        '它们不等于完整三目标基准，尚未分配到训练或测试组。'
        'UNKNOWN 不作为 BLOCKED。120/400/600 是待完成目标，不是已经采得的数据。\n\n'
        'STOP 下沉根因及同条件修复效果见上级目录 PROBE_DROP_ROOT_CAUSE.md；'
        '候选深度、撤回、effort proxy 和身体漂移的实际数值见 STABLE_PROBE_DEPTH.csv。'
        '没有启动 PPO，没有更改冻结 FALCON 或 E1。E1 双手适配器已在真实试运行历史上执行接口诊断，'
        f'不计为正式模型筛选；当前 E1 原始诊断计数为 {e1.get("counts",{})}。'
        '统一观测窗口为探测开始后第 5 秒或提前 STOP 前截至的最多 2 秒真实历史，所有方法共用；'
        '原始完整探测历史另行保留，不能额外提供给学习模型。\n')
    cohort_path = OUT/'exploratory_cohort01.json'
    screening_run = OUT/'screening/exploratory01'
    if cohort_path.exists():
        cohort = read(cohort_path)
        role_counts = cohort['role_counts']
        status.update(exploratory_screening_cohort_ready=True,
            train_physical_configurations=role_counts['train']['configurations'],
            test_physical_configurations=role_counts['test']['configurations'],
            frozen_exploratory_cohort_sha256=sha(cohort_path),
            frozen_exploratory_cohort_role_counts=role_counts)
        status['blocking_technical_gaps'] = [g for g in status['blocking_technical_gaps']
            if not g.startswith('Formal configuration-group')]
    if (screening_run/'training_manifest.json').exists():
        from summarize_sim5090_screening import summarize
        model_status = summarize(screening_run,cohort_path)
        if model_status:
            status.update(phase='EXPLORATORY_MODEL_SCREENING',
                methods_trained=model_status['methods_trained'],
                evaluated_model_jobs=model_status['evaluated_model_jobs'],
                exploratory_model_status=model_status['status'],
                provisional_learning_candidates=model_status['provisional_learning_candidates'],
                statistical_winner_established=False)
    if (OUT/'paired_parameter_dr01_state.json').exists():
        import shlex
        from sim5090_parameter_profiles_v1 import PROFILES
        from sim5090_parameter_profiles_v2 import PROFILES as PROFILES_V2
        commands = {}
        for index,profiles in ((1,PROFILES),(2,PROFILES_V2)):
            queue_name = f'paired_parameter_dr{index:02d}'
            command = ['env','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                '/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python','-u',
                'scripts/round4070_g/run_sim5090_paired_pipeline.py','--queue-name',queue_name,
                '--entry',f'sim5090_g1_parameter_dr_v{index}.py','--scenes',*profiles,
                '--seeds',*[str(i) for i in range(1,21)],'--scene-version',
                *[f'{name}:dr{index}' for name in profiles],'--stop-at-complete','400']
            commands[queue_name] = shlex.join(command)
        status.update(phase='PARAMETER_DR_AND_EXTERNAL_VALIDATION',
            resume_command=commands['paired_parameter_dr01'],parameter_dr_resume_commands=commands,
            resume_execution='Run these GPU queues serially. Existing completed runs are revalidated; '
                'failed profiles remain quarantined. Do not start training or replay concurrently.',
            parameter_dr_budgets=[f'research/round4070_comprehensive_traversability/sim5090_v2/PARAMETER_DR_BUDGET_V{i}.json'
                for i in (1,2)])
    external = []
    external_rows = []
    external_scene_rows = []
    external_errors = []
    latest_external_decision = None
    for path in sorted((OUT/'screening').glob('external*/summary.json')):
        result = read(path)
        external.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),
            episodes=result['episode_count'],configurations=result['physical_configurations'],
            evaluated_jobs=result['evaluated_jobs'],fitting_and_threshold_changes=False))
        for row in result['results']:
            if sha(ROOT/row['result_path'])!=row['result_sha256']:
                raise ValueError('External result bytes changed')
            common = dict(evaluation=str(path.parent.relative_to(ROOT)),method=row['method'],seed=row['seed'])
            for metric in row['metrics']:
                external_rows.append(dict(common,**metric))
            details = read(ROOT/row['result_path'])
            prediction_path = (ROOT/row['result_path']).with_name('predictions.npz')
            if sha(prediction_path)!=details['predictions_sha256']:
                raise ValueError('External predictions changed')
            with np.load(prediction_path,allow_pickle=False) as predictions:
                labels = predictions['labels']
                decisions = np.asarray(details['decisions'])
                for i,j in np.argwhere((decisions>=0)&(labels>=0)&(decisions!=labels)):
                    external_errors.append(dict(common,run_id=str(predictions['run_ids'][i]),
                        target=('left','right','overall')[j],truth=int(labels[i,j]),decision=int(decisions[i,j]),
                        score=float(predictions['probabilities'][i,j]),
                        error='FALSE_PASS' if decisions[i,j]==1 else 'FALSE_REJECT'))
            external_scene_rows.extend(dict(common,**m) for m in details['per_scene'])
        if result['results']:
            lines = [f'\n\n## 冻结模型的新增配置评价：{path.parent.name}\n',
                f'新增 {result["episode_count"]} 条完整 episode、{result["physical_configurations"]} 个物理配置，'
                f'执行 {result["evaluated_jobs"]} 项原模型评价。未重新拟合、未更改原校准阈值；'
                '与原 cohort 相同的配置已排除。参数为探索筛选后主动选择，不能称为确认性随机 OOD 测试。\n']
            grouped = defaultdict(list)
            for row in external_rows:
                if row['evaluation']==str(path.parent.relative_to(ROOT)) and row['target']=='overall':
                    grouped[row['method']].append(row)
            for method,rows in sorted(grouped.items()):
                keys = ('tp','tn','fp','fn','uncertain')
                counts = [dict(zip(keys,values)) for values in sorted({tuple(r[k] for k in keys) for r in rows})]
                lines.append(f'- {method}：覆盖率均值 {np.mean([r["coverage"] for r in rows]):.4f}；'
                    f'逐初始化计数的不同取值 {counts}（完整记录见 CSV）。\n')
            lines.append('\n上述五个初始化共享同一批新 episode，不能合并为五倍独立物理证据。'
                '技术失败或 UNKNOWN 条件未进入该完整标签评价，结果只适用于通过审计的条件。\n')
            all_targets = defaultdict(list)
            for row in external_rows:
                if row['evaluation']==str(path.parent.relative_to(ROOT)):
                    all_targets[row['method']].append(row)
            eligible = [method for method,rows in all_targets.items() if method!='M0' and len(rows)==15
                and all(r['false_pass'] is not None and r['false_reject'] is not None
                    and r['false_pass']<=.05 and r['false_reject']<=.05 and r['coverage']==1. for r in rows)]
            complexity = {'M1':0,'M2':0,'M3':1,'M4':3,'M5':2,'M6':1}
            parameters = {r['method']:r['parameter_count'] for r in model_status['method_initialization_summary']}
            ordered = sorted(eligible,key=lambda method:(parameters[method],complexity[method],method))
            latest_external_decision = dict(evaluation=str(path.parent.relative_to(ROOT)),
                evaluation_summary_sha256=sha(path),provisional_learning_candidates=ordered[:2],
                all_five_initializations_within_empirical_risk_cap=eligible,
                target_scope=['left','right','overall'],
                rule='Post-exploratory screening: retain methods with full coverage and <=5% empirical '
                    'false-pass/reject in all three targets of all five frozen fits, then prefer fewer '
                    'parameters and less auxiliary-loss/pair-metadata machinery (no auxiliary loss, ordinary '
                    'SupCon, then physically matched SupCon). Not a preregistered statistical winner '
                    'or a population risk guarantee.',
                statistical_winner_established=False)
            lines.append(f'\n新增配置后的探索候选调整为 {ordered[:2]}：优先较少参数，其次较少附加损失。'
                '筛选同时检查左、右、整体三个目标和全部五个初始化；相同 CNN 下优先无附加损失，'
                '其次 Ordinary SupCon，再次需要物理配对元数据的 Matched SupCon。备选仅用于后续对照，'
                '没有证明 SupCon 优于 M2。'
                '这是观察新探索结果后的工程取舍，不是统计显著排名。M0 固定工作点未满足相同低误放行条件，'
                '不能把工作点的计数差异写成已完成相同总体风险的公平优越性证明。\n')
            neural_errors = [r for r in external_errors if r['evaluation']==str(path.parent.relative_to(ROOT)) and r['method']!='M0']
            lines.append('\n学习方法的实际误判见 EXTERNAL_ERROR_CASES.csv；同一物理配置上的不同初始化错误不算多个独立配置。\n')
            for method,seed,run_id in sorted({(r['method'],r['seed'],r['run_id']) for r in neural_errors}):
                targets = [r['target'] for r in neural_errors if (r['method'],r['seed'],r['run_id'])==(method,seed,run_id)]
                lines.append(f'- {method} / {seed} / {run_id}：{targets}。\n')
            with (DEST/'METHOD_SCREENING_DECISION_ZH.md').open('a') as stream:
                stream.write('\n'.join(lines))
    status['external_configuration_evaluations'] = external
    if latest_external_decision:
        write(DEST/'EXTERNAL_METHOD_DECISION01.json',latest_external_decision)
        status['initial_cohort_provisional_learning_candidates'] = status.get('provisional_learning_candidates')
        status['provisional_learning_candidates'] = latest_external_decision['provisional_learning_candidates']
        status['external_method_decision'] = latest_external_decision
    reopen_path = OUT/'native_parameter_reopen01.json'
    if reopen_path.exists():
        reopened = read(reopen_path)
        reopen_summary = dict(raw_path=str(reopen_path.relative_to(ROOT)),sha256=sha(reopen_path),
            runs_verified=reopened['runs_verified'],scope=reopened['scope'],
            source_sha256=reopened['source_sha256'],
            native_stages=[dict(run_id=r['run_id'],usd_sha256=r['usd_sha256'],
                constraints_verified=r['constraints_verified'],robot_bodies_verified=r['robot_bodies_verified'])
                for r in reopened['runs']])
        write(DEST/'NATIVE_PARAMETER_REOPEN_SUMMARY.json',reopen_summary)
        status['native_parameter_reopen_evidence'] = reopen_summary
    status['collection_target_gaps'] = dict(
        complete_episodes_to_400=max(0,400-len(complete_exports)),
        overall_episodes_to_120_per_class={label:max(0,120-status['fully_labeled_overall_counts'].get(label,0))
            for label in ('PASSABLE','BLOCKED')},
        independent_configurations_to_15_per_class={label:max(0,15-count)
            for label,count in status['fully_labeled_overall_class_configurations'].items()},
        matrix_categories_to_five=max(0,5-len(category_counts)),
        caveat='Matrix categories describe the existing matrix; geometric family coverage and asymmetric '
            'candidate labels still require inspection. Meeting numerical targets does not prove statistical power.')
    if external_rows:
        for row in external_rows+external_scene_rows:
            if row['method']=='M0':
                row['brier'],row['ece'] = '',''
        csv_report('EXTERNAL_CONFIGURATION_RESULTS.csv',external_rows)
        csv_report('EXTERNAL_PER_SCENE_RESULTS.csv',external_scene_rows)
        csv_report('EXTERNAL_ERROR_CASES.csv',external_errors,
            ['evaluation','method','seed','run_id','target','truth','decision','score','error'])
    recovery_states = list(OUT.glob('recovery400_state_v*.json'))
    recovery_path = (max(recovery_states,key=lambda p:int(p.stem.rsplit('_v',1)[1]))
        if recovery_states else OUT/'recovery400_state_v1.json')
    if recovery_path.exists():
        recovery = read(recovery_path)
        status.update(phase='RECOVERY400_ACTUAL_COLLECTION',
            previous_138_stop_reason='Finite seed=1 queues exhausted; 400 was only a stop ceiling. '
                'Budgets were not exhausted. Individual physical failures were quarantined.',
            recovery400=dict(raw_state_path=str(recovery_path.relative_to(ROOT)),
                raw_state_sha256=sha(recovery_path),status=recovery['status'],active=recovery['active'],
                actual=recovery['actual'],remaining_jobs=len(recovery['remaining']),
                quarantined=recovery['quarantined'],deferred=recovery.get('deferred',{}),
                budget_used=recovery['budget_used']),
            old_external16_scope='Already used for method selection; development evidence, not blind test',
            resume_command='env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
                '/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u '
                'scripts/round4070_g/run_sim5090_recovery400.py --manifest-version '
                +recovery_path.stem.rsplit('_v',1)[1],
            resume_execution='Resume the immutable recovery manifest. Existing raw episodes are never '
                'relaunched. Carry forward all quarantines; train only after >=400 complete, P/B >=120 '
                'each and reserved new test configurations pass actual physics.',
            screening400_evaluated_jobs=sum(1 for p in (OUT/'screening/screening400_v1').glob('*/result.json')
                if read(p).get('status')=='EXPLORATORY_EVALUATED'))
        new_cohort,new_run = OUT/'screening400_cohort_v1.json',OUT/'screening/screening400_v1'
        status['screening400_cohort_ready'] = new_cohort.exists()
        status['formal_screening_cohort_ready'] = new_cohort.exists()
        observability = DEST/'PROBE_OBSERVABILITY_ACTUAL.json'
        if observability.exists():
            status['probe_observability'] = read(observability)
        if (new_run/'training_manifest.json').exists():
            from summarize_sim5090_screening import summarize
            model_status = summarize(new_run,new_cohort)
            if model_status:
                status.update(phase='RECOVERY400_MODEL_SCREENING',screening400_model_status=model_status,
                    train_physical_configurations=model_status['role_counts']['train']['configurations'],
                    test_physical_configurations=model_status['role_counts']['test']['configurations'],
                    evaluated_model_jobs=model_status['evaluated_model_jobs'],
                    provisional_learning_candidates=model_status['provisional_learning_candidates'])
                if recovery['status']=='COLLECTION_AND_TRAINING_FINISHED' and model_status['evaluated_model_jobs']==155:
                    status.update(completion='SCREENING400_DONE_RESEARCH_IN_PROGRESS',
                        method_recommendation=model_status['provisional_learning_candidates'])
        reopened = sorted(OUT.glob('recovery_native_reopen*.json'))
        if reopened:
            evidence = read(reopened[-1])
            status['recovery_native_readback'] = dict(raw_path=str(reopened[-1].relative_to(ROOT)),
                sha256=sha(reopened[-1]),source_sha256=evidence['source_sha256'],
                runs_reopened=evidence['runs_reopened'],scope=evidence['scope'])
    write(DEST/'PROGRESS_CHECKPOINT.json',status)
    print(json.dumps({k:status[k] for k in ('g1_new_launches','g1_new_recorded_control_steps','physics_scene_status_counts','stable_free_space_depth_candidates')}))


if __name__=='__main__':
    main()
