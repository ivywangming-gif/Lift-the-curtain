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
        status.update(formal_screening_cohort_ready=True,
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
        command = ['env','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
            '/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python','-u',
            'scripts/round4070_g/run_sim5090_paired_pipeline.py','--queue-name','paired_parameter_dr01',
            '--entry','sim5090_g1_parameter_dr_v1.py','--scenes',*PROFILES,
            '--seeds',*[str(i) for i in range(1,21)],'--scene-version',
            *[name+':dr1' for name in PROFILES],'--stop-at-complete','400']
        status.update(phase='PARAMETER_DR_AND_EXTERNAL_VALIDATION',resume_command=shlex.join(command),
            parameter_dr_budget='research/round4070_comprehensive_traversability/sim5090_v2/PARAMETER_DR_BUDGET_V1.json')
    external = []
    external_rows = []
    for path in sorted((OUT/'screening').glob('external*/summary.json')):
        result = read(path)
        external.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),
            episodes=result['episode_count'],configurations=result['physical_configurations'],
            evaluated_jobs=result['evaluated_jobs'],fitting_and_threshold_changes=False))
        for row in result['results']:
            external_rows.extend(dict(evaluation=str(path.parent.relative_to(ROOT)),
                method=row['method'],seed=row['seed'],**m) for m in row['metrics'])
    status['external_configuration_evaluations'] = external
    if external_rows:
        csv_report('EXTERNAL_CONFIGURATION_RESULTS.csv',external_rows)
    write(DEST/'PROGRESS_CHECKPOINT.json',status)
    print(json.dumps({k:status[k] for k in ('g1_new_launches','g1_new_recorded_control_steps','physics_scene_status_counts','stable_free_space_depth_candidates')}))


if __name__=='__main__':
    main()
