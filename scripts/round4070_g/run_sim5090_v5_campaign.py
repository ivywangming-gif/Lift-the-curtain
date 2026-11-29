"""Persistent serial Natural V5 campaign; real tasks, heartbeat, bounded budget.

Run under the user's systemd manager, outside the Codex session cgroup. Task
directories and immutable registrations prevent duplicate physical launches.
"""
from datetime import datetime,timezone
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import psutil
from run_sim5090_v1 import ROOT,read,sha,write,gpu_memory
from run_sim5090_v3_queue import runtime_environment,builder_ready_scenes
from sim5090_natural_v5_policy import PROTOCOL

HERE=ROOT/'scripts/round4070_g'
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5'
OLD=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
PRIORITY=['BI_A03_EMPTY_CONTROL','BI_A01_BASIC_CLOTH','BI_A02_RIGID_BOARD',
    'BI_D_DENSITY_VERY_HIGH','BI_B_WALL_02CM','BI_B_WALL_08CM',
    'BI_C_LEFT_EDGE_FIXED','BI_C_RIGHT_EDGE_FIXED']


def now():return datetime.now(timezone.utc).isoformat()


def register():
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'campaign_manifest.json'
    if path.exists():return read(path)
    old=read(OLD/'continuations/v4_17_coverage_predictive_memory/budget_registration_v1.json')
    actual={}
    for f in (OLD/'queues').glob('v4_17_cover_*/state.json'):
        for r in read(f).get('completed',[]):actual[r['run_id']]=r
    # Every actually launched old main is charged, including the last completed
    # queue not yet adopted by its dead parent. No assumption of zero execution.
    consumed=len(actual)
    old_remaining=old['maximum_new_main_launches']-consumed
    source=[Path(__file__),HERE/'sim5090_g1_natural_v5.py',HERE/'sim5090_natural_v5_policy.py',
        HERE/'sim5090_native_parameter_readback_v4.py',HERE/'bimanual_dynamic_scene_builder.py',
        HERE/'physics_scene_builder.py',ROOT/'external_inputs/falcon/g1_29dof.onnx']
    scenes=PRIORITY+[s for s in builder_ready_scenes() if s not in PRIORITY]
    configs=old['physical_configs'];tasks=[]
    # Initial action validation is itself a real right reference from initial
    # conditions. Its later left counterpart never restores a saved USD state.
    for draw in range(4):
        for seed in (31,32):
            for scene in scenes:
                cfg=next((c for c in configs if c['draw']==draw and c['scene_id']==scene),None)
                if cfg is None:continue
                tasks.append(dict(cfg,seed=seed,reference_side='right',task_id=f'{scene}_d{draw}_s{seed}_right',
                    stage='A_ACTION_VALIDATION' if draw==0 and seed==31 and scene in PRIORITY else 'B_C_REFERENCE_COVERAGE'))
                tasks.append(dict(cfg,seed=seed,reference_side='left',task_id=f'{scene}_d{draw}_s{seed}_left',stage='C_LEFT_REFERENCE'))
    # Stage A priorities first, then first right-side coverage of every builder,
    # then complementary sides, then repeats. All retain frozen draw families.
    tasks.sort(key=lambda t:(0 if t['stage']=='A_ACTION_VALIDATION' else 1 if t['draw']==0 and t['seed']==31 and t['reference_side']=='right' else 2,t['draw'],t['seed']))
    manifest=dict(schema='SIM5090_NATURAL_V5_CAMPAIGN_V1',registered_utc=now(),owner_authorization='Current owner Natural V5 software-only continuous campaign request; no administrative signatures.',
        protocol=PROTOCOL,old_budget_sha256=sha(OLD/'continuations/v4_17_coverage_predictive_memory/budget_registration_v1.json'),
        actual_old_main_launches_charged=consumed,unspent_old_main_allowance=old_remaining,
        old_state_preserved=True,legacy_ledgers_reset=False,old_completed_run_ids=sorted(actual),
        maximum_reference_launches=len(tasks),launch_accounting='V5 pair is two complete initial-state runs, replacing middle-state candidate restoration. All 836 V5 tasks separately registered; old unspent tasks retired, not reset.',
        maximum_steps_per_reference=100000,maximum_total_reference_steps=len(tasks)*100000,
        incremental_allowance_vs_unspent_old_main= len(tasks)-old_remaining,
        early_branch_budget=32,maximum_early_branch_steps=3200000,
        repair_retry_budget=8,maximum_repair_steps=800000,retry_rule='At most one retry only with a recorded targeted revision; no automatic identical retries.',
        safety=dict(gpu_stop_mib=24576,rss_stop_mib=36864,available_ram_min_mib=4096,minimum_disk_gib=80,concurrent_kit=1),
        sources={str(p.relative_to(ROOT)):sha(p) for p in source},tasks=tasks,
        video_limit=8,video_scenes=PRIORITY[1:]+['BI_C_FOUR_CORNERS'],
        training_thresholds=[120,400],training_seeds=list(range(50900,50905)),
        training_support=dict(min_each_class=30,min_scene_families=6,min_physical_groups=20),
        stages=dict(A='Actual unload/reposition/side-probe validation before scale',B='Original 53 builders; individual failures isolated',
            C='Two full initial-state reference sides, independent audit, masked missing labels',
            D='At >=120 supported supervised episodes, formal five-seed training',E='At >=400 supported episodes, expanded mechanisms',
            F='Actual early branches only after registered calibrated model selection; no Y_ref=Y_now assumption',G='At most eight actual composites, low priority'),
        scientific_status='No method ranked; no risk guarantee; missing supervision is never a negative.')
    write(path,manifest)
    snapshot=OUT/'source_snapshot';snapshot.mkdir()
    for name in manifest['sources']:shutil.copyfile(ROOT/name,snapshot/Path(name).name)
    return manifest


def resource():
    return dict(gpu_mib=gpu_memory(),available_ram_mib=psutil.virtual_memory().available/1024**2,
        rss_mib=psutil.Process().memory_info().rss/1024**2,free_disk_gib=shutil.disk_usage(ROOT).free/1024**3)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--status',action='store_true');args=parser.parse_args()
    statepath=OUT/'state.json'
    if args.status:
        d=read(statepath) if statepath.exists() else dict(status='NOT_STARTED')
        print(json.dumps(d,ensure_ascii=False,indent=2));return
    lock=(OUT/'campaign.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:print('Existing V5 campaign live; no duplicate.',flush=True);return
    manifest=register();completed=read(statepath).get('completed',[]) if statepath.exists() else []
    interrupt=False
    def stop(sig,frame):
        nonlocal interrupt
        interrupt=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def save(status,task=None,child=None,**extra):
        dataset=read(OUT/'dataset_state.json') if (OUT/'dataset_state.json').exists() else {}
        r=resource()
        write(statepath,dict(schema='SIM5090_NATURAL_V5_LIVE_STATE_V1',pid=os.getpid(),status=status,
            heartbeat_utc=now(),phase=(task or {}).get('stage'),scene_id=(task or {}).get('scene_id'),
            current_physical_configuration=(task or {}).get('physical_config_id'),current_task=task,
            child_pid=child,task_started_utc=task_start if task else None,
            completed=completed,completed_reference_runs=len(completed),remaining_registered_tasks=len(manifest['tasks'])-len(completed),
            valid_supervised_episodes=dataset.get('episodes',0),truth_counts=dataset.get('labels',{}),
            asymmetric_labels=dataset.get('asymmetric',0),independent_configs=dataset.get('physical_configs',0),
            covered_scenes=len({r['scene_id'] for r in completed}),resources=r,
            technical_failures=[dict(task_id=x['task_id'],scene_id=x['scene_id'],reason=x.get('reason')) for x in completed if x['status'] not in ('REFERENCE_AUDITED',)],
            training_status=read(OUT/'training_state.json') if (OUT/'training_state.json').exists() else dict(status='WAITING_FOR_VALID_DATA'),
            stage_dependencies=manifest['stages'],manifest_sha256=sha(OUT/'campaign_manifest.json'),
            research_complete=False,**extra))
    task_start=None
    env=runtime_environment()
    for task in manifest['tasks']:
        if any(c['task_id']==task['task_id'] for c in completed):continue
        if interrupt:save('STOP_REQUESTED_AT_TASK_BOUNDARY');return
        if any(sha(ROOT/n)!=h for n,h in manifest['sources'].items()):save('PINNED_SOURCE_REVISION_REQUIRED');return
        from sim5090_v5_readiness import readiness
        gate=readiness(completed);write(OUT/'action_readiness.json',gate)
        if task['stage'] not in ('A_ACTION_VALIDATION','A_EXECUTOR_REPAIR') and not gate['scale_allowed']:
            save('TECHNICALLY_BLOCKED_SCALE_ACTION_VALIDATION',readiness=gate);return
        if task['stage'] not in ('A_ACTION_VALIDATION','A_EXECUTOR_REPAIR') and not task.get('decision_mode'):
            # Preserve remaining tasks and budget; do not relaunch an unchanged
            # failed physical config under another seed to manufacture counts.
            failed=[r for r in completed if r.get('protocol_revision')==PROTOCOL['id'] and
                r.get('config_sha256')==task['config_sha256'] and r['status'] not in ('REFERENCE_AUDITED',)]
            if failed:
                save('ISOLATING_AFFECTED_CONFIGURATION_CONTINUING_OTHERS',task,
                    isolated_pending_task=task['task_id'],blocking_run=failed[-1]['task_id'])
                continue
        if sha(ROOT/task['config_path'])!=task['config_sha256']:
            save('SCENE_CONFIGURATION_BYTES_CHANGED',task);return
        r=resource()
        if r['free_disk_gib']<80 or r['available_ram_mib']<4096 or r['gpu_mib']>=24576:
            save('GLOBAL_RESOURCE_STOP');return
        # A run directory with no summary is preserved as interrupted, never
        # silently replayed or counted as a negative result.
        raw=OUT/'raw'/task['task_id'];task_start=now()
        if raw.exists() and not (raw/'summary.json').exists():
            completed.append(dict(task,status='INTERRUPTED_RAW_ISOLATED',reason='Missing final summary; exact physical result unknown',raw_path=str(raw.relative_to(ROOT))))
            save('ISOLATED_INTERRUPTED_CONTINUING');continue
        if not raw.exists():
            raw.parent.mkdir(exist_ok=True)
            asset=read(ROOT/task['config_path']);width=float(asset['scene_config']['geometry'].get('width_m',1.2))
            argv=[sys.executable,'-u',str(HERE/'sim5090_g1_natural_v5.py'),'--run-root',str(raw),
                '--scene-id',task['scene_id'],'--scene-config',str(ROOT/task['config_path']),
                '--motion-profile','natural_continuous_v4','--scene-plane-x','5.4','--start-distance-m','5',
                '--approach-standoff-m',str(PROTOCOL['visible_standoff_m']),'--wall-time-limit-s','1800','--max-physics-steps','100000',
                '--effort-monitor','pd-proxy','--ik-joint-speed-limit-rps','.15','--probe-rise-ratio','.8',
                '--reference-side',task['reference_side'],'--visible-width-m',str(width),'--seed',str(task['seed'])]
            if task.get('early_probe_s') is not None:argv+=['--early-probe-s',str(task['early_probe_s'])]
            if task.get('decision_mode'):argv+=['--decision-mode',task['decision_mode']]
            if task.get('online_registration'):
                if sha(ROOT/task['online_registration'])!=task['online_registration_sha256']:raise ValueError('Online checkpoint registration bytes changed')
                argv+=['--online-registration',str(ROOT/task['online_registration'])]
            log=OUT/'logs'/(task['task_id']+'.log');log.parent.mkdir(exist_ok=True)
            # Same global lock used by old physics and renderer ensures that
            # migration cannot race an orphan Native process.
            with log.open('a') as handle:
                child=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
                begin=time.monotonic()
                while child.poll() is None:
                    save('RUNNING_ACTUAL_REFERENCE_PHYSICS',task,child.pid,log_path=str(log.relative_to(ROOT)))
                    if time.monotonic()-begin>1980:child.terminate()
                    time.sleep(5)
                returncode=child.returncode
        else:returncode=None
        summary=read(raw/'summary.json') if (raw/'summary.json').exists() else {}
        if summary.get('hard_stop')=='GLOBAL_RESOURCE_LIMIT':save('GLOBAL_RESOURCE_STOP',task);return
        result=dict(task,raw_path=str(raw.relative_to(ROOT)),return_code=returncode,
            actual_physics_steps=summary.get('actual_physics_steps'),status='EXECUTED_PENDING_AUDIT',
            reason=summary.get('hard_stop') or summary.get('reference_reason') or summary.get('reason'))
        audit_result={}
        try:
            from audit_sim5090_natural_v5 import audit
            audit_result=audit(raw,task)
            result.update(status='REFERENCE_AUDITED' if audit_result['label_valid'] else 'TECHNICAL_OR_MISSING_REFERENCE',
                side_label=audit_result['label'],reason=audit_result['reason'])
        except Exception as exc:
            result.update(status='AUDIT_OR_EXPORT_FAILED',reason=str(exc))
            write(raw/'postprocess_failure.json',dict(reason=str(exc),traceback=traceback.format_exc()))
        completed.append(result);save('ACTUAL_REFERENCE_RESULT_RECORDED',task)
        if task.get('decision_mode'):
            from update_sim5090_v5_dataset import paired_initial_state
            try:pair=paired_initial_state(dict(left=dict(raw_path=task['source_reference_branches']['left']),right=result))
            except (ValueError,KeyError,FileNotFoundError) as exc:pair=dict(valid=False,reason=str(exc))
            valid_evaluation=bool(audit_result.get('physical_valid') and pair['valid'] and summary.get('pointgoal_completed'))
            navigation=summary.get('final_navigation_decision');truth=task['reference_overall']
            write(raw/'online_development_evaluation.json',dict(mode=task['decision_mode'],
                reference_truth=task['reference_truth'],reference_overall=task['reference_overall'],
                evaluation_valid=valid_evaluation,initial_reference_comparability=pair,
                false_reject=(truth==1 and navigation=='BLOCKED') if valid_evaluation else None,
                false_pass=(truth==0 and navigation=='PASSABLE') if valid_evaluation else None,
                actual_outcome_valid=audit_result.get('physical_valid',False),
                actual_direct_outcome=result.get('side_label'),technical_failure_is_not_blocked=True,
                candidate_choice=summary.get('actual_selected_candidate'),
                proposal=summary.get('release_proposal'),final_navigation=summary.get('final_navigation_decision'),
                model_is_not_reference_label_generator=True,new_confirmation=False))
        from update_sim5090_v5_dataset import update
        data=update(manifest,completed)
        from sim5090_v5_stage_hooks import advance
        advance(manifest,data,completed)
        # Stop expansion only for a reproducible shared code/control error;
        # cloth-specific failures remain isolated and other builders continue.
        if len(completed)<=2 and result['status']=='AUDIT_OR_EXPORT_FAILED':save('STAGE_A_SHARED_TECHNICAL_BLOCK',task);return
        if task['scene_id']=='BI_A03_EMPTY_CONTROL' and task['stage']=='A_ACTION_VALIDATION':
            action_phases={e['phase'] for e in summary.get('motion_phase_events',[])}
            if summary.get('hard_stop') or not {'UNLOAD','REPOSITION','SIDE_PROBE'}.issubset(action_phases):
                save('STAGE_A_SHARED_ACTION_BLOCK',task);return
    save('REGISTERED_COVERAGE_RETURNED_RESEARCH_NOT_COMPLETE')


if __name__=='__main__':main()
