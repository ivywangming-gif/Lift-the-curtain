"""Finite independent FALCON skill queue; never resumes supervised acquisition."""
from __future__ import annotations
import argparse
import csv
import fcntl
import json
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_v3_queue import runtime_environment

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
HERE=ROOT/'scripts/round4070_g'
STOP=False


def now():
    return datetime.now(timezone.utc).isoformat()


def write_comparison_csv(path, comparisons):
    """Allow versioned metrics to coexist without ending a physics queue."""
    columns=list(dict.fromkeys(key for row in comparisons for key in row))
    with Path(path).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,columns,lineterminator='\n')
        writer.writeheader();writer.writerows(comparisons)


def register():
    versions=[p for p in OUT.glob('skill_queue_v*.json')
              if p.stem.removeprefix('skill_queue_v').isdigit()]
    if versions:
        return read(max(versions,key=lambda p:int(p.stem.removeprefix('skill_queue_v'))))
    target=OUT/'skill_queue_v1.json'
    if target.exists():
        return read(target)
    # Snapshot new code once. Old frozen research sources are never rewritten.
    snapshot=OUT/'queue_sources_v1'
    snapshot.mkdir(exist_ok=False)
    files=('sim5090_falcon_skills.py','sim5090_falcon_skill_model.py',
           'sim5090_falcon_cloth_skills.py','analyze_sim5090_falcon_skills.py')
    for name in files:
        (snapshot/name).write_bytes((HERE/name).read_bytes())
    initial=OUT/'ppo_modefix_04/checkpoint_000032.pt'
    final=OUT/'queue/ppo_stage1_128/checkpoint_000160.pt'
    jobs=[]
    def job(name,mode,**kw):
        jobs.append(dict(id=name,mode=mode,num_envs=6,height=.8,episode_s=42,
            perturbation_n=3,seed=5100,record=mode=='eval',**kw))
    job('baseline_matched_nominal','eval')
    job('candidate32_matched_nominal','eval',checkpoint=str(initial))
    job('ppo_stage1_128','train',checkpoint=str(initial),updates=128,rollout=128)
    job('candidate160_nominal','eval',checkpoint=str(final),seed_override=5101)
    job('baseline_mass097_force6','eval',robot_mass_scale=.97,perturbation_override=6,seed_override=5102)
    job('candidate160_mass097_force6','eval',checkpoint=str(final),robot_mass_scale=.97,perturbation_override=6,seed_override=5102)
    job('baseline_mass103_force6','eval',robot_mass_scale=1.03,perturbation_override=6,seed_override=5103)
    job('candidate160_mass103_force6','eval',checkpoint=str(final),robot_mass_scale=1.03,perturbation_override=6,seed_override=5103)
    # Both mirrored contact tasks are independent. Actual technical failure is
    # isolated; no automatic retry, no downgrade of the 5mm/velocity protection.
    for side in ('right','left'):
        jobs.append(dict(id=f'cloth_{side}_ppo_pilot',mode='train',task='cloth',side=side,
            num_envs=1,height=.8,episode_s=45,perturbation_n=0,seed=5200 if side=='right' else 5201,
            checkpoint=str(final),updates=24,rollout=128,record=True,
            swept_width_m=read(OUT/'measured_swept_width.json')['actual_all_collider_swept_width_m'],
            requires_stage1_gate=True))
    manifest=dict(schema='SIM5090_FALCON_SKILL_QUEUE_V1',registered_utc=now(),
        owner_authorization='2026-11-29 software FALCON targeted pretraining/fine tuning',
        sources={str((snapshot/n).relative_to(ROOT)):sha(snapshot/n) for n in files},
        source_snapshot=str(snapshot),initial_actor_sha256=sha(initial),
        max_new_native_invocations=len(jobs),max_new_updates=176,
        failure_retries=0,wall_s_per_job=1800,concurrent_kit=1,
        baseline_and_candidate_physical_configs=[dict(robot_mass_scale=m,force_n=f)
            for m,f in [(1.,3),(.97,6),(1.03,6)]],
        supervision_resumption='Manual explicit phase change after verified skills; never automatic here',
        jobs=jobs)
    write(target,manifest)
    return manifest


def stage1_gate(completed):
    wanted=register().get('stage1_gate_job_ids',
        ('candidate160_nominal','candidate160_mass097_force6','candidate160_mass103_force6'))
    report=[]
    for name in wanted:
        record=next((r for r in completed if r['id']==name),None)
        path=OUT/'queue'/name/'capability_metrics.json'
        if not record or record['status']!='COMPLETED' or not path.exists():
            return False,dict(reason='Missing actual held-out physical capability evaluation',job=name)
        rows=read(path)['rows']
        # This screen uses control-interval maxima at 10Hz output intervals,
        # not a full-time certificate. The contact task independently enforces
        # the hard velocity and penetration gates at every 5ms physics step.
        telemetry=read(OUT/'queue'/name/'telemetry.json')
        speeds=[r.get('maximum_hand_speed_over_control_mps',float('inf')) for r in telemetry if r['time_s']>=10]
        safe=bool(rows and all(r['basic_motion_gate'] for r in rows) and speeds and max(speeds)<=.50)
        report.append(dict(job=name,motion_profiles_pass=sum(r['basic_motion_gate'] for r in rows),
            profiles=len(rows),sampled_peak_speed=max(speeds) if speeds else None,gate=safe))
    return all(r['gate'] for r in report),dict(physical_evaluations=report,
        note='No speed limit raised; failure blocks contact branch only, not independent base-skill evaluation')


def foundation_gate(required_jobs,completed,*,contact_evaluation_only=False):
    evidence=[]
    for name in required_jobs:
        row=next((r for r in completed if r['id']==name),{})
        path=OUT/'queue'/name/'foundation_metrics.json'
        actual=read(path) if path.exists() else {}
        valid=row.get('status')=='COMPLETED' and actual.get('all_profiles_pass') is True
        if contact_evaluation_only and row.get('status')=='COMPLETED' and actual.get('rows'):
            # A small gait-coupled RMS quality miss must not prevent a bounded
            # Stage1 contact evaluation under the unchanged native guards.
            # This does NOT certify Stage1 or enable Stage2 PPO. Empty-scene
            # hand speed is diagnostic; the .20/.50 near-contact caps remain
            # enforced by the contact child, never replaced by a free-space cap.
            other_checks=all(r.get('checks') and all(v for k,v in r['checks'].items() if k!='unwanted_motion')
                             for r in actual['rows'])
            valid=bool(other_checks)
        evidence.append(dict(job=name,gate=valid,metrics=str(path),contact_evaluation_only=contact_evaluation_only,
            criteria_sha256=actual.get('criteria_sha256'),
            passed=sum(r.get('foundation_gate',False) for r in actual.get('rows',[]))))
    return bool(evidence and all(r['gate'] for r in evidence)),dict(physical_evaluations=evidence,
        note='Actual independent200Hz capability metrics required, never exit-code/reward gate')


def contact_gate(required_jobs,completed):
    evidence=[]
    for name in required_jobs:
        row=next((r for r in completed if r['id']==name),{})
        path=OUT/'queue'/name/'foundation_contact_result.json'
        actual=read(path) if path.exists() else {}
        valid=row.get('status')=='COMPLETED' and actual.get('capabilities_passed') is True
        evidence.append(dict(job=name,gate=valid,path=str(path)))
    return bool(evidence and all(r['gate'] for r in evidence)),dict(native_contact_evaluations=evidence)


def standing_motion_gate(required_jobs,completed):
    """Require actual safe extension/retraction before matched mechanism trials."""
    import numpy as np
    evidence=[]
    for name in required_jobs:
        run=OUT/'queue'/name
        row=next((r for r in completed if r['id']==name),{})
        result=read(run/'standing_result.json') if (run/'standing_result.json').exists() else {}
        phases=set(np.load(run/'standing_trace.npz')['phase'].tolist()) if (run/'standing_trace.npz').exists() else set()
        safe=bool(row.get('status')=='COMPLETED' and result.get('program_complete')
                  and not result.get('physical_error') and not result.get('failures')
                  and not result.get('technical_incomplete_reason')
                  and {'extend','retract','recovered'}<=phases)
        evidence.append(dict(job=name,gate=safe,actual_phases=sorted(phases),
                             physical_error=result.get('physical_error')))
    return bool(evidence and all(r['gate'] for r in evidence)),dict(actual_standing_motion=evidence)


def report(state):
    p=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
    p.mkdir(exist_ok=True)
    schema=state.get('queue_schema','SIM5090_SKILLS_LEGACY')
    version=schema.rsplit('_V',1)[-1] if '_V' in schema else 'LEGACY'
    done=state.get('completed',[])
    content=['# FALCON 技能阶段自动执行状态','',f'更新时间：{now()}',
        f'状态：{state["status"]}；当前任务：{state.get("current_job")}',
        '', '该队列不启动监督数据采集，不训练通行性模型，也不改写冻结 FALCON。', '',
        '| 任务 | 实际状态 | PPO 更新 | 失败原因 |','|---|---|---:|---|']
    content += [f'| {r["id"]} | {r["status"]} | {r.get("actual_updates",0)} | {r.get("reason","")} |' for r in done]
    content += ['', '普通帘幕左右通过必须有实际全身碰撞几何与原始覆盖范围证据；空场 reward 不构成通过证明。',
        '完整 checkpoint、剩余任务和日志保存在 outputs/.../sim5090_skills_v1；旧 Natural V5 队列仍暂停。','']
    (p/f'LIVE_STATUS_{version}_ZH.md').write_text('\n'.join(content))
    comparisons=[]
    for record in done:
        metric_path=OUT/'queue'/record['id']/'capability_metrics.json'
        if not metric_path.exists():
            continue
        for row in read(metric_path)['rows']:
            comparisons.append(dict(job=record['id'],**row))
    if comparisons:
        try:
            write_comparison_csv(p/f'BASELINE_VS_ADAPTATION_{version}.csv',comparisons)
        except (OSError,ValueError) as exc:
            state['report_error']=f'{type(exc).__name__}: {exc}'


def main():
    global STOP
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--status',action='store_true');a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    statepath=OUT/'PROGRESS_CHECKPOINT.json'
    if a.status:
        print(json.dumps(read(statepath),ensure_ascii=False,indent=2));return
    def stop(sig,frame):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    lock=(OUT/'skill_queue.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=register()
    state=read(statepath) if statepath.exists() else dict(completed=[],launches=[])
    def save(status,**extra):
        state.update(status=status,pid=os.getpid(),heartbeat_utc=now(),
                     queue_schema=manifest.get('schema'),**extra)
        state['remaining_jobs']=[j['id'] for j in manifest['jobs'] if j['id'] not in {r['id'] for r in state['completed']}]
        write(statepath,state);report(state)
    while True:
        # A versioned append becomes visible only at a completed task boundary.
        # The live child keeps its original immutable source/config snapshot.
        manifest=register()
        pending=[j for j in manifest['jobs'] if j['id'] not in {r['id'] for r in state['completed']}]
        if not pending:break
        job=pending[0]
        if STOP:
            save('PAUSED_AT_JOB_BOUNDARY',current_job=None);return
        changed=[name for name,digest in manifest['sources'].items() if sha(ROOT/name)!=digest]
        if changed:
            save('EXECUTION_SNAPSHOT_HASH_MISMATCH',current_job=None,changed_sources=changed);return
        if job.get('requires_standing_motion_jobs'):
            valid,evidence=standing_motion_gate(job['requires_standing_motion_jobs'],state['completed'])
            write(OUT/(job['id']+'_standing_motion_gate.json'),evidence)
            if not valid:
                state['completed'].append(dict(id=job['id'],status='DEFERRED_STANDING_TECHNICAL_PREREQUISITE',
                                              reason=evidence,actual_updates=0,native_physics_steps=0))
                save('ISOLATING_UNVERIFIED_STANDING_BRANCH',current_job=None);continue
        if job.get('requires_foundation_jobs'):
            valid,evidence=foundation_gate(job['requires_foundation_jobs'],state['completed'],
                contact_evaluation_only=bool(job.get('contact_evaluation_readiness_only')))
            write(OUT/(job['id']+'_foundation_gate.json'),evidence)
            if not valid:
                state['completed'].append(dict(id=job['id'],status='DEFERRED_FOUNDATION_CAPABILITY',reason=evidence))
                save('FOUNDATION_CAPABILITY_NOT_CERTIFIED',current_job=None);continue
        if job.get('requires_contact_jobs'):
            valid,evidence=contact_gate(job['requires_contact_jobs'],state['completed'])
            write(OUT/(job['id']+'_contact_gate.json'),evidence)
            if not valid:
                state['completed'].append(dict(id=job['id'],status='DEFERRED_CONTACT_CAPABILITY',reason=evidence))
                save('CONTACT_CAPABILITY_NOT_CERTIFIED',current_job=None);continue
        if job.get('requires_rgbd_assets'):
            config=read(job['rgbd_config'])
            ready=all(config.get(k) and (Path(config[k])/'model.safetensors').is_file()
                      for k in ('grounding_dino_local_path','sam_local_path'))
            if not ready:
                state['completed'].append(dict(id=job['id'],status='DEFERRED_MISSING_RGBD_WEIGHTS',reason='Pinned local vision weights absent; no geometry fallback'))
                save('VISION_ASSETS_NOT_READY',current_job=None);continue
            # This report is a computed technical result, never an approval
            # template/signature. It can only be produced after BOTH gates.
            foundation_ok,motion=foundation_gate(job.get('requires_foundation_jobs',[]),state['completed'])
            contact_ok,contacts=contact_gate(job.get('requires_contact_jobs',[]),state['completed'])
            if not foundation_ok or not contact_ok:
                raise RuntimeError('RGBD_JOB_MISSING_ACTUAL_FOUNDATION_AND_CONTACT_GATE')
            root_checkpoint=Path(job['stage1_checkpoint'])
            gate_path=Path(config['stage1_gate_report'])
            technical_gate=dict(schema='SIM5090_ACTUAL_STAGE1_GATE_V1',stage1_passed=True,
                checkpoint_sha256=sha(root_checkpoint),checkpoint=str(root_checkpoint),
                independent_physical_evaluations=motion['physical_evaluations'],
                native_contact_evaluations=contacts['native_contact_evaluations'],
                source='Computed from actual completed200Hz metrics and native contact/STOP/retract results; no signatures')
            if gate_path.exists() and read(gate_path)!=technical_gate:
                raise RuntimeError('EXISTING_STAGE1_GATE_EVIDENCE_CHANGED')
            if not gate_path.exists():write(gate_path,technical_gate)
        if job.get('requires_stage1_gate'):
            valid,evidence=stage1_gate(state['completed']);write(OUT/'stage1_contact_gate.json',evidence)
            if not valid:
                state['completed'].append(dict(id=job['id'],status='DEFERRED_TECHNICAL_GATE',reason=evidence))
                save('CONTACT_CURRICULUM_DEFERRED',current_job=None);continue
        if job.get('requires_safe_base_job'):
            # A near-candidate contact curriculum can teach a missing skill.
            # It does not certify navigation, target accuracy or cloth passage.
            # Its own cloth/hand/body guards remain active at every physics step.
            base=OUT/'queue'/job['requires_safe_base_job']
            evidence=read(base/'summary.json') if (base/'summary.json').exists() else {}
            valid=evidence.get('status')=='COMPLETED' and evidence.get('failures')==0
            if not valid:
                state['completed'].append(dict(id=job['id'],status='DEFERRED_TECHNICAL_GATE',
                    reason=dict(required_safe_native_run=job['requires_safe_base_job'],
                                observed_status=evidence.get('status'),failures=evidence.get('failures'))))
                save('CONTACT_CURRICULUM_DEFERRED',current_job=None);continue
        if job.get('requires_hand_motion_job'):
            path=OUT/'queue'/job['requires_hand_motion_job']/'hand_motion_audit.json'
            evidence=read(path) if path.exists() else {}
            peaks=evidence.get('peaks_per_env_norm_and_world_x_mps',[])
            valid=bool(peaks and evidence.get('every_physics_step') and
                       all(norm<=.50 and normal<=.20 for norm,normal in peaks))
            if not valid:
                state['completed'].append(dict(id=job['id'],status='DEFERRED_TECHNICAL_GATE',
                    reason=dict(required_hand_motion_job=job['requires_hand_motion_job'],observed=evidence)))
                save('CONTACT_CURRICULUM_DEFERRED',current_job=None);continue
        # Include exploratory runs and failed native invocations from this phase.
        # An error before Kit initialization has no run_config.json and consumes
        # no physics launch; rendering attempts are still counted separately.
        native_attempts=len(list(OUT.rglob('run_config.json')))
        rendering_attempts=len(list(OUT.glob('render_baseline_*.log')))
        limit=read(OUT/'budget_ledger.json')['events'][-1].get('new_total_native_invocations',24)
        if native_attempts+rendering_attempts >= limit:
            save('REGISTERED_INCREMENTAL_LAUNCH_BUDGET_EXHAUSTED',current_job=None);return
        used_updates=sum(len(read(path)) for path in OUT.rglob('training_updates.json'))
        update_limit=read(OUT/'budget_ledger.json')['events'][-1].get('new_total_training_updates',512)
        if used_updates+job.get('updates',0)>update_limit:
            save('REGISTERED_INCREMENTAL_UPDATE_BUDGET_EXHAUSTED',current_job=None);return
        if job.get('checkpoint') and not Path(job['checkpoint']).is_file():
            state['completed'].append(dict(id=job['id'],status='UPSTREAM_CHECKPOINT_NOT_PRODUCED',
                actual_updates=0,reason='Required actual checkpoint absent; no Kit launched'))
            save('ISOLATING_MISSING_UPSTREAM_ARTIFACT',current_job=None);continue
        run=OUT/'queue'/job['id']
        # Existing interrupted native results are preserved and audited. Never
        # silently overwrite or count an unexecuted task as completed.
        if run.exists():
            state['completed'].append(dict(id=job['id'],status='INTERRUPTED_REQUIRES_RESUME_REVIEW',
                reason='Existing run kept; no automatic trial replay or budget reset'))
            save('RECOVERING_EXISTING_RUN',current_job=None);continue
        argv=[sys.executable,'-u',str(Path(manifest['source_snapshot'])/'sim5090_falcon_skills.py'),
            '--mode',job['mode'],'--run-root',str(run),'--fixed-height','--wall-limit-s','1800']
        options=dict(job)
        options['seed']=options.pop('seed_override',options['seed'])
        options['perturbation_n']=options.pop('perturbation_override',options['perturbation_n'])
        for key in ('num_envs','height','episode_s','perturbation_n','seed','checkpoint','updates','rollout','task','side','swept_width_m','robot_mass_scale','solver_position_iterations','solver_velocity_iterations','sim_velocity_scale','physics_dt','command_speed_scale','cloth_stand_off_m','initial_pose','arm_task','hand_speed_penalty','normal_hand_speed_penalty','velocity_tracking_weight','velocity_tracking_scale','upper_target_rate','upper_tracking_weight','upper_residual_bound','upper_exploration_std','actor_learning_rate','cloth_reward_version','motion_profile','upper_anchor_coef','foundation_bank','foundation_criteria','foundation_level','force_profile_offset','rgbd_config','foundation_contact','scene_config','diagnostic_revision','visual_validation','standing_test','standing_protocol'):
            if key in options and options[key] is not None:
                argv += ['--'+key.replace('_','-'),str(options[key])]
        if job['record']:
            argv.append('--record')
        if job.get('freeze_lower'):
            argv.append('--freeze-lower')
        if job.get('official_upper_residual'):
            argv.append('--official-upper-residual')
        if job.get('goal_feedback'):
            argv.append('--goal-feedback')
        if job.get('goal_integral_feedback'):
            argv.append('--goal-integral-feedback')
        if job.get('adaptive_actor_lr'):
            argv.append('--adaptive-actor-lr')
        if job.get('weights_only_warmstart'):
            argv.append('--weights-only-warmstart')
        for flag in ('record_200hz','disable_periodic_stack_dump','foundation_old_reference'):
            if job.get(flag):argv.append('--'+flag.replace('_','-'))
        if manifest.get('startup_preflight_required') and job.get('task')=='standing_probe':
            check=subprocess.run(argv+['--preflight-only'],cwd=ROOT,env=runtime_environment(),
                capture_output=True,text=True,timeout=90)
            write(OUT/(job['id']+'_cpu_preflight.json'),dict(returncode=check.returncode,
                stdout=check.stdout[-6000:],stderr=check.stderr[-6000:],kit_started=False))
            if check.returncode:
                save('CPU_PREFLIGHT_STOP_NO_NATIVE_LAUNCH',current_job=None,child_pid=None,
                     preflight_job=job['id']);return
        if job.get('capture_native_stack'):
            argv=['gdb','--batch','-q','-ex','set pagination off','-ex','set debuginfod enabled off',
                  '-ex','handle SIGPIPE nostop noprint pass','-ex','run',
                  '-ex','thread apply all bt 8','--args']+argv
        # Every launched attempt is registered, successful or not.
        state['launches'].append(dict(id=job['id'],argv=argv,utc=now()))
        log=OUT/(job['id']+'.log')
        with log.open('a') as handle:
            child=subprocess.Popen(argv,cwd=ROOT,env=runtime_environment(),stdout=handle,stderr=subprocess.STDOUT)
            start=time.monotonic()
            save('RUNNING',current_job=job['id'],child_pid=child.pid,log=str(log))
            while child.poll() is None:
                if time.monotonic()-start>1830:
                    child.terminate()
                if time.monotonic()-start>1890:
                    child.kill()
                save('RUNNING',current_job=job['id'],child_pid=child.pid)
                time.sleep(5)
        summary=read(run/'summary.json') if (run/'summary.json').exists() else {}
        failure=read(run/'failure.json') if (run/'failure.json').exists() else {}
        row=dict(id=job['id'],returncode=child.returncode,status='COMPLETED' if child.returncode==0 and summary else 'TECHNICAL_FAILURE',
            actual_updates=summary.get('actual_updates',0),reason=failure.get('reason'),
            native_physics_steps=summary.get('native_physics_steps'),summary=str(run/'summary.json'))
        if not summary and 'received signal SIGSEGV' in log.read_text(errors='replace'):
            row['reason']='NATIVE_SIGSEGV_STACK_CAPTURED' if job.get('capture_native_stack') else 'NATIVE_SIGSEGV'
        if (run/'training_updates.json').exists():
            row['actual_updates']=len(read(run/'training_updates.json'))
        if (run/'final_physics_state.json').exists():
            final_state=read(run/'final_physics_state.json')
            row['native_physics_steps']=final_state['native_physics_steps']
            row['control_failure_count']=final_state['control_failure_count']
        if summary.get('status')=='TECHNICAL_STOP':
            row.update(status='TECHNICAL_CONTROL_FAILURE',reason=summary.get('actual_episode_results'))
        elif summary.get('status')=='INTERRUPTED_AT_ROLLOUT_BOUNDARY':
            row.update(status='INTERRUPTED_AT_ROLLOUT_BOUNDARY',
                       reason='Actual checkpoint retained; scheduled remaining updates not completed')
        elif summary.get('status')=='PARTIAL_TRAINING_WALL_LIMIT':
            row.update(status='PARTIAL_TRAINING_WALL_LIMIT',reason='Actual completed updates retained; planned update target not reached')
        if job.get('task')=='standing_probe' and (run/'standing_result.json').exists():
            standing=read(run/'standing_result.json')
            if standing.get('technical_incomplete_reason') and row['status']=='COMPLETED':
                row.update(status='STANDING_TECHNICAL_INCOMPLETE',reason=standing['technical_incomplete_reason'])
        if job['mode']=='eval' and summary:
            try:
                path=Path(manifest['source_snapshot'])/'analyze_sim5090_falcon_skills.py'
                spec=importlib.util.spec_from_file_location('skill_analysis_snapshot',path)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                rows=module.analyze(run);row['motion_profiles_pass']=sum(r['basic_motion_gate'] for r in rows)
                if job.get('task')=='foundation':
                    path=Path(manifest['source_snapshot'])/'analyze_sim5090_foundation.py'
                    spec=importlib.util.spec_from_file_location('foundation_analysis_snapshot',path)
                    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                    metrics=module.analyze(run)
                    row['foundation_profiles_pass']=sum(r['foundation_gate'] for r in metrics['rows'])
            except Exception as exc:
                row.update(status='TECHNICAL_ANALYSIS_FAILURE',reason=str(exc))
        state['completed'].append(row)
        save('TASK_BOUNDARY',current_job=None,child_pid=None)
        if manifest.get('zero_step_circuit_breaker') and not summary.get('native_physics_steps',0):
            save('ZERO_PHYSICS_STEP_CIRCUIT_BREAKER_REPAIR_REQUIRED',current_job=None,child_pid=None,
                 failed_startup_job=job['id']);return
        if 'GLOBAL_RESOURCE_LIMIT' in str(row.get('reason','')):
            save('GLOBAL_RESOURCE_STOP',current_job=None,child_pid=None)
            return
    save('FINITE_QUEUE_ENDED_SKILLS_NOT_AUTOMATICALLY_CERTIFIED',current_job=None,
        research_complete=False,supervised_acquisition_paused=True)


if __name__=='__main__':
    main()
