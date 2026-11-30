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


def report(state):
    p=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
    p.mkdir(exist_ok=True)
    done=state.get('completed',[])
    content=['# FALCON 技能阶段自动执行状态','',f'更新时间：{now()}',
        f'状态：{state["status"]}；当前任务：{state.get("current_job")}',
        '', '该队列不启动监督数据采集，不训练通行性模型，也不改写冻结 FALCON。', '',
        '| 任务 | 实际状态 | PPO 更新 | 失败原因 |','|---|---|---:|---|']
    content += [f'| {r["id"]} | {r["status"]} | {r.get("actual_updates",0)} | {r.get("reason","")} |' for r in done]
    content += ['', '普通帘幕左右通过必须有实际全身碰撞几何与原始覆盖范围证据；空场 reward 不构成通过证明。',
        '完整 checkpoint、剩余任务和日志保存在 outputs/.../sim5090_skills_v1；旧 Natural V5 队列仍暂停。','']
    (p/'LIVE_STATUS_ZH.md').write_text('\n'.join(content))
    comparisons=[]
    for record in done:
        metric_path=OUT/'queue'/record['id']/'capability_metrics.json'
        if not metric_path.exists():
            continue
        for row in read(metric_path)['rows']:
            comparisons.append(dict(job=record['id'],**row))
    if comparisons:
        write_comparison_csv(p/'BASELINE_VS_ADAPTATION.csv',comparisons)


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
        state.update(status=status,pid=os.getpid(),heartbeat_utc=now(),**extra)
        state['remaining_jobs']=[j['id'] for j in manifest['jobs'] if j['id'] not in {r['id'] for r in state['completed']}]
        write(statepath,state);report(state)
    for job in manifest['jobs']:
        if job['id'] in {r['id'] for r in state['completed']}:
            continue
        if STOP:
            save('PAUSED_AT_JOB_BOUNDARY',current_job=None);return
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
        for key in ('num_envs','height','episode_s','perturbation_n','seed','checkpoint','updates','rollout','task','side','swept_width_m','robot_mass_scale','solver_position_iterations','solver_velocity_iterations','sim_velocity_scale','physics_dt','command_speed_scale','cloth_stand_off_m','initial_pose','arm_task','hand_speed_penalty','normal_hand_speed_penalty','velocity_tracking_weight','velocity_tracking_scale','upper_target_rate','upper_tracking_weight','upper_residual_bound','upper_exploration_std','actor_learning_rate','cloth_reward_version','motion_profile','upper_anchor_coef'):
            if key in options:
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
        if job['mode']=='eval' and summary:
            try:
                path=Path(manifest['source_snapshot'])/'analyze_sim5090_falcon_skills.py'
                spec=importlib.util.spec_from_file_location('skill_analysis_snapshot',path)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                rows=module.analyze(run);row['motion_profiles_pass']=sum(r['basic_motion_gate'] for r in rows)
            except Exception as exc:
                row.update(status='TECHNICAL_ANALYSIS_FAILURE',reason=str(exc))
        state['completed'].append(row)
        save('TASK_BOUNDARY',current_job=None,child_pid=None)
        if 'GLOBAL_RESOURCE_LIMIT' in str(row.get('reason','')):
            save('GLOBAL_RESOURCE_STOP',current_job=None,child_pid=None)
            return
    save('FINITE_QUEUE_ENDED_SKILLS_NOT_AUTOMATICALLY_CERTIFIED',current_job=None,
        research_complete=False,supervised_acquisition_paused=True)


if __name__=='__main__':
    main()
