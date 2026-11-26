"""Validate the forward visible stance, then run the unchanged scene scope.

The GDB-confirmed diagnostic crash is repaired in a separate worker/runner copy.
Old failed trials and allocations remain intact. Local scene failures stay
isolated; resource failures stop the whole serial campaign.
"""
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import shlex
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_v3_queue import runtime_environment

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_v3'
FOLDER = OUT / 'continuations/v4_12_validated_parameter_repair'
CONTROL = 'v4_12_forward_stance_controls_speed006_ik015'
COVERAGE = 'v4_12_forward_stance_remaining42'


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    lock=(FOLDER/'orchestration.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    primary=read(OUT/'queues/v4_2_budget24_representatives/state.json')
    prior=OUT/'continuations/v4_2_natural_remaining_static_and_cloth49/budget_registration_v1.json'
    original=read(prior);scenes=original['scenes']
    if len(scenes)!=42 or sha(ROOT/'research/round4070_comprehensive_traversability/BIMANUAL_V1_SCENE_MATRIX.csv')!=original['matrix_sha256']:
        raise ValueError('Original scene scope changed')
    parameters=dict(primary['execution_parameters'],continuous_speed_mps=.06,ik_joint_speed_limit_rps=.15,approach_standoff_m=.30)
    def command(queue,selected):
        values=[sys.executable,'-u',str(HERE/'run_sim5090_natural_queue.py'),'--queue-name',queue,
            '--scenes',*selected,'--seeds','1','--max-jobs',str(len(selected))]
        for key,value in parameters.items():
            if value is None or value is False:continue
            values.append('--'+key.replace('_','-'))
            if value is not True:values.append(str(value))
        return values+['--timeout-s','1100','--capture-v4-video','--video-wall-limit-s','900']
    controls=command(CONTROL,['BI_A03_EMPTY_CONTROL','BI_A01_BASIC_CLOTH'])
    coverage=command(COVERAGE,scenes)
    paths=[Path(__file__),HERE/'run_sim5090_natural_queue.py',HERE/'sim5090_g1_continuous_no_asyncdump.py',HERE/'sim5090_wall_capture.py',HERE/'run_sim5090_extended_followups.py',HERE/'sim5090_natural_candidate_extended.py',HERE/'audit_sim5090_natural_candidate_extended.py']
    registration=dict(schema='SIM5090_FORWARD_VISIBLE_STANCE_INCREMENT_V1',
        owner_authorization=primary['owner_authorization'],maximum_new_physics_launches=48,maximum_recorded_physics_steps=2710400,
        net_additional_physics_launches=4,net_additional_recorded_physics_steps=70400,
        transferred_unspent_increment=dict(path=str(prior.relative_to(ROOT)),sha256=sha(prior),launches=42,steps=2520000),
        per_launch_physics_wall_s=900,per_launch_video_wall_s=900,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
        original_matrix_sha256=original['matrix_sha256'],original_scene_scope=scenes,
        legacy_ledgers_reset=False, superseded_unspent_repair=str((OUT/'continuations/v4_9_forward_stance_repair/budget_registration_v1.json').relative_to(ROOT)), superseded_repair_actual_physics_launches=0, superseded_repair_preflight_requests=44, transferred_controls=2, new_independent_control_candidates=4, stance_handoff_sha256=sha(OUT/'continuations/v4_9_forward_stance_handoff/handoff_v1.json'), actual_gdb_log_sha256='788b673cb21012709bcc7631450a49adcaada54758fe6043ce33a6c7a4bdd91b',
        control_command=shlex.join(controls),coverage_command=shlex.join(coverage),
        exact_resume_command=shlex.join([sys.executable,str(Path(__file__).resolve())]),
        technical_revision='Same repaired physics worker. Use allowed 0.30 m stance (0.05 m forward), 0.06 m/s base and 0.15 rad/s IK reference. Verify real contact; startup configuration failures stop the executor before the 42-scene batch. Physical caps unchanged.',
        local_failure_scope='Keep raw and UNKNOWN; other independently protected scenes continue. No diagnostic is a formal label.')
    budget=FOLDER/'budget_registration_v1.json'
    if budget.exists() and read(budget)!=registration:raise ValueError('Runtime repair increment changed')
    if not budget.exists():write(budget,registration)
    def checkpoint(status,**details):
        write(FOLDER/'state.json',dict(schema='SIM5090_RUNTIME_REPAIR_STATE_V1',status=status,
            time_utc=datetime.now(timezone.utc).isoformat(),budget_sha256=sha(budget),
            exact_resume_command=registration['exact_resume_command'],research_complete=False,**details))
        print('RUNTIME_REPAIR',status,details,flush=True)
    predecessor=OUT/'continuations/v4_7_arms_held_outcomes/state.json'
    checkpoint('WAITING_FOR_ACTUAL_INDEPENDENT_BRANCHES')
    while True:
        state=read(predecessor) if predecessor.exists() else {'status':'WAITING_FOR_ACTUAL_HELD_OUTCOMES'}
        if state['status']=='GLOBAL_RESOURCE_STOP':checkpoint('GLOBAL_RESOURCE_STOP');return
        if state['status']=='ARMS_HELD_BATCH_FINISHED_RESEARCH_NOT_COMPLETE':break
        if any(sha(ROOT/name)!=digest for name,digest in registration['source_sha256'].items()):checkpoint('SOURCE_CHANGED');return
        time.sleep(10)
    for old_queue in ('v4_2_natural_remaining_static_and_cloth49','v4_3_recovered_control_remaining42','v4_5_no_asyncdump_remaining42'):
        old=OUT/'queues'/old_queue/'state.json'
        if old.exists() and read(old).get('completed'):raise ValueError('Old scene allocation was spent; reconcile instead of duplicate')
    for stage,queue,argv in [('ACTUAL_REPAIRED_CONTROLS',CONTROL,controls),('ACTUAL_REMAINING_SCENES',COVERAGE,coverage)]:
        checkpoint(stage,queue=queue,command=shlex.join(argv))
        with (FOLDER/(stage.lower()+'.log')).open('a') as log:
            result=subprocess.run(argv,cwd=ROOT,env=runtime_environment(),stdout=log,stderr=subprocess.STDOUT)
        path=OUT/'queues'/queue/'state.json';state=read(path) if path.exists() else {}
        checkpoint(stage+'_RETURNED',queue=queue,actual_return_code=result.returncode,actual_status=state.get('status'),
            actual_attempts=len(state.get('completed',[])))
        if any(row.get('hard_stop')=='GLOBAL_RESOURCE_LIMIT' for row in state.get('completed',[])):
            checkpoint('GLOBAL_RESOURCE_STOP');return
        if result.returncode or state.get('status')!='QUEUE_COMPLETE':
            checkpoint('EXECUTOR_FAILURE_CHECKPOINT_RETAINED',queue=queue);return
        startup_failures=[row for row in state.get('completed',[]) if not (ROOT/row['raw_path']/'run_config.json').exists()]
        if startup_failures:
            checkpoint('EXECUTOR_CONFIGURATION_FAILURE',queue=queue,pre_isaac_failures=len(startup_failures));return
        if stage=='ACTUAL_REPAIRED_CONTROLS':
            cloth_row=next(row for row in state['completed'] if row['run_id'].startswith('BI_A01_BASIC_CLOTH_s'))
            cloth_summary=read(ROOT/cloth_row['raw_path']/'summary.json')
            if not cloth_summary.get('hard_stop') and not any(cloth_summary.get('cloth_interaction_candidate_samples_each_hand',[0,0])):
                checkpoint('NO_CONTACT_ACTION_REPAIR_REQUIRED',queue=queue);return
            for scene in ('BI_A03_EMPTY_CONTROL','BI_A01_BASIC_CLOTH'):
                child_name='v4_12_held_control_'+scene.lower()
                candidate_command=[sys.executable,'-u',str(HERE/'run_sim5090_extended_followups.py'),
                    '--source-queue',CONTROL,'--queue-name',child_name,'--scenes',scene,'--max-new-launches','2']
                checkpoint('ACTUAL_CONTROL_LEFT_RIGHT_OUTCOMES',scene=scene,queue=child_name,command=shlex.join(candidate_command))
                with (FOLDER/(scene+'.candidate.log')).open('a') as log:
                    child_code=subprocess.run(candidate_command,cwd=ROOT,env=runtime_environment(),stdout=log,stderr=subprocess.STDOUT).returncode
                child_path=OUT/'continuations'/child_name/'state.json'
                child=read(child_path) if child_path.exists() else {}
                if child.get('status')=='GLOBAL_RESOURCE_STOP':checkpoint('GLOBAL_RESOURCE_STOP');return
                checkpoint('CONTROL_CANDIDATE_RETURNED',scene=scene,actual_return_code=child_code,actual_candidate_attempts=len(child.get('completed',[])))
        subprocess.run([sys.executable,str(HERE/'checkpoint_sim5090_v3_progress.py')],cwd=ROOT,env=runtime_environment(),check=True)
    checkpoint('DIAGNOSTIC_BATCH_FINISHED_SUPERVISION_AND_TRAINING_NOT_COMPLETE')


if __name__=='__main__':main()
