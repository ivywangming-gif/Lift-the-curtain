"""Independent targeted-gait baseline/pilot/evaluation; no legacy queue replay."""
import argparse,fcntl,json,os,signal,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_v1 import ROOT,read,write,sha
from run_sim5090_ordinary_skills_queue import OUT,HERE,runtime_environment,resources,source_files

CP=OUT/'NORMAL_GAIT_TRAINING_CHECKPOINT.json'


def stamp():return datetime.now(timezone.utc).isoformat()


def register():
    manifest_path=OUT/'normal_gait_adaptation_v1.json'
    if manifest_path.exists():return manifest_path
    config=OUT/'normal_gait_curriculum_v1.json'
    write(config,dict(schema='FALCON_TARGETED_NORMAL_GAIT_V1',free_speed_mps=.25,near_speed_mps=.16,
        direction_body_xy=[1.,0.],evaluation_virtual_plane_from_initial_root_m=1.9,
        native_library=str(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'),
        purpose='Original two-actor PPO for start/stop and hand surface motion during nearfield advance; no cloth labels',
        near_speed_status='Targeted newly learned command, not original nonzero sampling support',
        reward='Velocity tracking, original40cm FK reference, native hand surface excess, stable stopped position, rotation. Actor has no reward truth.',
        training_motor_ground_contact_guards='Unchanged; empty-scene virtual-plane .20/.50 speed assay reserved for deterministic evaluation'))
    snapshot=OUT/'normal_gait_sources_v1';snapshot.mkdir()
    files=source_files()+[Path(__file__)];sources={}
    for f in files:
        rel=f.relative_to(ROOT);target=snapshot/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(f.read_bytes());sources[str(rel)]=sha(f)
    base=['--task','normal_gait','--normal-gait-config',str(config),'--foundation-bank',str(OUT/'foundation_reference_bank_v2.json'),
        '--foundation-criteria',str(OUT/'foundation_acceptance_v2.json'),'--foundation-level','0','--height','.75','--fixed-height',
        '--episode-s','31','--initial-pose',str(OUT/'standing_native_tip_initial_v65.json'),'--official-upper-residual',
        '--upper-target-rate','.15','--upper-residual-bound','.12','--solver-position-iterations','32','--solver-velocity-iterations','8',
        '--sim-velocity-scale','.9','--physics-dt','.005','--record-200hz','--disable-periodic-stack-dump',
        '--velocity-tracking-weight','4','--velocity-tracking-scale','.0025','--upper-tracking-weight','.5',
        '--hand-speed-penalty','0','--normal-hand-speed-penalty','0','--wall-limit-s','1800']
    pilot=OUT/'normal_gait_queue/gait_v1_original_pilot8'
    jobs=[dict(id='gait_v1_original_baseline_s7360',args=['--mode','eval','--num-envs','1','--seed','7360','--record']),
        dict(id=pilot.name,args=['--mode','train','--num-envs','8','--seed','7361','--updates','8','--rollout','256',
            '--actor-learning-rate','.000005','--adaptive-actor-lr','--upper-exploration-std','.015'],updates=8),
        dict(id='gait_v1_pilot8_evaluation_s7360',args=['--mode','eval','--num-envs','1','--seed','7360',
            '--checkpoint',str(pilot/'checkpoint_000008.pt'),'--record'],requires_checkpoint=str(pilot/'checkpoint_000008.pt')),
        dict(id='gait_v1_pilot8_mass097_s7362',args=['--mode','eval','--num-envs','1','--seed','7362','--robot-mass-scale','.97',
            '--checkpoint',str(pilot/'checkpoint_000008.pt'),'--record'],requires_checkpoint=str(pilot/'checkpoint_000008.pt'))]
    ledger=read(OUT/'budget_ledger.json');last=ledger['events'][-1]
    event=dict(version=last['version']+1,utc=stamp(),queue_family='targeted_normal_gait',
        additional_native_invocations=len(jobs),new_total_native_invocations=last['new_total_native_invocations']+len(jobs),
        additional_training_updates=0,new_total_training_updates=last['new_total_training_updates'],
        used_training_updates_before_increment=sum(len(read(p)) for p in OUT.rglob('training_updates.json')),
        used_native_invocations_before_increment=last['used_native_invocations_before_increment'],
        reserved_targeted_updates=8,maximum_pilot_transitions=8*256*8,
        authorization='Owner2026-12-01 explicitly authorizes targeted PPO when correct original interface still fails. Preserve original ONNX and quarantine checkpoint192.',
        reason='V17 .18 and V20 verified40cm reference both fail native near-plane surface speed even in empty scene. One original-actor warmstart8-update parallel pilot plus paired/held-out actual evaluation. No automatic further PPO, no traversability model or cloth labels.')
    assert event['used_training_updates_before_increment']+8<=last['new_total_training_updates']
    ledger['events'].append(event);write(OUT/'budget_ledger.json',ledger)
    write(manifest_path,dict(schema='NORMAL_GAIT_ADAPTATION_V1',utc=stamp(),sources=sources,source_snapshot=str(snapshot),
        inputs={str(p):sha(p) for p in (config,OUT/'foundation_reference_bank_v2.json',OUT/'standing_native_tip_initial_v65.json')},
        frozen_onnx_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),base_args=base,jobs=jobs,budget_event=event))
    return manifest_path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');a=p.parse_args()
    if a.register:print(register());return
    paths=list(OUT.glob('normal_gait_adaptation_v*.json'))
    manifest_path=max(paths,key=lambda p:int(p.stem.rsplit('v',1)[1]));m=read(manifest_path)
    lock=(OUT/'normal_gait_training.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    s=read(CP) if CP.exists() else dict(schema='NORMAL_GAIT_EXECUTION_V1',completed=[],launches=[])
    stopped=False
    def stop(sig,frame):
        nonlocal stopped
        stopped=True
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    def save(status,**extra):
        s.update(status=status,pid=os.getpid(),heartbeat_utc=stamp(),research_complete=False,**extra);write(CP,s)
    for job in m['jobs']:
        if any(x['id']==job['id'] for x in s['completed']):continue
        if stopped:save('PAUSED_AT_TASK_BOUNDARY',current_job=None);return
        run=OUT/'normal_gait_queue'/job['id']
        if run.exists():save('EXISTING_RUN_ISOLATED_NO_REPLAY',current_job=job['id']);return
        if job.get('requires_checkpoint') and not Path(job['requires_checkpoint']).exists():
            s['completed'].append(dict(id=job['id'],status='MISSING_REAL_PILOT_CHECKPOINT',actual_updates=0));continue
        # One GPU physics job, serial with RGBD/cloth experiments.
        while True:
            if stopped:save('PAUSED_WAITING_FOR_KIT',current_job=None);return
            try:
                with (OUT.parent/'sim5090_v3/campaign.lock').open('a+') as handle:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:save('WAITING_FOR_ACTUAL_PHYSICS_BOUNDARY',current_job=job['id']);time.sleep(5)
        assert all(sha(ROOT/f)==v for f,v in m['sources'].items()),'Execution source changed'
        assert all(sha(f)==v for f,v in m['inputs'].items()),'Curriculum input changed'
        assert sha(ROOT/'external_inputs/falcon/g1_29dof.onnx')==m['frozen_onnx_sha256']
        command=[sys.executable,'-u',str(HERE/'sim5090_falcon_skills.py'),'--run-root',str(run)]+m['base_args']+job['args']
        pre=subprocess.run(command+['--preflight-only'],cwd=ROOT,env=runtime_environment(),capture_output=True,text=True,timeout=90)
        write(OUT/'normal_gait_preflight'/(job['id']+'.json'),dict(returncode=pre.returncode,stdout=pre.stdout,stderr=pre.stderr))
        if pre.returncode:save('PREFLIGHT_TECHNICAL_STOP',current_job=job['id']);return
        resources();log=OUT/'normal_gait_logs'/(job['id']+'.log');log.parent.mkdir(exist_ok=True)
        with log.open('x') as h:
            child=subprocess.Popen(command,cwd=ROOT,env=runtime_environment(),stdout=h,stderr=subprocess.STDOUT,start_new_session=True)
            launch=dict(id=job['id'],pid=child.pid,utc=stamp(),argv=command,log=str(log));s['launches'].append(launch)
            start=time.monotonic();termination=None
            while child.poll() is None:
                try:r=resources(child.pid)
                except Exception as exc:r=dict(error=str(exc));termination=termination or time.monotonic()
                if stopped or time.monotonic()-start>1830:termination=termination or time.monotonic()
                if termination:
                    try:os.killpg(child.pid,signal.SIGKILL if time.monotonic()-termination>15 else signal.SIGTERM)
                    except ProcessLookupError:pass
                progress=read(run/'state.json') if (run/'state.json').exists() else {}
                save('RUNNING_REAL_GAIT_TRAINING' if job.get('updates') else 'RUNNING_INDEPENDENT_GAIT_EVALUATION',
                    current_job=job['id'],worker_pid=child.pid,resources=r,actual_progress=progress)
                time.sleep(5)
        summary=read(run/'summary.json') if (run/'summary.json').exists() else {}
        row=dict(id=job['id'],returncode=child.wait(),summary=summary,utc=stamp(),
            raw_result_sha256=sha(run/'summary.json') if summary else None)
        s['completed'].append(row);save('TASK_BOUNDARY',current_job=None,worker_pid=None)
        if not summary or summary.get('native_physics_steps',0)==0 or (job.get('updates') and row['returncode']):
            save('SPECIFIC_TECHNICAL_STOP_NO_RETRY',current_job=None);return
    save('PILOT_AND_EVALUATIONS_ENDED_REVIEW_ACTUAL_CAPABILITY',current_job=None,worker_pid=None)

if __name__=='__main__':main()
