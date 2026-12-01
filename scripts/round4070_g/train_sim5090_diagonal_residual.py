"""Real native episode -> audited task reward -> contextual PPO -> evaluation.

All physics uses the existing serialized rolling queue and its native guards.
Model sees a legal mirrored contact context; cloth truth is reward only.
One PPO transition is a complete bounded contact/passage trajectory, not an
invented count of native steps. Frozen FALCON remains bitwise unchanged.
"""
import argparse,copy,fcntl,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read,write,sha,now,register,queue_lock,resources,versions
from sim5090_diagonal_residual_model import TaskResidual,ACTION_BOUNDS,ACTION_NAMES
from prepare_sim5090_diagonal import job

HERE=ROOT/'scripts/round4070_g'
WORK=OUT/'diagonal_task_reference_ppo_v49'
LEGACY_WORK=OUT/'diagonal_task_reference_ppo_v48'

def wait_boundary(timeout=18000,expected_ids=None):
    started=time.monotonic()
    while True:
        s=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
        if s['status']in ('GLOBAL_RESOURCE_STOP','ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):raise RuntimeError('ACTUAL_QUEUE_FAULT:'+s['status'])
        video=subprocess.run(['systemctl','--user','is-active','sim5090-diagonal-videos.service'],capture_output=True,text=True).stdout.strip()
        expected_complete=expected_ids is None or set(expected_ids)<={r['id']for r in s.get('completed',[])}
        if expected_complete and not s.get('current_job')and not s.get('remaining_jobs')and video not in ('active','activating','deactivating'):return s
        if time.monotonic()-started>timeout:raise RuntimeError('ACTUAL_QUEUE_BOUNDARY_TIMEOUT')
        time.sleep(10)

def checkpoint(model,optimizer,update,budget,history):
    path=WORK/f'checkpoint_{update:04d}.pt';tmp=path.with_suffix('.tmp')
    torch.save(dict(schema='SIM5090_DIAGONAL_TASK_REFERENCE_PPO_V48',model=model.state_dict(),optimizer=optimizer.state_dict(),update=update,history=history,action_names=ACTION_NAMES,physical_delta_bounds=ACTION_BOUNDS,context_dim=31,model_role='Shared mirrored episodic task-reference PPO; frozen original whole-body actor',frozen_onnx_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),original_optimizer_restored=False,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),budget=budget),tmp);tmp.replace(path);return path

def evaluate_reward(run):
    derived=WORK/'audits';derived.mkdir(exist_ok=True);audit=derived/(run.name+'.json')
    if not audit.exists():
        with audit.with_suffix('.log').open('w')as log:subprocess.run([sys.executable,str(HERE/'audit_sim5090_diagonal.py'),'--run',str(run),'--output',str(audit)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    m=read(audit);raw=read(run/'ordinary_skill_result.json');n=m['measures'].get('nudge',{});a=m['measures'].get('body_advance',{});decomp=m['native_result_decomposition']
    native=derived/(run.name+'_native_release.json')
    if not native.exists():
        with native.with_suffix('.log').open('w')as log:subprocess.run([sys.executable,str(HERE/'audit_sim5090_nudge_interaction.py'),'--run',str(run),'--output',str(native)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    release=read(native);cross=bool(raw.get('full_body_passage_records'));clean=bool(raw['phase']=='complete'and not raw.get('failures')and not raw.get('physical_error'));separated=bool(release['terminal_half_second_separated']and release['terminal_half_second_all_body_past'])
    feedback=raw.get('feedback_v34',{});gap=feedback.get('minimum_refined_wall_clearance_m')
    if gap is None:gap=feedback.get('min_wall_aabb_clearance_m')
    error=raw.get('physical_error')or raw.get('technical_error')or next((f.get('technical_failure')for f in raw.get('failures',[])if f.get('technical_failure')),None)
    # No reward for deformation amplitude or hand motion. Actual conservative
    # opening, all-body result, release and wall margin are distinct terms.
    terms=dict(nudge_opening=4*max(0,m['nudge_max_clear_gain_fraction']),maintained_space=2*a.get('mean_clear_fraction',0),all_body_pass=1.5*cross,complete_release=3*(clean and separated and cross),wall_clearance=.5*min(max(gap or 0,0)/.20,1),fault=-3*bool(error),cloth_recoil_after_separation=0.)
    # Preserve a cloth failure, but do not label a separated robot entangled.
    if error=='CLOTH_ATTACHMENT_STRETCH_OR_SPEED'and separated:
        terms['fault']=-1.;terms['cloth_recoil_after_separation']=.25
    penetration_status=m['cloth_body_penetration']['status']
    if penetration_status!='DISCRETE_10HZ_5MM_CLEAR':
        terms['nudge_opening']=0.;terms['maintained_space']=0.;terms['all_body_pass']=0.;terms['complete_release']=0.;terms['invalid_or_unverified_physics']=-3.
        error=error or 'CLOTH_BODY_'+penetration_status
    reward=float(sum(terms.values()));return dict(episode=run.name,reward=reward,reward_terms=terms,actual_cloth_opening=m['nudge_max_clear_gain_fraction'],all_body_crossed=cross,terminal_triangle_separated=separated,program_clean=clean,complete_release_eligible=bool(clean and separated and cross),reward_protocol='V49_REQUIRE_EXISTING_FULL_BODY_PASSAGE_CERTIFICATE',error=error,cloth_body_penetration_status=penetration_status,native_physics_steps=raw['native_steps'],wall_gap_m=gap,audit_path=str(audit),native_release_audit=str(native),raw_result_sha256=sha(run/'ordinary_skill_result.json'))

def execute_batch(path,batch,deterministic=False):
    jobs=[]
    # Real construction width changes; seeds are not called independent physics.
    conditions=[('right',1.4),('left',1.4),('right',1.55),('left',1.55)]if not deterministic else [('right',1.45),('left',1.45)]
    cases=[(side,width,False,7380+batch*4+k)for k,(side,width)in enumerate(conditions)]
    if deterministic:cases += [(side,width,True,7380+batch*4+k)for k,(side,width)in enumerate(conditions)]
    prefix='v48'if batch==1 and not deterministic else'v49'
    def tag(side,width,baseline,seed):return f'{prefix}_ppo_b{batch:02d}_{"eval_base"if baseline else"eval"if deterministic else"train"}_{side}_w{round(width*100):03d}_s{seed}'
    ids=['ordinary_'+tag(*case)for case in cases]
    existing={j['id']:j for j in read(versions()[-1])['jobs']}
    if set(ids)&set(existing):
        if not set(ids)<=set(existing):raise RuntimeError('PARTIAL_PPO_BATCH_REGISTRATION_REQUIRES_AUDIT')
        for id,(_,_,baseline,_)in zip(ids,cases):
            spec=read(existing[id]['standing_protocol']).get('diagonal_task_residual_v48')
            if (baseline and spec)or(not baseline and(not spec or spec['sha256']!=sha(path))):raise RuntimeError('RECOVERY_BATCH_POLICY_HASH_MISMATCH')
        disposed={r['id']for r in read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']}
        if not set(ids)<=disposed:subprocess.run(['systemctl','--user','start','sim5090-ordinary-rolling.service'],check=True)
        wait_boundary(expected_ids=ids)
        records=[]
        for id,(_,_,baseline,_)in zip(ids,cases):
            run=OUT/'ordinary_skills_queue'/id;record=evaluate_reward(run);action=run/'task_residual_action.json'
            record['controller_role']='FROZEN_V47_REFERENCE'if baseline else'TASK_REFERENCE_PPO'
            if action.exists():record['action']=read(action)
            elif baseline:record['not_a_PPO_transition']='Intentional frozen reference evaluation'
            else:record['excluded_from_PPO']='Failed before legal context/action'
            records.append(record)
        return records
    for side,width,baseline,seed in cases:
        j=job(tag(side,width,baseline,seed),side,width,'diagonal',seed=seed);p=read(j['standing_protocol']);p.update(protocol_revision='V49_SHARED_BOUNDED_TASK_REFERENCE_PPO_CERTIFIED_RELEASE',evaluation_reference='FROZEN_V47_ZERO_TASK_RESIDUAL'if baseline else'TASK_REFERENCE_PPO',owner_authorization='2026-12-02 owner explicitly authorizes targeted curtain-contact PPO if one revised IK skill cannot improve real opening; frozen FALCON plus bounded task-reference residual, same native guards')
        if not baseline:p['diagonal_task_residual_v48']=dict(checkpoint=str(path),sha256=sha(path),sample_seed=seed,deterministic=deterministic)
        write(j['standing_protocol'],p);jobs.append(j)
    ids=[j['id']for j in jobs];register(jobs,'Implemented V49 corrected-reward real task-reference PPO '+('independent-width deterministic evaluation'if deterministic else'contact trajectory rollouts')+'; owner-authorized, native guards/material unchanged, no PPO change to FALCON.',rolling=True)
    subprocess.run(['systemctl','--user','start','sim5090-ordinary-rolling.service'],check=True)
    wait_boundary(expected_ids=ids)
    records=[]
    for id,(_,_,baseline,_)in zip(ids,cases):
        run=OUT/'ordinary_skills_queue'/id
        if not(run/'ordinary_skill_result.json').exists():raise RuntimeError('REAL_NATIVE_TASK_MISSING:'+id)
        record=evaluate_reward(run);action=run/'task_residual_action.json'
        record['controller_role']='FROZEN_V47_REFERENCE'if baseline else'TASK_REFERENCE_PPO'
        if action.exists():record['action']=read(action)
        elif baseline:record['not_a_PPO_transition']='Intentional frozen reference evaluation'
        else:record['excluded_from_PPO']='Failed before legal contact-context/action; no synthetic transition'
        records.append(record)
    return records

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--updates',type=int,default=4);ap.add_argument('--resume',action='store_true');ap.add_argument('--repair-reason');args=ap.parse_args()
    WORK.mkdir(exist_ok=True);lock=(WORK/'trainer.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2);torch.manual_seed(509048);np.random.seed(509048)
    model=TaskResidual();optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);history=[];start=0
    # Restore real progress before publishing a recovery wait state.
    if args.resume and (WORK/'LATEST.json').exists():
        latest=read(WORK/'LATEST.json')
        if sha(Path(latest['checkpoint']))!=latest['sha256']:raise RuntimeError('RECOVERY_CHECKPOINT_SHA256_MISMATCH')
        restored=torch.load(latest['checkpoint'],map_location='cpu',weights_only=False);model.load_state_dict(restored['model']);optimizer.load_state_dict(restored['optimizer']);history=restored['history'];start=restored['update'];torch.set_rng_state(restored['torch_rng']);np.random.set_state(restored['numpy_rng'])
    statepath=WORK/'TRAINING_STATE.json'
    def save(status,**kw):write(statepath,dict(schema='SIM5090_TASK_REFERENCE_PPO_STATE_V49',status=status,utc=now(),PID=__import__('os').getpid(),actual_updates=sum(not v['step_rejected']for v in history),completed_update_attempts=len(history),actual_high_level_transitions=sum(v.get('usable_transitions',0)for v in history),actual_native_steps=sum(sum(r['native_physics_steps']for r in v['rollouts'])for v in history),history=history,research_complete=False,**kw))
    if args.resume and statepath.exists():
        prior=read(statepath)
        if prior.get('status')=='SPECIFIC_TECHNICAL_OR_PHYSICAL_STOP':write(WORK/('failure_preserved_'+prior['utc'].replace(':','-')+'.json'),prior)
    save('WAITING_FOR_EXISTING_REAL_TASK_BOUNDARY')
    wait_boundary();resources()
    source=OUT/'ordinary_skills_queue/ordinary_v47_knee_control_right_diagonal_s7370/ordinary_skill_result.json'
    if not source.exists():raise RuntimeError('REVISED_IK_NOT_ACTUALLY_RUN')
    if 'from sim5090_diagonal_residual_model import select'not in (HERE/'sim5090_diagonal_sweep.py').read_text():
        save('SPECIFIC_TECHNICAL_OR_PHYSICAL_STOP',reason='TASK_REFERENCE_WORKER_HOOK_NOT_INSTALLED');raise RuntimeError('TASK_REFERENCE_WORKER_HOOK_NOT_INSTALLED')
    budget=dict(id='diagonal_task_reference_ppo_v49_reward_repair',legacy_quarantined_checkpoint=str(LEGACY_WORK/'checkpoint_0001.pt'),reuse_on_policy_bootstrap_trajectories=True,reassigned_unused_v48_updates=3,incremental_corrective_update_grant=1,max_ppo_updates=args.updates,max_training_episodes=args.updates*4,max_deterministic_evaluation_episodes=4,evaluation_scope='Two learned + two frozen zero-task-residual references, matched1.45m geometry/side/initial snapshot/seed',one_policy_transition_per_full_contact_trajectory=True,parallel_Kit_environments=1,reason='Native cloth validated in isolated single scene; use single serialized environment, no unverified deformable multi-env reset',frozen_FALCON=True)
    manifests=sorted(WORK.glob('TRAINING_MANIFEST*.json'),key=lambda p:0 if p.stem=='TRAINING_MANIFEST'else int(p.stem.rsplit('_v',1)[1]))
    manifest_path=manifests[-1]if manifests else WORK/'TRAINING_MANIFEST.json'
    source_names=['train_sim5090_diagonal_residual.py','sim5090_diagonal_residual_model.py','sim5090_diagonal_sweep.py','prepare_sim5090_diagonal.py','audit_sim5090_diagonal.py','audit_sim5090_nudge_interaction.py','sim5090_opening_reward.py']
    source_hashes={name:sha(HERE/name)for name in source_names}
    if manifest_path.exists():
        if read(manifest_path)['source_sha256']!=source_hashes:
            previous=read(manifest_path);changed=[name for name in source_hashes if previous['source_sha256'].get(name)!=source_hashes[name]]
            if not args.repair_reason or changed!=['train_sim5090_diagonal_residual.py']:raise RuntimeError('TRAINING_SOURCE_CHANGED_VERSION_REQUIRED')
            revision=len(manifests)+1;revised=WORK/f'TRAINING_MANIFEST_v{revision}.json'
            write(revised,dict(previous,utc=now(),budget=budget,source_sha256=source_hashes,parent_manifest_sha256=sha(manifest_path),repair_reason=args.repair_reason,evaluation_scope_revision='Add paired frozen V47 references at the SAME1.45m geometry/seed; does not alter existing rollouts, action, reward or optimizer',registered_tasks_replayed=False))
            snapshots=WORK/f'source_snapshot_v{revision}';snapshots.mkdir(exist_ok=True)
            for name in source_names:(snapshots/name).write_bytes((HERE/name).read_bytes())
    else:
        write(manifest_path,dict(schema='SIM5090_TASK_REFERENCE_PPO_MANIFEST_V49',utc=now(),budget=budget,source_sha256=source_hashes,task_action_names=ACTION_NAMES,physical_delta_bounds=ACTION_BOUNDS,context_dim=31,reward='Native all-X cloth/body-corridor space, all-body crossing, complete separation ONLY with existing full-body passage certificate, wall margin; no hand-motion or deformation-amplitude reward',training_widths_m=[1.4,1.55],deterministic_diagnostic_evaluation_width_m=1.45,original_FALCON_optimizer_restored=False,initial_policy='Byte-identical V48 checkpoint0000; first four already-recorded on-policy trajectories are re-evaluated under V49 reward, not new physical episodes; quarantined V48 checkpoint0001 not loaded',not_a_large_scale_skill_training_claim=True))
        snapshots=WORK/'source_snapshot';snapshots.mkdir(exist_ok=True)
        for name in source_names:(snapshots/name).write_bytes((HERE/name).read_bytes())
    with queue_lock():
        ledger_path=OUT/'budget_ledger.json';ledger=read(ledger_path)
        if not any(e.get('event_id')==budget['id']for e in ledger['events']):
            last=ledger['events'][-1];event=copy.deepcopy(last);event.update(version=last['version']+1,event_id=budget['id'],utc=now(),additional_native_invocations=0,additional_training_updates=1,new_total_training_updates=last['new_total_training_updates']+1,queue_family='diagonal_task_reference_PPO',authorization='2026-12-02 owner section5, targeted curtain skill PPO after revised IK actual failure',reason='One corrective optimizer update granted; three unused V48 update slots reassigned, original used update and failed trajectories retained. Four V49 attempts including first on-policy re-evaluation; concrete new native calls registered separately. No old ledger reset',scope=budget);ledger['events'].append(event);write(ledger_path,ledger)
        if not any(e.get('event_id')=='diagonal_matched_baseline_evaluation_v49'for e in ledger['events']):
            event=copy.deepcopy(ledger['events'][-1]);event.update(version=event['version']+1,event_id='diagonal_matched_baseline_evaluation_v49',utc=now(),additional_native_invocations=0,additional_training_updates=0,scope=budget,reason='Add two frozen original-FALCON+V47-reference evaluations matched to the two learned-policy evaluations at1.45m. Native calls granted only by concrete future task registration. Original training budget/history preserved.');ledger['events'].append(event);write(ledger_path,ledger)
    initial=WORK/'checkpoint_0000.pt'
    if initial.exists():
        if not args.resume:raise RuntimeError('EXISTING_TRAINING_PRESERVED_USE_RESUME')
        latest=read(WORK/'LATEST.json');s=torch.load(latest['checkpoint'],map_location='cpu',weights_only=False);model.load_state_dict(s['model']);optimizer.load_state_dict(s['optimizer']);history=s['history'];start=s['update'];torch.set_rng_state(s['torch_rng']);np.random.set_state(s['numpy_rng'])
    else:
        path=checkpoint(model,optimizer,0,budget,history);write(WORK/'LATEST.json',dict(checkpoint=str(path),sha256=sha(path),update=0))
    early_stop=None
    try:
        for update in range(start+1,args.updates+1):
            path=Path(read(WORK/'LATEST.json')['checkpoint']);save('REAL_NATIVE_ROLLOUT_BATCH',next_update=update,policy_checkpoint=str(path),budget=budget)
            # Each batch has unique IDs; a crash is recovered from actual task
            # ledger rather than replaying episodes or inventing data.
            begun=time.monotonic();rollouts=execute_batch(path,update);batch_wall_s=time.monotonic()-begun;usable=[r for r in rollouts if 'action'in r]
            if len(usable)<2:raise RuntimeError('INSUFFICIENT_REAL_LEGAL_ACTION_TRANSITIONS')
            x=torch.tensor(np.array([r['action']['context']for r in usable]),dtype=torch.float32);z=torch.tensor(np.array([r['action']['latent_action']for r in usable]),dtype=torch.float32);oldlog=torch.tensor([r['action']['old_log_prob']for r in usable]);rewards=torch.tensor([r['reward']for r in usable]);oldvalue=torch.tensor([r['action']['old_value']for r in usable]);adv=rewards-oldvalue;adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
            with torch.no_grad():
                recomputed=model.distribution(x).log_prob(z).sum(-1)
                if not torch.allclose(recomputed,oldlog,atol=2e-5,rtol=1e-5):raise RuntimeError('RECORDED_TRANSITIONS_NOT_ON_POLICY')
            before=copy.deepcopy(model.state_dict());oldopt=copy.deepcopy(optimizer.state_dict());old=model.distribution(x);oldmean=old.mean.detach().clone();oldstd=old.stddev.detach().clone();steps=0;curve=[]
            for epoch in range(3):
                dist=model.distribution(x);ratio=(dist.log_prob(z).sum(-1)-oldlog).exp();loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*(model.critic(x).flatten()-rewards).square().mean()-.001*dist.entropy().sum(-1).mean()
                if not torch.isfinite(loss):raise RuntimeError('NONFINITE_CONTEXTUAL_PPO_LOSS')
                optimizer.zero_grad();loss.backward();grad_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),.5));optimizer.step();steps+=1
                curve.append(dict(epoch=epoch,loss=float(loss.detach()),entropy=float(dist.entropy().sum(-1).mean().detach()),gradient_norm_before_clip=grad_norm,ratio_min=float(ratio.min().detach()),ratio_max=float(ratio.max().detach())))
            with torch.no_grad():kl=float(torch.distributions.kl_divergence(torch.distributions.Normal(oldmean,oldstd),model.distribution(x)).sum(-1).mean())
            rejected=not np.isfinite(kl)or kl>.03
            if rejected:model.load_state_dict(before);optimizer.load_state_dict(oldopt)
            native_wall_s=sum(read(OUT/'ordinary_skills_queue'/r['episode']/'summary.json')['wall_s']for r in rollouts)
            history.append(dict(update=update,usable_transitions=len(usable),rollouts=rollouts,mean_reward=float(rewards.mean()),analytic_KL=kl,step_rejected=rejected,optimizer_steps_attempted=steps,optimizer_curve=curve,coordinator_batch_wait_and_audit_wall_s=batch_wall_s,native_worker_wall_s=native_wall_s,actual_physics_steps_per_native_worker_wall_s=sum(r['native_physics_steps']for r in rollouts)/native_wall_s,actor_bitwise_changed=any(not torch.equal(v,before[k])for k,v in model.state_dict().items()if k.startswith('actor.'))))
            path=checkpoint(model,optimizer,update,budget,history);write(WORK/'LATEST.json',dict(checkpoint=str(path),sha256=sha(path),update=update));save('REAL_PPO_UPDATE_SAVED',budget=budget)
            with queue_lock():
                lp=OUT/'budget_ledger.json';ledger=read(lp);eid=f'diagonal_task_reference_v49_actual_update_{update}'
                if not any(e.get('event_id')==eid for e in ledger['events']):
                    event=copy.deepcopy(ledger['events'][-1]);event.update(version=event['version']+1,event_id=eid,utc=now(),additional_native_invocations=0,additional_training_updates=0,used_training_updates_before_increment=event['used_training_updates_before_increment']+1,reason='Actual V49 contextual PPO update from real native trajectories; bootstrap update reuses already-recorded checkpoint0000 on-policy episodes with corrected reward, no new physical claims',actual_update=update,checkpoint_sha256=sha(path));ledger['events'].append(event);write(lp,ledger)
            if all(r['error']for r in rollouts):
                early_stop='ALL_FOUR_TRAINING_CONDITIONS_PHYSICALLY_FAILED; no repeated training batches; only the four preregistered deterministic paired evaluations'
                break
        save('DETERMINISTIC_UNSEEN_WIDTH_EVALUATION',budget=budget,early_training_stop=early_stop);evaluation=execute_batch(path,args.updates+1,True);write(WORK/'EVALUATION.json',dict(records=evaluation,checkpoint=str(path),checkpoint_sha256=sha(path),unseen_width_m=1.45,early_training_stop=early_stop,statistical_reliability_NOT_established=True));save('BOUNDED_TRAINING_AND_EVALUATION_ENDED',budget=budget,evaluation=evaluation,early_training_stop=early_stop)
    except Exception as e:
        save('SPECIFIC_TECHNICAL_OR_PHYSICAL_STOP',reason=str(e),budget=budget);raise

if __name__=='__main__':main()
