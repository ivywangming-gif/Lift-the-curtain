"""Append a finite foundation curriculum; retain every previous ledger event."""
from pathlib import Path
from datetime import datetime,timezone
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_falcon_foundation import make_bank


def register():
    target=OUT/'skill_queue_v22.json'
    if target.exists():return read(target)
    stamp=datetime.now(timezone.utc).isoformat()
    bank=OUT/'foundation_reference_bank_v2.json'
    if not bank.exists():make_bank(bank,varied=True)
    criteria=OUT/'foundation_acceptance_v2.json'
    old=read(OUT/'foundation_acceptance_v1.json')
    revised=dict(old,schema='SIM5090_PRACTICAL_FOUNDATION_ACCEPTANCE_V2',frozen_utc=stamp,
        supersedes_sha256=sha(OUT/'foundation_acceptance_v1.json'),
        reason='Frozen before joint-actor training/evaluation. V21 paired200Hz baselines show ordinary gait dominates instantaneous velocity error. Keep instantaneous error capped at0.10m/s and require1s commanded/actual mean error<=0.04m/s, actual forward displacement>=0.24m. Preserve V1 results. All native physical safety limits unchanged.',
        limits={**old['limits'],'speed_rmse_max_mps':.10,'speed_1s_block_rmse_max_mps':.04,'force_release_recovery_max_s':3.})
    if not criteria.exists():write(criteria,revised)
    files=('sim5090_falcon_skills.py','sim5090_falcon_skill_model.py','sim5090_falcon_foundation.py',
           'sim5090_falcon_cloth_skills.py','analyze_sim5090_falcon_skills.py','analyze_sim5090_foundation.py')
    snapshot=OUT/'queue_sources_v22';snapshot.mkdir(exist_ok=False)
    for name in files:(snapshot/name).write_bytes((HERE/name).read_bytes())
    # Twelve real parallel rigid-body environments. Separate lower/upper task
    # advantages train the existing two actors; no intermediate policy added.
    base=dict(task='foundation',num_envs=12,height=.8,episode_s=48,perturbation_n=0.,seed=6200,
        record=True,record_200hz=True,disable_periodic_stack_dump=True,
        solver_position_iterations=32,solver_velocity_iterations=8,sim_velocity_scale=.9,
        command_speed_scale=1.,official_upper_residual=True,
        initial_pose=str(OUT/'stable_stance_t11p5_v1.json'),upper_target_rate=1.,upper_residual_bound=.12,
        foundation_bank=str(bank),foundation_criteria=str(criteria),foundation_level=1,
        hand_speed_penalty=0.,normal_hand_speed_penalty=0.,upper_tracking_weight=.5,
        velocity_tracking_weight=4.,velocity_tracking_scale=.0025,actor_learning_rate=2.e-6,
        upper_anchor_coef=.25,adaptive_actor_lr=True)
    jobs=[]
    def add(name,mode,**kw):jobs.append(dict(base,id=name,mode=mode,**kw))
    def ck(name,n):return str(OUT/'queue'/name/f'checkpoint_{n:06d}.pt')
    pilot='foundation_v22_joint_pilot8'
    add(pilot,'train',updates=8,rollout=128,capture_native_stack=True)
    add(pilot+'_eval','eval',num_envs=6,checkpoint=ck(pilot,8))
    movement='foundation_v22_joint_motion64'
    add(movement,'train',checkpoint=ck(pilot,8),updates=56,rollout=128,
        requires_safe_base_job=pilot+'_eval')
    add(movement+'_eval','eval',num_envs=6,checkpoint=ck(movement,64))
    forces='foundation_v22_joint_varied_force192'
    add(forces,'train',checkpoint=ck(movement,64),updates=128,rollout=128,foundation_level=3,perturbation_n=3.,
        requires_safe_base_job=movement+'_eval')
    add(forces+'_eval','eval',num_envs=6,foundation_level=3,perturbation_n=3.,checkpoint=ck(forces,192))
    for mass,seed,offset,suffix in ((.97,6201,1,'mass097'),(1.03,6202,2,'mass103')):
        for policy in ('original','joint192'):
            opts=dict(num_envs=6,foundation_level=3,perturbation_n=4.,robot_mass_scale=mass,seed=seed,force_profile_offset=offset)
            if policy=='joint192':opts['checkpoint']=ck(forces,192)
            add('foundation_v22_'+policy+'_'+suffix,'eval',**opts)
    previous=OUT/'skill_queue_v21.json';manifest=read(previous)
    manifest.update(schema='SIM5090_FALCON_SKILL_QUEUE_V22',revision_utc=stamp,
        supersedes_manifest_sha256=sha(previous),source_snapshot=str(snapshot),
        sources={str((snapshot/n).relative_to(ROOT)):sha(snapshot/n) for n in files},
        adaptation='Stage1 actual paired diagnostics, original two actors jointly trainable, separate task advantages/2-value critic, no official optimizer restoration, finite mixed motion/force curriculum. Stage2 remains blocked until actual motion AND native contact/retract evaluations pass.',
        foundation_gate_job_ids=[forces+'_eval','foundation_v22_joint192_mass097','foundation_v22_joint192_mass103'],
        new_native_invocations=len(jobs),new_training_updates=192)
    manifest['jobs']+=jobs
    ledger_path=OUT/'budget_ledger.json';ledger=read(ledger_path);last=ledger['events'][-1]
    event=dict(version=last['version']+1,utc=stamp,additional_native_invocations=16,
        new_total_native_invocations=last['new_total_native_invocations']+16,
        additional_training_updates=0,new_total_training_updates=last['new_total_training_updates'],
        used_native_invocations_before_increment=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log'))),
        used_training_updates_before_increment=sum(len(read(p)) for p in OUT.rglob('training_updates.json')),
        reason='Owner reprioritized foundation motion before cloth. Ten finite foundation jobs (192 updates) plus bounded gated contact/vision jobs fit remaining246-update allowance; add only16 native launch slots, no reset of prior1226 updates/76 launches. One Kit, wall1800s/job, no retry.',
        authorization='Project owner attachment13406226: joint lower/upper targeted PPO, actual capability gates, bounded independent service; software simulation only.')
    ledger['events'].append(event);write(ledger_path,ledger)
    write(target,manifest);return manifest


if __name__=='__main__':
    m=register();print(m['schema'],m['source_snapshot'])
