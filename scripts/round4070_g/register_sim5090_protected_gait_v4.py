"""Append one bounded upper-residual pilot after the actual V33 failure.

Uses the existing independent training driver. Never resumes V1/V3 weights,
checkpoint192 or V2checkpoint28. The lower actor remains frozen original.
"""
import sys
from pathlib import Path
from run_sim5090_ordinary_skills_queue import OUT,ROOT,HERE,read,write,sha,now,source_files,queue_lock


def main():
    target=OUT/'normal_gait_adaptation_v4.json'
    if target.exists():print(target);return
    evidence=OUT/'ordinary_skills_queue/ordinary_v33_empty_far_start_s7362/ordinary_skill_result.json'
    result=read(evidence)
    if result.get('physical_error')!='HAND_SURFACE_NEARFIELD_SPEED_LIMIT':
        raise ValueError('SPECIFIC_OBSERVED_FAILURE_REQUIRED')
    config=OUT/'normal_gait_curriculum_v4.json'
    write(config,dict(schema='PROTECTED_GAIT_UPPER_PILOT_V4',free_speed_mps=.22,near_speed_mps=.22,
        direction_body_xy=[1.,0.],evaluation_virtual_plane_from_initial_root_m=1.10,
        native_library=str(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'),
        purpose='Reduce actual lateral/rotational surface-norm transient under existing .50 cap, keep .22 normal forward locomotion',
        motion='chest40cm existing bank; settle, binary walk tap24-25s, forward25-35s, brake35-36s, standto40s',
        safety='V3 consistent root-link forward relative .20 during locomotion, absolute norm .50, stationary absolute X .20; motor/torque/fall/ground unchanged',
        actor_inputs='Original575D only; physical truth reward/evaluation, never policy input',
        single_env=True,lower_actor_frozen=True,original_optimizer_available=False,
        independent_evaluation_required=True,training_not_cloth_certification=True))
    pilot=OUT/'normal_gait_queue/gait_v4_upper_norm_pilot16_s7364'
    base=['--task','normal_gait','--normal-gait-config',str(config),'--foundation-bank',str(OUT/'foundation_reference_bank_v2.json'),
        '--foundation-criteria',str(OUT/'foundation_acceptance_v2.json'),'--foundation-level','0','--height','.77','--fixed-height',
        '--episode-s','40','--initial-pose',str(OUT/'standing_native_tip_initial_v65.json'),'--official-upper-residual','--freeze-lower',
        '--upper-target-rate','.15','--upper-residual-bound','.12','--solver-position-iterations','32','--solver-velocity-iterations','8',
        '--sim-velocity-scale','.9','--physics-dt','.005','--record-200hz','--disable-periodic-stack-dump',
        '--velocity-tracking-weight','4','--velocity-tracking-scale','.0025','--upper-tracking-weight','.5',
        '--hand-speed-penalty','0','--normal-hand-speed-penalty','0','--wall-limit-s','1800']
    jobs=[]
    for label,seed,mass in [('matched',7362,1.),('unseen_seed',7365,1.),('unseen_mass',7366,.97)]:
        jobs.append(dict(id=f'gait_v4_original_{label}_s{seed}',args=['--mode','eval','--num-envs','1','--seed',str(seed),'--robot-mass-scale',str(mass),'--record']))
    jobs.append(dict(id=pilot.name,args=['--mode','train','--num-envs','1','--seed','7364','--updates','16','--rollout','256',
        '--actor-learning-rate','.000005','--adaptive-actor-lr','--upper-exploration-std','.01'],updates=16))
    for label,seed,mass in [('matched',7362,1.),('unseen_seed',7365,1.),('unseen_mass',7366,.97)]:
        jobs.append(dict(id=f'gait_v4_pilot16_{label}_s{seed}',args=['--mode','eval','--num-envs','1','--seed',str(seed),
            '--robot-mass-scale',str(mass),'--checkpoint',str(pilot/'checkpoint_000016.pt'),'--record'],requires_checkpoint=str(pilot/'checkpoint_000016.pt')))
    snapshot=OUT/'normal_gait_sources_v4';snapshot.mkdir(exist_ok=False)
    sources={}
    for f in source_files()+[Path(__file__).resolve(),HERE/'run_sim5090_normal_gait.py']:
        rel=f.relative_to(ROOT);dest=snapshot/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes());sources[str(rel)]=sha(f)
    with queue_lock():
        ledger=read(OUT/'budget_ledger.json');last=ledger['events'][-1]
        event=dict(version=last['version']+1,utc=now(),event_id='protected_gait_v4_upper_norm_owner20261201',queue_family='targeted_normal_gait_v4',
            additional_native_invocations=len(jobs),new_total_native_invocations=last['new_total_native_invocations']+len(jobs),
            additional_training_updates=16,new_total_training_updates=last['new_total_training_updates']+16,
            used_native_invocations_before_increment=last.get('used_native_invocations_before_increment'),
            used_training_updates_before_increment=sum(len(read(p))for p in OUT.rglob('training_updates.json')),
            maximum_pilot_transitions=16*256,parallel_environments=1,
            reason='Actual V33 corrected-frame/correct-phase .22 gait still exceeded absolute surface norm before cloth; new total-norm/forward-only cost, fixed original lower actor, no old .16 command curriculum',
            authorization='Owner attached request section9 permits specific PPO after correct interface/measurement/phase protection fails; no new architecture/no frozen ONNX edits',
            original_failure_sha256=sha(evidence),no_historical_ledger_reset=True)
        ledger['events'].append(event);write(OUT/'budget_ledger.json',ledger)
    write(target,dict(schema='PROTECTED_GAIT_UPPER_PILOT_V4_MANIFEST',utc=now(),sources=sources,source_snapshot=str(snapshot),
        inputs={str(p):sha(p)for p in (config,OUT/'foundation_reference_bank_v2.json',OUT/'standing_native_tip_initial_v65.json')},
        frozen_onnx_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),base_args=base,jobs=jobs,budget_event=event,
        no_automatic_promotion=True,not_research_complete=True))
    import shutil
    dest=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_configs_v1'
    for path in (target,config):shutil.copyfile(path,dest/path.name)
    print(target)


if __name__=='__main__':main()
