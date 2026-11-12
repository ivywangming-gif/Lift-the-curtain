"""Continue real collection across finite queues, then train the frozen M0-M6 suite."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import run_sim5090_paired_pipeline as pipeline
from run_sim5090_v1 import ROOT,read,sha,write
from sim5090_recovery_profiles_v1 import PROFILES

HERE,OUT = pipeline.HERE,pipeline.OUT
REPORT = ROOT/'research/round4070_comprehensive_traversability/sim5090_v2'
PLAN = OUT/'recovery400_manifest_v1.json'
STATE = OUT/'recovery400_state_v1.json'
STOPPING = False


def stats():
    rows = []
    for path in (OUT/'paired_dataset_v1').glob('*/metadata.json'):
        try:
            row = read(path)
        except (OSError,json.JSONDecodeError):
            continue
        if row['fully_labeled_left_right_overall']:
            rows.append(row)
    return dict(complete=len(rows),overall=dict(Counter(r['labels']['overall'] for r in rows)),
        configurations=len({r['physical_configuration_group'] for r in rows}),
        asymmetric=sum(r['labels']['left']!=r['labels']['right'] for r in rows))


def build_plan():
    if PLAN.name=='recovery400_manifest_v6.json':
        return configuration_admission_plan()
    if PLAN.name=='recovery400_manifest_v5.json':
        return solver_order_plan()
    if PLAN.name=='recovery400_manifest_v4.json':
        return balanced_plan()
    if PLAN.name=='recovery400_manifest_v3.json':
        return closer_plan()
    if PLAN.name=='recovery400_manifest_v2.json':
        return extend_plan()
    jobs = []
    def add(config,seed,version,entry,budget,extra=None,scene=None,plane=None):
        sid,x = pipeline.SCENES.get(config,(scene,plane))
        jobs.append(dict(config=config,seed=seed,run_id=f'paired_{config}_s{seed}_{version}',
            scene_id=sid,plane=x,entry=entry,budget=budget,extra=extra or []))
    # Admit new physical fixtures once before scheduling any repetitions.
    ordered = sorted(PROFILES,key=lambda n:(PROFILES[n]['kind']!='lateral',
        PROFILES[n]['scene_id'].startswith('BI_C_') is False,n))
    for seed in range(1,11):
        for name in ordered:
            p = PROFILES[name]
            add(name,seed,'recovery1','sim5090_g1_recovery_v1.py','RECOVERY400_INCREMENT_V1',
                ['--recovery-profile',name],p['scene_id'],p['plane'])
    # Existing physical profiles consume their original, unreset budgets.
    for seed in range(2,21):
        for name in ('dr01_wall','dr03_wall','dr04_wall','dr05_wall','dr07_wall','dr08_wall',
                'dr01_open','dr03_open','dr04_open','dr05_open','dr06_open','dr07_open','dr08_open','dr09_open'):
            add(name,seed,'dr1','sim5090_g1_parameter_dr_v1.py','PARAMETER_DR_BUDGET_V1',
                ['--parameter-profile',name])
        for name in ('dr12_wall','dr11_open','dr12_open'):
            add(name,seed,'dr2','sim5090_g1_parameter_dr_v2.py','PARAMETER_DR_BUDGET_V2',
                ['--parameter-profile',name])
    # Existing validated scene families; extra starts have their own new ledger.
    for seed in range(7,17):
        for name in ('board','board_x44','board_x46','board_x48','light','mesh','pvc_rest',
                'pleat_gentle','stretch_high','center_open','left_open','right_open'):
            version = 'v2' if name=='mesh' else 'tracev2' if name in ('pleat_gentle','stretch_high') else 'v1'
            extra = ['--zero-initial-cloth-velocity'] if name=='pvc_rest' else []
            add(name,seed,version,'sim5090_g1_paired_fatal_trace_v2.py','RECOVERY400_INCREMENT_V1',extra)
    # Round robin: negative repeats, new asymmetric/test fixtures, positive repeats.
    priority = lambda j:(j['seed'] if j['config'] in PROFILES else j['seed']-1,
        0 if PROFILES.get(j['config'],{}).get('kind')=='lateral' else
        1 if j['config'].endswith('_wall') or j['config'].startswith('board') else
        2 if j['config'] in PROFILES else 3,j['run_id'])
    jobs.sort(key=priority)
    observed = sorted({read(p)['physical_configuration_group'] for p in
        (OUT/'paired_dataset_v1').glob('*/metadata.json')})
    plan = dict(id='SIM5090_RECOVERY400_V1',owner_authorization='Latest owner instruction: continue '
        'actual pure-software collection to at least 400 complete episodes, version incremental '
        'budget as needed, then retrain M0-M6. No administrative signature gate.',
        baseline=stats(),baseline_observed_groups=observed,
        historical_external16='Already inspected for method selection; never called blind again',
        target_complete=400,target_each_overall_class=120,
        new_profile_roles={n:p['role'] for n,p in PROFILES.items()},
        limits=dict(PARAMETER_DR_BUDGET_V1=400,PARAMETER_DR_BUDGET_V2=80,RECOVERY400_INCREMENT_V1=400),
        resource_limits=dict(gpu_concurrency=1,cpu_audit_concurrency=1,gpu_mib=24576,
            rss_mib=36864,minimum_available_ram_mib=4096,kit_timeout_seconds=600),
        jobs=jobs,unchanged=['100 mm bilateral probe','FALCON','STOP/retract','V3.5 candidate actions',
            'all joint and physics gates','E1','common causal observations','old V5/V6 evidence'])
    write(PLAN,plan)
    write(REPORT/'RECOVERY400_INCREMENT_V1.json',dict(plan,manifest_sha256=sha(PLAN)))
    return plan


def extend_plan():
    from sim5090_rigid_recovery_profiles_v1 import PROFILES as rigid
    previous_path = OUT/'recovery400_manifest_v1.json'
    plan = read(previous_path)
    additions = []
    for seed in range(1,11):
        for name,p in rigid.items():
            additions.append(dict(config=name,seed=seed,run_id=f'paired_{name}_s{seed}_rigidrecovery1',
                scene_id=p['scene_id'],plane=p['plane'],entry='sim5090_g1_rigid_recovery_v1.py',
                budget='RECOVERY400_INCREMENT_V1',extra=['--recovery-profile',name]))
    plan['jobs'] += additions
    def order(job):
        c = job['config']
        seed = job['seed'] if c in PROFILES or c in rigid else job['seed']-1
        priority = (0 if c.startswith('finiteboard410') else
            1 if c.endswith('_wall') or c.startswith('board') else
            2 if c in rigid else 3 if PROFILES.get(c,{}).get('kind')=='lateral' else
            4 if c in PROFILES else 5)
        return seed,priority,c.endswith('_left'),job['run_id']
    plan['jobs'].sort(key=order)
    plan.update(id='SIM5090_RECOVERY400_V2',parent_manifest_sha256=sha(previous_path),
        extension_reason='Actual curtain mirror failures: add finite A02 left/right rigid controls. '
            'Only new physical geometry changes; no probe, STOP/retract, followup or acceptance changes.',
        incremental_budget_changed=False,
        allocation_scope='Additional queue alternatives share the same 400-start incremental ledger; '
            'the original V1/V2 DR limits remain 400/80. Planned alternatives are not actual starts.',
        method_selection='Validation at calibration-chosen thresholds only. Reserved new test '
            'configurations are used for confirmation, not thresholds or candidate selection.')
    plan['new_profile_roles'].update({n:p['role'] for n,p in rigid.items()})
    write(PLAN,plan)
    write(REPORT/'RECOVERY400_QUEUE_EXTENSION_V2.json',dict(id=plan['id'],
        parent_manifest_sha256=plan['parent_manifest_sha256'],manifest_sha256=sha(PLAN),
        extension_reason=plan['extension_reason'],incremental_budget_changed=False,
        unchanged_limits=plan['limits'],new_profile_roles={n:p['role'] for n,p in rigid.items()},
        method_selection=plan['method_selection'],added_jobs=additions))
    return plan


def closer_plan():
    from sim5090_rigid_recovery_profiles_v2 import PROFILES as near
    parent = OUT/'recovery400_manifest_v2.json'
    plan = read(parent)
    additions = []
    for seed in range(1,11):
        for name,p in near.items():
            additions.append(dict(config=name,seed=seed,run_id=f'paired_{name}_s{seed}_rigidrecovery2',
                scene_id=p['scene_id'],plane=p['plane'],entry='sim5090_g1_rigid_recovery_v2.py',
                budget='RECOVERY400_INCREMENT_V1',extra=['--recovery-profile',name]))
    for job in plan['jobs']:
        if job['config'].startswith('finiteboard') and job['seed']>1:
            job['collection_control_only'] = True
    plan['jobs'] += additions
    plan['new_profile_roles'].update({n:p['role'] for n,p in near.items()})
    def order(job):
        name = job['config']
        is_near = name in near
        round_seed = job['seed'] if name in PROFILES or name.startswith(('finiteboard','nearboard')) else job['seed']-1
        priority = (0 if is_near else 1 if name.endswith('_wall') or name.startswith('board') else 2)
        return (0 if is_near and job['seed']==1 else 1,round_seed,priority,
            name.rsplit('_',1)[0],name.endswith('_left'),job['run_id'])
    plan['jobs'].sort(key=order)
    plan.update(id='SIM5090_RECOVERY400_V3',parent_manifest_sha256=sha(parent),
        extension_reason='Far A02 mirrors produced byte-identical frozen probe histories with '
            'opposite side labels and no probe hand contact. Preserve them as valid no-contact '
            'controls, defer further far repetitions, test closer geometry without changing the probe.',
        incremental_budget_changed=False,
        observability_scope='Physical labels remain unchanged. Identical causal histories with '
            'different labels cannot establish side-choice information. No-contact closer fixtures '
            'also defer repetitions rather than being called physically invalid.')
    write(PLAN,plan)
    write(REPORT/'RECOVERY400_QUEUE_EXTENSION_V3.json',dict(id=plan['id'],
        parent_manifest_sha256=plan['parent_manifest_sha256'],manifest_sha256=sha(PLAN),
        extension_reason=plan['extension_reason'],observability_scope=plan['observability_scope'],
        incremental_budget_changed=False,unchanged_limits=plan['limits'],
        added_jobs=additions,new_profile_roles={n:p['role'] for n,p in near.items()}))
    return plan


def balanced_plan():
    parent = OUT/'recovery400_manifest_v3.json'
    plan = read(parent)
    for job in plan['jobs']:
        if job['config'].startswith(('finiteboard','nearboard','board')):
            job.update(collection_control_only=True,
                collection_defer_reason='Preserve existing rigid controls; exact-history conflicts '
                    'and post-cutoff contact do not justify further repetitions for information gain')
    plan.update(id='SIM5090_RECOVERY400_V4',parent_manifest_sha256=sha(parent),
        extension_reason='Prioritize the actual BLOCKED deficit using existing healthy hidden-wall '
            'tasks. Preserve rigid controls and stop repeating their ambiguous histories.',
        scheduling_policy='While BLOCKED<120 choose an eligible existing *_wall job; then resume '
            'the original order. Quarantines, completed raw runs, budgets and all physics gates apply.',
        incremental_budget_changed=False)
    write(PLAN,plan)
    write(REPORT/'RECOVERY400_QUEUE_PRIORITY_V4.json',dict(id=plan['id'],
        parent_manifest_sha256=plan['parent_manifest_sha256'],manifest_sha256=sha(PLAN),
        extension_reason=plan['extension_reason'],scheduling_policy=plan['scheduling_policy'],
        incremental_budget_changed=False,unchanged_limits=plan['limits'],added_jobs=0,
        rigid_queue_entries_marked_control=sum(j.get('collection_control_only',False) for j in plan['jobs']),
        unlaunched_rigid_entries_deferred_at_prepare=sum(j.get('collection_control_only',False)
            and not (OUT/'g1'/j['run_id']).exists() for j in plan['jobs'])))
    return plan


def solver_order_plan():
    parent = OUT/'recovery400_manifest_v4.json'
    plan = read(parent)
    replay = [('confirm195_wall',7),('confirm215_wall',6),('confirm305_wall',3)]
    additions = []
    def job(profile,seed,pilot=False):
        fixture = PROFILES[profile]
        config = 'solverorder_'+profile
        plan['new_profile_roles'][config] = fixture['role']
        return dict(config=config,seed=seed,run_id=f'paired_{config}_s{seed}_order1',
            scene_id=fixture['scene_id'],plane=fixture['plane'],
            entry='sim5090_g1_solver_order_v1.py',budget='RECOVERY400_INCREMENT_V1',
            extra=['--recovery-profile',profile],technical_replay=pilot)
    for profile,seed in replay:
        original = OUT/'g1'/f'paired_{profile}_s{seed}_recovery1'
        summary = read(original/'summary.json')
        if summary.get('followup_hard_stop')!='FOLLOWUP_JOINT_VELOCITY_LIMIT':
            raise ValueError('Solver replay requires the original recorded velocity failure')
        additions.append(job(profile,seed,True))
    profiles = [f'confirm{d}_{condition}' for d in (195,215,235,265,285,305,315)
        for condition in ('wall','open')]
    profiles += ['mirror175_left','mirror200_left','mirror225_left','mirror225_right','mirror275_left']
    for seed in range(11,31):
        for profile in profiles:
            additions.append(job(profile,seed))
    plan['jobs'] = additions+plan['jobs']
    plan.update(id='SIM5090_RECOVERY400_V5',parent_manifest_sha256=sha(parent),
        technical_pilot_run_ids=[j['run_id'] for j in additions if j['technical_replay']],
        extension_reason='All existing hidden-wall configurations were quarantined after UNKNOWN '
            'or actual joint-velocity stops. Replay three recorded velocity failures with the '
            'PhysX107.3 supported contact-last solver order, then admit this numerical variant '
            'only after all three pass unchanged full physical audits. Old failures remain invalid.',
        scheduling_policy='First complete the three technical replays; require all three valid '
            'before further solver-order jobs. Prioritize eligible hidden walls until BLOCKED120, '
            'then collect paired open/wall and mirrored fixtures in the existing matrix.',
        incremental_budget_changed=False,
        physical_group_policy='Solver order is not an independent physical configuration. '
            'Identical geometry/material remains in the same group and reserved split.',
        numerical_variant='SIM5090_ARTICULATION_CONTACT_LAST_V1',
        technical_evidence={f'paired_{p}_s{s}_recovery1':sha(OUT/'g1'/f'paired_{p}_s{s}_recovery1'/'summary.json')
            for p,s in replay})
    write(PLAN,plan)
    write(REPORT/'RECOVERY400_SOLVER_ORDER_V5.json',dict(id=plan['id'],
        parent_manifest_sha256=plan['parent_manifest_sha256'],manifest_sha256=sha(PLAN),
        extension_reason=plan['extension_reason'],scheduling_policy=plan['scheduling_policy'],
        physical_group_policy=plan['physical_group_policy'],unchanged_limits=plan['limits'],
        incremental_budget_changed=False,added_jobs=len(additions),
        technical_pilot_run_ids=plan['technical_pilot_run_ids'],technical_evidence=plan['technical_evidence'],
        runtime_support='Installed omni.physx.bundle107.3.26 changelog: flag introduced107.3.24; '
            'installed IsaacLab PhysxCfg exposes solve_articulation_contact_last.',
        documentation='https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/'
            'dev_guide/guides/articulation_stability_guide.html#articulation-solver-order'))
    return plan


def configuration_admission_plan():
    parent = OUT/'recovery400_manifest_v5.json'
    plan = read(parent)
    numerical = [j for j in plan['jobs'] if j['entry']=='sim5090_g1_solver_order_v1.py']
    admission = {}
    for config in sorted({j['config'] for j in numerical}):
        candidates = sorted((j for j in numerical if j['config']==config),
            key=lambda j:(not j.get('technical_replay',False),j['seed']))
        admission[config] = [j['run_id'] for j in candidates[:3]]
    for job in numerical:
        job['technical_admission'] = job['run_id'] in admission[job['config']]
    plan.update(id='SIM5090_RECOVERY400_V6',parent_manifest_sha256=sha(parent),
        technical_pilot_run_ids=[],configuration_admission_run_ids=admission,
        extension_reason='The three solver replays passed native velocity limits. Two obtained '
            'complete BLOCKED labels; confirm215 right remained UNKNOWN at two unresolved outer-envelope '
            'cloth states. Preserve and quarantine that configuration. Replace the global cross-fixture '
            'gate with three full-audited distinct initial conditions per configuration before bulk repeats.',
        scheduling_policy='Each numerical configuration has three predetermined qualification runs. '
            'Bulk repeats require all three complete exports, no hard stop and no audit failure. '
            'Any failed configuration is isolated; independent configurations continue. Prioritize '
            'eligible hidden walls until BLOCKED120, then the existing queue order.',
        acceptance_scope='Qualification episodes retain only their own independently verified labels. '
            'No UNKNOWN is converted, no failed configuration is cleared, and no new physical configuration '
            'is counted merely because its solver order differs. All old raw files and manifests are preserved.',
        incremental_budget_changed=False)
    write(PLAN,plan)
    write(REPORT/'RECOVERY400_CONFIGURATION_ADMISSION_V6.json',dict(id=plan['id'],
        parent_manifest_sha256=plan['parent_manifest_sha256'],manifest_sha256=sha(PLAN),
        extension_reason=plan['extension_reason'],scheduling_policy=plan['scheduling_policy'],
        acceptance_scope=plan['acceptance_scope'],configuration_admission_run_ids=admission,
        incremental_budget_changed=False,unchanged_limits=plan['limits'],added_jobs=0))
    return plan


def numerical_job_admitted(job,state,plan):
    admission = plan.get('configuration_admission_run_ids',{}).get(job['config'])
    if admission is None or job['run_id'] in admission:
        return True
    records = [state['completed'].get(name,{}) for name in admission]
    return all(r.get('fully_labeled') and r.get('exported') and not r.get('hard_stop')
        and not r.get('audit_failure') for r in records)


def budget_used(plan):
    counts = Counter()
    for path in (OUT/'logs').glob('paired_*_launch.json'):
        d = read(path)
        cmd = d.get('command',[])
        if not cmd:
            continue
        if 'sim5090_g1_parameter_dr_v1.py' in ' '.join(cmd):
            counts['PARAMETER_DR_BUDGET_V1'] += 1
        elif 'sim5090_g1_parameter_dr_v2.py' in ' '.join(cmd):
            counts['PARAMETER_DR_BUDGET_V2'] += 1
        elif d.get('recovery_budget')=='RECOVERY400_INCREMENT_V1':
            counts['RECOVERY400_INCREMENT_V1'] += 1
    return dict(counts)


def collection_ready(plan):
    current = stats()
    if current['complete']<400 or any(current['overall'].get(k,0)<120 for k in ('PASSABLE','BLOCKED')):
        return False
    reserved = {j['run_id'] for j in plan['jobs']
        if plan['new_profile_roles'].get(j['config'])=='test'}
    rows = [read(p) for p in (OUT/'paired_dataset_v1').glob('*/metadata.json') if p.parent.name in reserved]
    rows = [r for r in rows if r['fully_labeled_left_right_overall']]
    return (len({r['physical_configuration_group'] for r in rows})>=8 and
        all({r['labels'][k] for r in rows}=={'PASSABLE','BLOCKED'} for k in ('left','right','overall')))


def live_progress(state):
    path = REPORT/'PROGRESS_CHECKPOINT.json'
    progress = read(path)
    progress.setdefault('aggregate_fields_last_rebuilt_utc',progress['generated_utc'])
    actual = state['actual']
    progress.update(generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        phase='RECOVERY400_MODEL_SCREENING' if state['status']=='TRAINING_OR_SUMMARIZING'
            else 'RECOVERY400_ACTUAL_COLLECTION',
        completion='IN_PROGRESS_NOT_COMPLETE',
        fully_labeled_bimanual_episodes=actual['complete'],
        formal_valid_labeled_bimanual_episodes=actual['complete'],
        fully_labeled_physical_configurations=actual['configurations'],
        fully_labeled_overall_counts=actual['overall'],
        paired_candidate_side_disagreement=actual['asymmetric'],
        recovery400=dict(raw_state_path=str(STATE.relative_to(ROOT)),raw_state_sha256=sha(STATE),
            status=state['status'],active=state['active'],actual=actual,remaining_jobs=len(state['remaining']),
            quarantined=state['quarantined'],deferred=state.get('deferred',{}),budget_used=state['budget_used']),
        live_update_scope='Current complete labels, groups, queue and launch budgets. Other aggregate '
            'fields retain aggregate_fields_last_rebuilt_utc until the full reporter runs.',
        resume_command='env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
            +sys.executable+' -u scripts/round4070_g/run_sim5090_recovery400.py --manifest-version '
            +PLAN.stem.rsplit('_v',1)[1],
        screening400_evaluated_jobs=sum(1 for p in (OUT/'screening/screening400_v1').glob('*/result.json')
            if read(p).get('status')=='EXPLORATORY_EVALUATED'))
    progress['collection_target_gaps']['complete_episodes_to_400'] = max(0,400-actual['complete'])
    progress['collection_target_gaps']['overall_episodes_to_120_per_class'] = {
        k:max(0,120-actual['overall'].get(k,0)) for k in ('PASSABLE','BLOCKED')}
    pending = path.with_suffix('.pending.json')
    write(pending,progress)
    pending.replace(path)


def main():
    global STOPPING,PLAN,STATE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect-only',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--manifest-version',type=int,choices=(1,2,3,4,5,6),default=1)
    args = parser.parse_args()
    PLAN = OUT/f'recovery400_manifest_v{args.manifest_version}.json'
    STATE = OUT/f'recovery400_state_v{args.manifest_version}.json'
    plan = read(PLAN) if PLAN.exists() else build_plan()
    if args.prepare_only:
        print('RECOVERY_PLAN',plan['baseline'],len(plan['jobs']),flush=True)
        return
    lock = (OUT/'recovery400_supervisor.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state = (read(STATE) if STATE.exists() else read(OUT/f'recovery400_state_v{args.manifest_version-1}.json')
        if args.manifest_version>=3 else dict(completed={},quarantined={}))
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    offline = dict(env,PYTHONPATH=str(pipeline.USD_ROOT)+':'+str(HERE)+':'+str(ROOT),
        LD_LIBRARY_PATH=str(Path(sys.prefix)/'lib')+':'+str(pipeline.USD_ROOT/'bin'))
    pinned_names = sorted(set(read(OUT/'paired_parameter_dr02_state.json')['source_sha256'])|{
        'run_sim5090_recovery400.py','run_sim5090_paired_pipeline.py','sim5090_g1_recovery_v1.py',
        'sim5090_recovery_profiles_v1.py','audit_sim5090_recovery_v1.py','sim5090_g1_lateral_wall_v3.py',
        'audit_sim5090_lateral_run_v3.py','audit_sim5090_lateral_outcome_v3.py','if_else_baseline.py'})
    if args.manifest_version>=2:
        pinned_names += ['sim5090_g1_rigid_recovery_v1.py','sim5090_rigid_recovery_profiles_v1.py',
            'audit_sim5090_rigid_recovery_v1.py']
    if args.manifest_version>=3:
        pinned_names += ['sim5090_g1_rigid_recovery_v2.py','sim5090_rigid_recovery_profiles_v2.py',
            'audit_sim5090_rigid_recovery_v2.py']
    if args.manifest_version>=5:
        pinned_names += ['sim5090_g1_solver_order_v1.py','audit_sim5090_solver_order_v1.py']
    pinned = {n:sha(HERE/n) for n in pinned_names}
    archive = OUT/'queue_sources'/(sha(__file__)+'.py')
    if not archive.exists():
        shutil.copyfile(__file__,archive)
    def stop(*_):
        global STOPPING
        STOPPING = True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    def checkpoint(status,active=None):
        state.update(status=status,active=active,actual=stats(),budget_used=budget_used(plan),
            manifest_sha256=sha(PLAN),source_sha256=pinned,updated_utc_s=time.time(),
            remaining=[j['run_id'] for j in plan['jobs'] if j['run_id'] not in state['completed']])
        write(STATE,state)
        live_progress(state)
    # Import earlier quarantines rather than resetting them on resume.
    for path in list(OUT.glob('*_state.json'))+list(OUT.glob('recovery400_state_v*.json')):
        for config,reason in read(path).get('quarantined',{}).items():
            state['quarantined'].setdefault(config,reason)
    # These repairs already passed six actual repetitions under distinct source
    # namespaces. An older crashed worker must not quarantine the repaired one.
    resolved_versions = {'mesh':'v2','pleat_gentle':'tracev2','stretch_high':'tracev2'}
    for config,version in resolved_versions.items():
        raw = list((OUT/'g1').glob(f'paired_{config}_s*_{version}'))
        evidence = [read(OUT/'paired_dataset_v1'/r.name/'metadata.json')
            for r in raw if (OUT/'paired_dataset_v1'/r.name/'metadata.json').exists()]
        if len(raw)>=6 and len(evidence)==len(raw) and all(
                r['fully_labeled_left_right_overall'] for r in evidence):
            state['quarantined'].pop(config,None)
            state.setdefault('versioned_quarantine_resolution',{})[config] = dict(
                version=version,actual_complete_runs=[r['run_id'] for r in evidence],
                scope='Previously validated repair only; any new failure quarantines this version again')
            for job in plan['jobs']:
                record = state['completed'].get(job['run_id'],{})
                if job['config']==config and record.get('status')=='QUARANTINED_CONFIGURATION':
                    state['completed'].pop(job['run_id'])
    pending_jobs = list(plan['jobs'])
    while pending_jobs:
        job_index = 0
        pilots = plan.get('technical_pilot_run_ids',[])
        pilot_pending = any(n not in state['completed'] for n in pilots)
        if (args.manifest_version>=4 and not pilot_pending
                and stats()['overall'].get('BLOCKED',0)<plan['target_each_overall_class']):
            used = budget_used(plan)
            job_index = next((i for i,j in enumerate(pending_jobs) if j['config'].endswith('_wall')
                and j['run_id'] not in state['completed'] and j['config'] not in state['quarantined']
                and j['config'] not in state.get('deferred',{}) and not j.get('collection_control_only')
                and numerical_job_admitted(j,state,plan)
                and used.get(j['budget'],0)<plan['limits'][j['budget']]),0)
        job = pending_jobs.pop(job_index)
        name,c = job['run_id'],job['config']
        if STOPPING:
            break
        current = stats()
        if collection_ready(plan):
            break
        if name in state['completed']:
            continue
        root = OUT/'g1'/name
        if (args.manifest_version==5 and job['entry']=='sim5090_g1_solver_order_v1.py' and not job.get('technical_replay')
                and not all(state['completed'].get(n,{}).get('fully_labeled') for n in pilots)):
            state['completed'][name] = dict(status='DEFERRED_SOLVER_REPAIR_NOT_VALIDATED',
                reason='All three actual replay runs must pass unchanged physics gates')
            continue
        if not numerical_job_admitted(job,state,plan):
            state['completed'][name] = dict(status='DEFERRED_CONFIGURATION_NOT_QUALIFIED',
                reason='Three full-audited distinct initial conditions are required before bulk repeats')
            continue
        if not root.exists() and (job.get('collection_control_only') or c in state.get('deferred',{})):
            state['completed'][name] = dict(status='DEFERRED_OBSERVABILITY_CONTROL'
                if args.manifest_version>=4 else 'DEFERRED_NO_CONTACT_CONTROL',
                reason=state.get('deferred',{}).get(c,job.get('collection_defer_reason',
                    'Existing far fixtures have identical causal histories; preserve controls without further repeats')))
            continue
        if c in state['quarantined']:
            state['completed'][name] = dict(status='QUARANTINED_CONFIGURATION',reason=state['quarantined'][c])
            continue
        if pinned!={n:sha(HERE/n) for n in pinned_names}:
            checkpoint('PINNED_SOURCE_CHANGED')
            raise RuntimeError('Pinned source changed; inspect before a versioned resume')
        if not root.exists():
            if budget_used(plan).get(job['budget'],0)>=plan['limits'][job['budget']]:
                state['completed'][name] = dict(status='BUDGET_EXHAUSTED',budget=job['budget'])
                continue
            command = [sys.executable,'-u',str(HERE/job['entry']),'--run-root',str(root),
                '--scene-id',job['scene_id'],'--scene-plane-x',job['plane'],'--probe-mode','cartesian',
                '--probe-depth','.10','--probe-rise-ratio','.8','--effort-monitor','pd-proxy',
                '--seed',str(job['seed']),'--followup-side','left']+job['extra']
            checkpoint('RUNNING',name)
            write(OUT/'logs'/(name+'_launch.json'),dict(command=command,source_sha256=pinned,
                recovery_budget=job['budget'],recovery_manifest_sha256=sha(PLAN),
                scheduling_policy=plan.get('scheduling_policy')))
            print('RECOVERY_KIT_LAUNCH',name,current,flush=True)
            with (OUT/'logs'/(name+'.log')).open('x') as log:
                start = time.time()
                child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                timed_out = False
                try:
                    child.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    os.killpg(child.pid,signal.SIGTERM)
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL)
                        child.wait()
            if root.exists():
                write(root/'child_exit.json',dict(returncode=child.returncode,timed_out=timed_out,
                    started_utc_s=start,ended_utc_s=time.time(),wall_seconds=time.time()-start,runner_sha256=sha(__file__)))
        if not (root/'summary.json').exists():
            record = dict(status='INCOMPLETE_RAW_RETAINED',fully_labeled=False)
        else:
            try:
                if ((root/'recovery_fixture_v1.json').exists() and (root/'paired_execution.json').exists()
                        and not (root/'episode_labels_paired_v1.json').exists()):
                    with (OUT/'logs'/(name+'_independent_audits.log')).open('a') as log:
                        rigid = root/'recovery_rigid_v1.json'
                        auditor = ('audit_sim5090_solver_order_v1.py' if (root/'solver_order_variant_v1.json').exists() else
                            'audit_sim5090_rigid_recovery_v2.py' if rigid.exists() and
                            read(rigid)['id']=='SIM5090_FINITE_RIGID_RECOVERY_V2' else
                            'audit_sim5090_rigid_recovery_v1.py' if rigid.exists() else 'audit_sim5090_recovery_v1.py')
                        audited = subprocess.run([sys.executable,'-u',str(HERE/auditor),
                            '--run',str(root)],cwd=ROOT,env=offline,stdout=log,stderr=subprocess.STDOUT,timeout=300)
                    if audited.returncode:
                        raise RuntimeError('Recovery fixture independent audit failed')
                record = pipeline.finalize(name,offline)
            except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
                summary = read(root/'summary.json')
                record = dict(status='INDEPENDENT_AUDIT_ERROR',audit_failure=repr(exc),fully_labeled=False,
                    hard_stop=summary.get('hard_stop') or summary.get('followup_hard_stop'))
        state['completed'][name] = record
        if record.get('hard_stop') or record.get('audit_failure') or not record.get('fully_labeled'):
            state['quarantined'][c] = record.get('hard_stop') or record.get('audit_failure') or 'Candidate UNKNOWN'
        elif c.startswith('nearboard'):
            probe = read(root/'summary.json')
            if not (probe['native_tensor_hand_contact_samples'] or probe['mechanical_hand_contact_samples']):
                state.setdefault('deferred',{})[c] = 'Physics-valid no-hand-contact control; no further repetitions'
        print('RECOVERY_RESULT',name,record,stats(),flush=True)
        checkpoint('COLLECTING')
        if record.get('hard_stop')=='GLOBAL_RESOURCE_LIMIT':
            STOPPING = True
            break
    current = stats()
    ready = collection_ready(plan)
    checkpoint('COLLECTION_TARGET_REACHED' if ready else 'CHECKPOINT_NOT_COMPLETE' if STOPPING else 'QUEUE_EXHAUSTED_NOT_COMPLETE')
    if not ready and not STOPPING:
        raise RuntimeError('Finite queue exhausted before the target; evidence and remaining gaps retained')
    if ready and not STOPPING and not args.collect_only:
        cohort = OUT/'screening400_cohort_v1.json'
        commands = []
        if not cohort.exists():
            commands.append([sys.executable,str(HERE/'freeze_sim5090_recovery400.py'),'--manifest',str(PLAN)])
        if not (OUT/'screening400_observability_v1.json').exists():
            commands.append([sys.executable,str(HERE/'audit_sim5090_observability.py'),
                '--cohort',str(cohort),'--name','screening400_observability_v1'])
        trainer = 'train_sim5090_screening_v2.py' if args.manifest_version>=4 else 'train_sim5090_screening.py'
        commands.extend(([sys.executable,'-u',str(HERE/trainer),'--cohort',str(cohort),
            '--run',str(OUT/'screening/screening400_v1')],
            [sys.executable,str(HERE/'summarize_sim5090_screening.py'),'--run',str(OUT/'screening/screening400_v1'),
                '--cohort',str(cohort)]))
        for command in commands:
            checkpoint('TRAINING_OR_SUMMARIZING')
            subprocess.run(command,cwd=ROOT,env=env,check=True)
        checkpoint('COLLECTION_AND_TRAINING_FINISHED')


if __name__=='__main__':
    main()
