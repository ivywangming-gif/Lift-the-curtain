"""Append a small, immutable original-FALCON standing validation batch."""
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_v1 import ROOT,read,write,sha
from run_sim5090_falcon_skill_queue import OUT,HERE

def register():
    destination=OUT/'skill_queue_v38.json'
    if destination.exists():return read(destination)
    import numpy as np
    from scipy.optimize import least_squares
    from sim5090_falcon_foundation import ArmKinematics
    from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER,JOINT_POS_LOWER,JOINT_POS_UPPER
    bank=read(OUT/'foundation_reference_bank_v2.json');kin=ArmKinematics(bank['urdf']);upper=[];actual=[]
    initial=next(r for r in bank['references'] if r['requested_gap_m']==.4)['upper_reference']
    for h,side in enumerate(('left','right')):
        names=OFFICIAL_POLICY_JOINT_ORDER[15+7*h:22+7*h];q=np.asarray(initial[7*h:7*h+7]);target_p=np.array([.49,.2 if h==0 else -.2,.32])
        def point(v):
            t=kin.pose(side+'_rubber_hand',dict(zip(names,v)));return t[:3,3]+t[:3,:3]@bank['palm_offsets'][h]
        lo=JOINT_POS_LOWER[15+7*h:22+7*h]+.04;hi=JOINT_POS_UPPER[15+7*h:22+7*h]-.04
        fit=least_squares(lambda v:np.r_[10*(point(v)-target_p),.02*(v-q)],q,bounds=(lo,hi),max_nfev=200)
        upper.extend(fit.x.tolist());actual.append(point(fit.x).tolist())
    protocol=OUT/'standing_protocol_v1.json'
    write(protocol,dict(schema='SIM5090_STANDING_PROTOCOL_V1',owner_instruction='Current owner: normal approach, RGBD brake/dock, stand-only reach/retract, .75/.77height',
        initial_upper_reference=initial,extended_upper_reference=upper,extended_analytic_palm_root_m=actual,
        nominal_nearfield_m=.10,height_slew_m_s=.005,command_height_is_absolute=True,
        fixed_motor_and_nearfield_safety=True,actor_is_original=True,no_PPO=True))
    previous=OUT/'skill_queue_v37.json';m=read(previous);snapshot=OUT/'queue_sources_v38';snapshot.mkdir()
    for f in Path(m['source_snapshot']).iterdir():
        if f.is_file():(snapshot/f.name).write_bytes(f.read_bytes())
    for name in ['sim5090_falcon_skills.py','sim5090_falcon_foundation_contact.py','sim5090_standing_probe.py','sim5090_rgbd_self_mask.py']:
        (snapshot/name).write_bytes((HERE/name).read_bytes())
    base=dict(next(j for j in m['jobs'] if j['id']=='technical_v33_empty_officialheight'))
    jobs=[dict(base,id='standing_v38_E1_height075',standing_test='height',height=.75,seed=7000),
          dict(base,id='standing_v38_E1_height077',standing_test='height',height=.77,seed=7000)]
    for j in jobs:j.update(task='standing_probe',standing_protocol=str(protocol),cloth_stand_off_m=1.2,episode_s=42)
    m['jobs']+=jobs;m.update(schema='SIM5090_STANDING_V38',revision_utc=datetime.now(timezone.utc).isoformat(),source_snapshot=str(snapshot),
        sources={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()},supersedes_manifest_sha256=sha(previous),
        queue_runner_sha256=sha(HERE/'run_sim5090_falcon_skill_queue.py'),new_native_invocations=2,new_training_updates=0,
        reason='First paired E1 actual standing. Identical recorded initial state, original actor and seed; height commands alone .75/.77 slew, no root lift, no locomotion. Subsequent reach/dock registered after results.')
    ledger_path=OUT/'budget_ledger.json';ledger=read(ledger_path);last=ledger['events'][-1]
    ledger['events'].append(dict(version=last['version']+1,utc=m['revision_utc'],additional_native_invocations=2,
        new_total_native_invocations=last['new_total_native_invocations']+2,additional_training_updates=0,new_total_training_updates=last['new_total_training_updates'],
        used_native_invocations_before_increment=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log'))),
        used_training_updates_before_increment=1418,authorization='Current owner explicit standing exploration protocol and small versioned actual validation budget',reason=m['reason']))
    write(ledger_path,ledger);write(destination,m);return m
if __name__=='__main__':print(register()['schema'])

def append_batch(jobs,reason,*,pending_overrides=None):
    versions=[p for p in OUT.glob('skill_queue_v*.json') if p.stem.split('_v')[-1].isdigit()]
    prior=max(versions,key=lambda p:int(p.stem.split('_v')[-1]));version=int(prior.stem.split('_v')[-1])+1
    m=read(prior);known={j['id'] for j in m['jobs']}
    if any(j['id'] in known for j in jobs):raise ValueError('NEVER_REPLAY_DISPOSED_ID')
    if pending_overrides:
        current=read(OUT/'PROGRESS_CHECKPOINT.json').get('current_job')
        for job in m['jobs']:
            if job['id'] not in pending_overrides:continue
            if job['id']==current or (OUT/'queue'/job['id']).exists():raise ValueError('ONLY_UNSTARTED_JOB_REVISION')
            job.update(pending_overrides[job['id']])
    snapshot=OUT/f'queue_sources_v{version}';snapshot.mkdir()
    for f in Path(m['source_snapshot']).iterdir():
        if f.is_file():(snapshot/f.name).write_bytes(f.read_bytes())
    for name in ['sim5090_falcon_skills.py','sim5090_falcon_foundation_contact.py','sim5090_standing_probe.py','sim5090_rgbd_validation.py','sim5090_rgbd_self_mask.py','sim5090_standing_surface.py']:
        (snapshot/name).write_bytes((HERE/name).read_bytes())
    (snapshot/'rgbd_skill_targets.py').write_bytes((ROOT/'lift_curtain/perception/rgbd_skill_targets.py').read_bytes())
    m['jobs']+=jobs;m.update(schema=f'SIM5090_STANDING_V{version}',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),source_snapshot=str(snapshot),sources={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()},
        queue_runner_sha256=sha(HERE/'run_sim5090_falcon_skill_queue.py'),new_native_invocations=len(jobs),new_training_updates=0,reason=reason,
        pending_job_revisions=pending_overrides or {})
    lp=OUT/'budget_ledger.json';ledger=read(lp);last=ledger['events'][-1]
    ledger['events'].append(dict(version=last['version']+1,utc=m['revision_utc'],additional_native_invocations=len(jobs),
        new_total_native_invocations=last['new_total_native_invocations']+len(jobs),additional_training_updates=0,new_total_training_updates=last['new_total_training_updates'],
        used_native_invocations_before_increment=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log'))),used_training_updates_before_increment=1418,
        authorization='Owner standing exploration actual validation, small bounded task-specific budget',reason=reason))
    m['budget_ceiling']=ledger['events'][-1]['new_total_native_invocations']
    write(lp,ledger);write(OUT/f'skill_queue_v{version}.json',m);return m
