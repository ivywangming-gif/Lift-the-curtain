"""Add the missing paired C controls before D PPO; retain the same journal."""
from datetime import datetime,timezone
from run_sim5090_falcon_skill_queue import OUT
from run_sim5090_v1 import read,write,sha


def register():
    target=OUT/'skill_queue_v24.json'
    if target.exists():return read(target)
    prior=OUT/'skill_queue_v23.json';m=read(prior);jobs=[];stamp=datetime.now(timezone.utc).isoformat()
    for job in m['jobs']:
        if job['id'] in ('rgbd_v23_right_pilot16','rgbd_v23_left_pilot16'):
            # C uses Stage1 actor with zero-added columns and real visual
            # guidance; D learns from exactly that initialization/seed/config.
            c=dict(job,id='rgbd_v24_C_'+job['side']+'_paired',mode='eval')
            c.pop('updates');c.pop('rollout')
            jobs.append(c)
            job=dict(job,requires_safe_base_job=c['id'])
        jobs.append(job)
    m.update(schema='SIM5090_FALCON_SKILL_QUEUE_V24',revision_utc=stamp,
        supersedes_manifest_sha256=sha(prior),jobs=jobs,new_native_invocations=2,new_training_updates=0,
        correction='Complete requested A/B/C/D attribution: C is frozen Stage1 plus actualRGBD commands before D PPO, matching side/seed/scene. Failed C isolates only that mirrored D branch. Same source snapshot, checkpoints, journal and physical guards; no second project/queue.')
    ledger_path=OUT/'budget_ledger.json';ledger=read(ledger_path);last=ledger['events'][-1]
    ledger['events'].append(dict(version=last['version']+1,utc=stamp,additional_native_invocations=2,
        new_total_native_invocations=last['new_total_native_invocations']+2,
        additional_training_updates=0,new_total_training_updates=last['new_total_training_updates'],
        used_native_invocations_before_increment=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log'))),
        used_training_updates_before_increment=sum(len(read(p)) for p in OUT.rglob('training_updates.json')),
        reason='Two missing C controls required by owner to separate RGBD guidance benefit from D PPO. One actual original-Stage1+RGBD evaluation per mirrored side, same initial conditions. Batch max22 new native jobs/224 updates; no extra PPO allowance or reset.',
        authorization='Existing project-owner bounded FALCON/vision skill simulation authorization; real Stage1/contact gates mandatory.'))
    write(ledger_path,ledger);write(target,m);return m


if __name__=='__main__':
    m=register();print(m['schema'],m['source_snapshot'])
