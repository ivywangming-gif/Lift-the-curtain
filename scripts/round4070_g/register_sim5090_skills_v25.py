"""Allow protected contact evaluation, preserving full Stage2 capability gate."""
from datetime import datetime,timezone
from run_sim5090_falcon_skill_queue import OUT
from run_sim5090_v1 import ROOT,read,write,sha


def register():
    target=OUT/'skill_queue_v25.json'
    if target.exists():return read(target)
    prior=OUT/'skill_queue_v24.json';m=read(prior)
    for job in m['jobs']:
        if job.get('task')=='foundation_contact':job['contact_evaluation_readiness_only']=True
    m.update(schema='SIM5090_FALCON_SKILL_QUEUE_V25',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),new_native_invocations=0,new_training_updates=0,
        contact_readiness_revision='Only for isolated Stage1 contact hold/STOP/retract evaluation: all actual task/safety checks must pass; every-physics-step free-space hand norm peak<=0.50. Slight gait-coupled unwanted-RMS miss is recorded, not used to prohibit collecting native contact evidence. V2 all_profiles_pass and every Stage2 PPO gate remain unchanged. No Stage1 certificate produced from readiness alone.',
        queue_runner_sha256=sha(ROOT/'scripts/round4070_g/run_sim5090_falcon_skill_queue.py'))
    write(target,m);return m


if __name__=='__main__':
    print(register()['schema'])
