"""Paired no-cloth control for bounded reference compensation, no PPO."""
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha

def register():
    p=OUT/'skill_queue_v29.json'
    if p.exists():return read(p)
    prior=OUT/'skill_queue_v28.json';m=read(prior);snapshot=OUT/'queue_sources_v29';snapshot.mkdir()
    for f in Path(m['source_snapshot']).iterdir():
        if f.is_file():(snapshot/f.name).write_bytes(f.read_bytes())
    for name in ['sim5090_falcon_foundation_contact.py']:(snapshot/name).write_bytes((HERE/name).read_bytes())
    base=dict(next(j for j in m['jobs'] if j['id']=='technical_v27_empty_legacy6300'))
    base.update(id='technical_v29_empty_compensated',initial_pose=str(OUT/'natural40_stance_v29.json'),diagnostic_revision='v27')
    m['jobs'].append(base)
    m.update(schema='SIM5090_SKILLS_TECHNICAL_V29',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),source_snapshot=str(snapshot),sources={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()},
        queue_runner_sha256=sha(HERE/'run_sim5090_falcon_skill_queue.py'),new_native_invocations=1,new_training_updates=0,
        reason='Actual natural40cm stance initialization plus bounded task-space arm/base coordination. Same .025forward/.020back commands, .20/.50nearfield caps, no changed motor limits. Diagnostic native odometry not claimed deployable.')
    write(p,m);return m
if __name__=='__main__':print(register()['schema'])
