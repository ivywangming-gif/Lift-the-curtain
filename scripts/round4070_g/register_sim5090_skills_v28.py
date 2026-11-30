"""Correct independent vision CLI envelope, preserving the failed pre-Kit ID."""
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha

def register():
    p=OUT/'skill_queue_v28.json'
    if p.exists():return read(p)
    prior=OUT/'skill_queue_v27.json';m=read(prior);snapshot=OUT/'queue_sources_v28';snapshot.mkdir()
    for f in Path(m['source_snapshot']).iterdir():
        if f.is_file():(snapshot/f.name).write_bytes(f.read_bytes())
    (snapshot/'sim5090_falcon_skills.py').write_bytes((HERE/'sim5090_falcon_skills.py').read_bytes())
    job=dict(next(j for j in m['jobs'] if j['id']=='technical_v27_rgbd_static'),id='technical_v28_rgbd_static')
    m['jobs'].append(job)
    m.update(schema='SIM5090_SKILLS_TECHNICAL_V28',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),source_snapshot=str(snapshot),sources={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()},
        queue_runner_sha256=sha(HERE/'run_sim5090_falcon_skill_queue.py'),new_native_invocations=1,new_training_updates=0,
        reason='Prior visualID rejected by old0.65m pre-Kit argument check, no Kit launched. Explicit diagnostic1.20m bound, old frozen task bounds unchanged. No repeat ID.')
    write(p,m);return m
if __name__=='__main__':print(register()['schema'])
