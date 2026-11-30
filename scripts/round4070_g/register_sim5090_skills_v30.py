"""Fix a missing camera-audit pose update, keeping actor input unchanged."""
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha

def register():
    p=OUT/'skill_queue_v30.json'
    if p.exists():return read(p)
    prior=OUT/'skill_queue_v29.json';m=read(prior);snapshot=OUT/'queue_sources_v30';snapshot.mkdir()
    for f in Path(m['source_snapshot']).iterdir():
        if f.is_file():(snapshot/f.name).write_bytes(f.read_bytes())
    (snapshot/'sim5090_rgbd_validation.py').write_bytes((HERE/'sim5090_rgbd_validation.py').read_bytes())
    job=dict(next(j for j in m['jobs'] if j['id']=='technical_v28_rgbd_static'),id='technical_v30_rgbd_static',initial_pose=str(OUT/'natural40_stance_v29.json'))
    m['jobs'].append(job)
    m.update(schema='SIM5090_SKILLS_TECHNICAL_V30',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),source_snapshot=str(snapshot),sources={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()},
        queue_runner_sha256=sha(HERE/'run_sim5090_falcon_skill_queue.py'),new_native_invocations=1,new_training_updates=0,
        reason='Actual Native camera existed but update_latest_camera_pose=False left pose-audit quaternion zero. Enable audit pose update only; perception still encoderFK and images, never native pose. Preserve failedID.')
    write(p,m);return m
if __name__=='__main__':print(register()['schema'])
