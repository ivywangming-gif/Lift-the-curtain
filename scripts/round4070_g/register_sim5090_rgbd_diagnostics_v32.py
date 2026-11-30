"""Two independent no-contact RGB-D lateral evaluations, no opening/PPO."""
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha

def register():
    path=OUT/'skill_queue_v32.json'
    if path.exists():return read(path)
    prior=OUT/'skill_queue_v31.json';m=read(prior);snapshot=OUT/'queue_sources_v32';snapshot.mkdir()
    for f in Path(m['source_snapshot']).iterdir():
        if f.is_file():(snapshot/f.name).write_bytes(f.read_bytes())
    (snapshot/'sim5090_rgbd_validation.py').write_bytes((HERE/'sim5090_rgbd_validation.py').read_bytes())
    base=dict(next(j for j in m['jobs'] if j['id']=='technical_v30_rgbd_static'))
    jobs=[dict(base,id=f'technical_v32_rgbd_lateral_{side}',visual_validation='lateral',side=side,
        seed=seed,requires_safe_base_job='technical_v30_rgbd_static') for side,seed in [('right',6601),('left',6602)]]
    m['jobs']+=jobs
    m.update(schema='SIM5090_SKILLS_TECHNICAL_V32',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),source_snapshot=str(snapshot),sources={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()},
        queue_runner_sha256=sha(HERE/'run_sim5090_falcon_skill_queue.py'),new_native_invocations=2,new_training_updates=0,
        reason='Actual static NativeRGBD10frames valid, no motionfailure. Independent no-contact mirrored lateral goals from DINO/SAM/depth+encoderFK/footodom. Fixed1m standoff, no commanded forwardmotion. Nativeworld info audit/safety only. No Stage2 skillgate bypass or PPO.')
    write(path,m);return m
if __name__=='__main__':print(register()['schema'])
