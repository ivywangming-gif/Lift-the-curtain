"""Two bounded diagnostics consume the existing ledger; no training updates."""
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha

def register():
    path=OUT/'skill_queue_v27.json'
    if path.exists():return read(path)
    prior=OUT/'skill_queue_v26.json';m=read(prior)
    snapshot=OUT/'queue_sources_v27';snapshot.mkdir()
    for p in Path(m['source_snapshot']).iterdir():
        if p.is_file():(snapshot/p.name).write_bytes(p.read_bytes())
    for name in ['sim5090_falcon_skills.py','sim5090_falcon_foundation_contact.py','sim5090_rgbd_validation.py']:
        (snapshot/name).write_bytes((HERE/name).read_bytes())
    base=dict(next(j for j in m['jobs'] if j['id']=='foundation_v26_original_contact_normal_6300'))
    for k in ['requires_foundation_jobs','contact_evaluation_readiness_only']:base.pop(k,None)
    empty=dict(base,id='technical_v27_empty_legacy6300',foundation_contact='empty',seed=6300,diagnostic_revision='legacy')
    config=read(ROOT/'configs/sim5090_skills/rgbd_sim_replaceable_v2.json');config['max_target_age_s']=.3
    write(snapshot/'rgbd_validation_v27.json',config)
    vision=dict(base,id='technical_v27_rgbd_static',task='rgbd_validate',seed=6600,cloth_stand_off_m=1.0,
        rgbd_config=str(snapshot/'rgbd_validation_v27.json'),diagnostic_revision='v27',visual_validation='static')
    m['jobs'] += [empty,vision]
    m.update(schema='SIM5090_SKILLS_TECHNICAL_V27',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),source_snapshot=str(snapshot),sources={str(p.relative_to(ROOT)):sha(p) for p in snapshot.iterdir() if p.is_file()},
        queue_runner_sha256=sha(HERE/'run_sim5090_falcon_skill_queue.py'),
        new_native_invocations=2,new_training_updates=0,reason='Owner requested true empty paired diagnosis and independent mounted RGBD validation. No Stage2 opening or gate bypass; original ONNX only.')
    write(path,m);return m
if __name__=='__main__':print(register()['schema'])
