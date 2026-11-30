"""Re-evaluate actual live RGBD targets after removing blocking evidence I/O."""
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha

def register():
    path=OUT/'skill_queue_v34.json'
    if path.exists():return read(path)
    prior=OUT/'skill_queue_v33.json';m=read(prior);snapshot=OUT/'queue_sources_v34';snapshot.mkdir()
    for f in Path(m['source_snapshot']).iterdir():
        if f.is_file():(snapshot/f.name).write_bytes(f.read_bytes())
    (snapshot/'sim5090_rgbd_validation.py').write_bytes((HERE/'sim5090_rgbd_validation.py').read_bytes())
    jobs=[dict(next(j for j in m['jobs'] if j['id']==f'technical_v32_rgbd_lateral_{side}'),id=f'technical_v34_rgbd_stream_{side}',height=.75) for side in ['right','left']]
    m['jobs']+=jobs
    m.update(schema='SIM5090_SKILLS_TECHNICAL_V34',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),source_snapshot=str(snapshot),sources={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()},
        queue_runner_sha256=sha(HERE/'run_sim5090_falcon_skill_queue.py'),new_native_invocations=2,new_training_updates=0,
        reason='First paired visual runs completed but actual travel nearzero: synchronousPNG/NPZI/O leaves only30ms of300msfreshness budget. SingleCPUcopy writer and wall-age-aware capture cadence; unchanged0.3s staleguard, actual0.06m/s lateralmax. Originalheight0.75. Independent noncontact diagnostic only.')
    ledger_path=OUT/'budget_ledger.json';ledger=read(ledger_path);last=ledger['events'][-1]
    if last['new_total_native_invocations']<104:
        used=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log')))
        ledger['events'].append(dict(version=last['version']+1,utc=m['revision_utc'],additional_native_invocations=2,new_total_native_invocations=104,additional_training_updates=0,new_total_training_updates=last['new_total_training_updates'],used_native_invocations_before_increment=used,used_training_updates_before_increment=1418,reason='Measured visual validity withoutmotion exposed blocking evidence I/O. Two mirrored independent stream revalidations, keeping remainingcontact slots and safety caps. NoPPOincrement/reset.',authorization='Current owner explicitly authorizes bounded additional diagnostic budget according to actual results.'))
        write(ledger_path,ledger)
    write(path,m);return m
if __name__=='__main__':print(register()['schema'])
