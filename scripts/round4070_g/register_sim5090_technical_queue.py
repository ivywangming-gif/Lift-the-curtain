"""Append bounded new diagnostics; never replay old IDs or train PPO."""
from datetime import datetime,timezone
from pathlib import Path
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha

def register():
    version=31;path=OUT/f'skill_queue_v{version}.json'
    if path.exists():return read(path)
    prior=OUT/'skill_queue_v30.json';m=read(prior);snapshot=OUT/f'queue_sources_v{version}';snapshot.mkdir()
    for f in Path(m['source_snapshot']).iterdir():
        if f.is_file():(snapshot/f.name).write_bytes(f.read_bytes())
    for name in ['sim5090_falcon_skills.py','sim5090_falcon_foundation_contact.py','sim5090_rgbd_validation.py']:
        (snapshot/name).write_bytes((HERE/name).read_bytes())
    base=dict(next(j for j in m['jobs'] if j['id']=='technical_v29_empty_compensated'))
    base.update(diagnostic_revision='v31')
    jobs=[dict(base,id='technical_v31_empty_smooth_mode')]
    for kind,seed,mass in [('normal',6300,1.),('heavy',6302,1.),('rigid',6303,1.)]:
        jobs.append(dict(base,id=f'technical_v31_{kind}_smooth_mode',foundation_contact=kind,seed=seed,robot_mass_scale=mass,
            requires_safe_base_job='technical_v31_empty_smooth_mode'))
    # Lateral test is appended only after the independent image evidence audit.
    m['jobs']+=jobs
    m.update(schema='SIM5090_SKILLS_TECHNICAL_V31',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),source_snapshot=str(snapshot),sources={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()},
        queue_runner_sha256=sha(HERE/'run_sim5090_falcon_skill_queue.py'),new_native_invocations=4,new_training_updates=0,
        reason='True empty matched control showed failure withoutcloth. V29 taskspace compensation failed earlier, isolated. Test only continuous1s gaitmode transitions, measured naturalstance, no Cartesian compensation; identical commanded speeds and allphysical caps. Contact tests require actual empty safety pass.')
    ledger_path=OUT/'budget_ledger.json';ledger=read(ledger_path);last=ledger['events'][-1]
    ledger['events'].append(dict(version=last['version']+1,utc=m['revision_utc'],additional_native_invocations=4,
        new_total_native_invocations=last['new_total_native_invocations']+4,additional_training_updates=0,new_total_training_updates=last['new_total_training_updates'],
        used_native_invocations_before_increment=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log'))),
        used_training_updates_before_increment=1418,reason='Four repaired empty/contact evaluations plus two independent RGBD lateral/camera audits fit six remaining launches after measured failures; add4 to prior98, no oldledger reset. No PPO budget increase.',
        authorization='Current project owner Stage1 technical fixes and independent RGBD request; bounded software simulation diagnostics.'))
    write(ledger_path,ledger);write(path,m);return m
if __name__=='__main__':print(register()['schema'])
