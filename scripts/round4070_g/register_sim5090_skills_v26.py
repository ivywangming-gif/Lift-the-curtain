"""Isolate regressed joint192; evaluate the preserved original reference baseline."""
from datetime import datetime,timezone
from run_sim5090_falcon_skill_queue import OUT
from run_sim5090_v1 import ROOT,read,write,sha


def register():
    target=OUT/'skill_queue_v26.json'
    if target.exists():return read(target)
    prior=OUT/'skill_queue_v25.json';m=read(prior)
    failed=OUT/'queue/foundation_v22_joint192_mass097/summary.json'
    observed=read(failed)
    if observed.get('status')!='TECHNICAL_STOP' or observed.get('failures',0)==0:
        raise RuntimeError('Expected actual regression evidence absent; no speculative fallback')
    controls=['foundation_v23_original_varied_force_paired','foundation_v22_original_mass097','foundation_v22_original_mass103']
    fallback=[]
    for job in m['jobs']:
        if job.get('task')!='foundation_contact':continue
        f=dict(job,id=job['id'].replace('foundation_v23_contact','foundation_v26_original_contact'),
            requires_foundation_jobs=controls,contact_evaluation_readiness_only=True)
        f.pop('checkpoint',None)  # Actual frozen ONNX import; not claimed new PPO.
        fallback.append(f)
    # Native baseline checks precede learned Stage2 branches. Existing failed
    # candidate jobs remain present and will be honestly deferred by their gate.
    at=next(i for i,j in enumerate(m['jobs']) if j['id'].startswith('rgbd_'))
    m['jobs'][at:at]=fallback
    m.update(schema='SIM5090_FALCON_SKILL_QUEUE_V26',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),new_native_invocations=4,new_training_updates=0,
        actual_regression_summary_sha256=sha(failed),
        fallback='Original ONNX plus corrected natural references, evaluation only. Joint192 failed left ankle velocity at held-outmass097 whereas paired original did not. No extra PPO, no skill claim, no Stage2 gate relaxation.',
        contact_readiness_revision='All non-RMS task/safety checks of original nominal and bothheldoutmass runs. Empty-space speed is diagnostic, not a new near-field limit. Child keeps native .20 X/.50 norm speed caps and all other original physical guards.',
        queue_runner_sha256=sha(ROOT/'scripts/round4070_g/run_sim5090_falcon_skill_queue.py'))
    # The regressed candidate contact/C/D jobs are necessarily blocked by an
    # immutable actual technical failure. Their unspent launch slots cover4
    # baseline evaluations; no budget increase/reset.
    ledger=read(OUT/'budget_ledger.json')['events'][-1]
    used=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log')))
    if used+6>ledger['new_total_native_invocations']:
        raise RuntimeError('Remaining baseline evaluation slots do not fit the actual launch ledger')
    write(target,m);return m


if __name__=='__main__':print(register()['schema'])
