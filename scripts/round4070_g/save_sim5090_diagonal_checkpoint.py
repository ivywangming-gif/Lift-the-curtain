"""Small versioned result/provenance snapshot, never copies raw trials into Git."""
import copy,shutil
from pathlib import Path
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read,write,sha,now,versions

REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def main():
    destination=REP/'diagonal_sweep_execution_v1';destination.mkdir(exist_ok=True)
    results=read(REP/'DIAGONAL_SWEEP_ACTUAL_RESULTS.json');queue=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json');manifest_path=versions()[-1];manifest=read(manifest_path)
    jobs=[j for j in manifest['jobs']if j['id'].startswith(('ordinary_v47_','ordinary_v48_','ordinary_v49_'))]
    common_path=Path(jobs[0]['standing_protocol']);common=read(common_path);common_copy=destination/'COMMON_PROTOCOL_REFERENCE.json';shutil.copyfile(common_path,common_copy)
    for j in jobs:
        scene=Path(j['scene_config']);shutil.copyfile(scene,destination/scene.name)
        path=Path(j['standing_protocol']);protocol=read(path)
        updates={k:v for k,v in protocol.items()if k not in common or common[k]!=v};removed=[k for k in common if k not in protocol]
        restored=dict(common,**updates)
        for key in removed:restored.pop(key)
        assert restored==protocol
        write(destination/(path.stem+'_patch.json'),dict(source_path=str(path),source_byte_sha256=sha(path),common_reference_file=common_copy.name,common_reference_sha256=sha(common_copy),top_level_updates=updates,removed_keys=removed,reconstructed_JSON_equals_original=True,original_bytes_preserved_in_outputs=True))
        # Remove only our redundant derived copies, never the actual protocol.
        duplicate=destination/path.name
        if duplicate.exists():
            assert sha(duplicate)==sha(path);duplicate.unlink()
    write(destination/'REGISTERED_EXECUTION.json',dict(manifest_path=str(manifest_path),manifest_sha256=sha(manifest_path),worker_source_sha256=manifest['sources'],jobs=jobs,old_jobs_not_replayed=True))
    compact=[]
    for record in results['trials']:
        r=copy.deepcopy(record);r['mechanism'].pop('records');run=OUT/'ordinary_skills_queue'/r['id']
        r['raw_evidence_sha256']={name:sha(run/name)for name in ['ordinary_skill_result.json','summary.json','standing_trace.npz','native_states.npz','cloth_states.npz','g1_safety_scene.usd','proprio_200hz/index.json','cloth_guard_200hz/contract.json']if(run/name).exists()}
        compact.append(r)
    training=OUT/'diagonal_task_reference_ppo_v49'
    legacy=OUT/'diagonal_task_reference_ppo_v48'
    for name in ['REWARD_GATE_ISOLATION_V49.json','TIMING_CORRECTION_V1.json']:
        if(legacy/name).exists():shutil.copyfile(legacy/name,destination/name)
    for path in [*training.glob('TRAINING_MANIFEST*.json'),*training.glob('failure_preserved*.json'),*[training/name for name in ['LATEST.json','WORKER_READINESS.json','PAIRING_AUDIT.json','POLICY_LOADING_PARITY.json','BOOTSTRAP_PROVENANCE.json','TIMING_CORRECTION_V1.json']]]:
        if path.exists():shutil.copyfile(path,destination/('v49_'+path.name))
    for path in (OUT/'videos').glob('2[01]*_audited.json'):shutil.copyfile(path,destination/path.name)
    ledger=read(OUT/'budget_ledger.json');events=[e for e in ledger['events']if e.get('ordinary_version',0)>=47]
    write(destination/'BUDGET_APPEND_EVIDENCE.json',dict(full_ledger_path=str(OUT/'budget_ledger.json'),full_ledger_sha256_at_snapshot=sha(OUT/'budget_ledger.json'),events=events,legacy_ledger_not_reset=True))
    for name in ['diagonal_v48_install_receipt.json','ordinary_diagonal_video_request_v47.json','ordinary_diagonal_request_v47.json']:
        path=OUT/name
        if path.exists():shutil.copyfile(path,destination/name)
    baseline=read(REP/'ORDINARY_SKILLS_PROVENANCE.json')['preexisting_scene_files_sha256'];changed=[name for name,digest in baseline.items()if sha(Path(name))!=digest]
    state=dict(schema='SIM5090_DIAGONAL_SKILL_RECOVERABLE_CHECKPOINT_V1',utc=now(),actual_completed_runs=len(compact),actual_physics_steps=sum(r['physics_steps']for r in compact),actual_baseline_V47_runs=sum(r['id'].startswith('ordinary_v47')for r in compact),actual_training_rollouts_completed=sum(r['id'].startswith(('ordinary_v48','ordinary_v49'))for r in compact),current_job=queue.get('current_job'),remaining_registered_jobs=queue.get('remaining_jobs'),queue_status=queue['status'],training=read(training/'TRAINING_STATE.json'),videos=results['videos'],trials=compact,frozen_FALCON_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),changed_original_scene_files_since_inherited_baseline=changed,raw_trials_and_models_preserved=True,research_complete=False,skill_frozen=False)
    if(legacy/'TIMING_CORRECTION_V1.json').exists():state['training']['independent_timing_correction']=read(legacy/'TIMING_CORRECTION_V1.json')
    if(legacy/'REWARD_GATE_ISOLATION_V49.json').exists():state['legacy_reward_gate_isolation']=read(legacy/'REWARD_GATE_ISOLATION_V49.json')
    if queue.get('current_job'):
        current=OUT/'ordinary_skills_queue'/queue['current_job']
        for filename,key in [('ordinary_progress.json','current_native_progress'),('task_residual_action.json','current_saved_policy_action')]:
            if(current/filename).exists():state[key]=read(current/filename)
    write(REP/'DIAGONAL_SKILL_CHECKPOINT.json',state)
    print('SAVED_REAL_CHECKPOINT',state['actual_completed_runs'],state['actual_physics_steps'],state['current_job'])

if __name__=='__main__':main()
