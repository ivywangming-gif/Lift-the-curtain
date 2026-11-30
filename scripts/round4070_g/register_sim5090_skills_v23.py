"""Append paired controls and technically gated contact/RGB-D tasks to V22."""
from datetime import datetime,timezone
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha


def register():
    target=OUT/'skill_queue_v23.json'
    if target.exists():return read(target)
    prior=OUT/'skill_queue_v22.json';manifest=read(prior)
    assets=ROOT/'external_inputs/rgbd_models_v1/MODEL_MANIFEST.json'
    if not assets.exists():raise RuntimeError('Pinned vision download/hash verification not complete')
    asset_record=read(assets)
    for model in asset_record['models']:
        if sha(__import__('pathlib').Path(model['path'])/'model.safetensors')!=model['official_weight_sha256']:
            raise RuntimeError('Actual local vision weight hash changed')
    snapshot=OUT/'queue_sources_v23';snapshot.mkdir(exist_ok=False)
    names=('sim5090_falcon_skills.py','sim5090_falcon_skill_model.py','sim5090_falcon_foundation.py',
           'sim5090_falcon_foundation_contact.py','sim5090_falcon_cloth_skills.py','sim5090_falcon_rgbd_skills.py',
           'sim5090_opening_reward.py','analyze_sim5090_falcon_skills.py','analyze_sim5090_foundation.py')
    for name in names:(snapshot/name).write_bytes((HERE/name).read_bytes())
    (snapshot/'rgbd_skill_targets.py').write_bytes((ROOT/'lift_curtain/perception/rgbd_skill_targets.py').read_bytes())
    config=read(ROOT/'configs/sim5090_skills/rgbd_sim_replaceable_v2.json')
    write(snapshot/'rgbd_sim_replaceable_v2.json',config)
    write(snapshot/'vision_asset_manifest.json',asset_record)
    sources={str(p.relative_to(ROOT)):sha(p) for p in snapshot.iterdir() if p.is_file()}
    base=next(dict(j) for j in manifest['jobs'] if j['id']=='foundation_v22_joint_pilot8_eval')
    for key in ('id','checkpoint'):base.pop(key,None)
    jobs=[]
    jobs.append(dict(base,id='foundation_v23_original_motion_paired'))
    jobs.append(dict(base,id='foundation_v23_original_varied_force_paired',foundation_level=3,perturbation_n=3.))
    checkpoint=str(OUT/'queue/foundation_v22_joint_varied_force192/checkpoint_000192.pt')
    motion_gate=manifest['foundation_gate_job_ids']
    contact_ids=[]
    for kind,seed,mass in (('normal',6300,1.),('normal',6301,.97),('heavy',6302,1.),('rigid',6303,1.)):
        name=f'foundation_v23_contact_{kind}_{seed}';contact_ids.append(name)
        jobs.append(dict(base,id=name,task='foundation_contact',foundation_contact=kind,mode='eval',
            num_envs=1,seed=seed,robot_mass_scale=mass,foundation_level=0,perturbation_n=0.,
            episode_s=42,checkpoint=checkpoint,cloth_stand_off_m=.49,swept_width_m=.76,
            requires_foundation_jobs=motion_gate,capture_native_stack=True))
    for side,seed in (('right',6400),('left',6401)):
        name=f'rgbd_v23_{side}_pilot16'
        common=dict(base,task='rgbd_cloth',num_envs=1,seed=seed,side=side,episode_s=48,
            foundation_level=0,perturbation_n=0.,cloth_stand_off_m=.65,swept_width_m=.76,
            rgbd_config=str(snapshot/'rgbd_sim_replaceable_v2.json'),
            requires_foundation_jobs=motion_gate,requires_contact_jobs=contact_ids,requires_rgbd_assets=True,
            stage1_checkpoint=checkpoint,upper_residual_bound=.30,actor_learning_rate=1.e-6,
            cloth_reward_version='progress_v2',capture_native_stack=True)
        jobs.append(dict(common,id=name,mode='train',checkpoint=checkpoint,weights_only_warmstart=True,updates=16,rollout=128))
        jobs.append(dict(common,id=name+'_eval',mode='eval',checkpoint=str(OUT/'queue'/name/'checkpoint_000016.pt')))
    # Pending quality evaluations get an actual native crash stack if needed.
    for job in manifest['jobs']:
        if job['id'] in motion_gate:job['capture_native_stack']=True
    manifest.update(schema='SIM5090_FALCON_SKILL_QUEUE_V23',revision_utc=datetime.now(timezone.utc).isoformat(),
        supersedes_manifest_sha256=sha(prior),source_snapshot=str(snapshot),sources=sources,
        adaptation='Same finite Stage1 curriculum; append exact-reference paired controls, four isolated native hold/STOP/retract evaluations, then two16update RGBD pilots only after actual motion+contact gates. Zero-initialized21input expansion of originalMLPs, original frozen actors retained. No formal supervision or traversability models.',
        actual_stage1_gate_report=str(OUT/'stage1_foundation_v23_gate.json'),
        stage2_gate_is='All independent foundation and native contact capability results, matching policy SHA256; never signatures or successful process exit',
        new_native_invocations=10,new_training_updates=32)
    manifest['jobs']+=jobs
    # V22 already registered16 extra launches and kept the1472-update cap.
    # Across V22+V23: at most20 new native jobs and224 updates, exactly within
    # the residual allowance. No second increment and no historic reset.
    ledger=read(OUT/'budget_ledger.json')['events'][-1]
    used_before=ledger['used_native_invocations_before_increment']
    if used_before+20>ledger['new_total_native_invocations'] or ledger['used_training_updates_before_increment']+224>ledger['new_total_training_updates']:
        raise RuntimeError('V23 finite tasks exceed registered remaining budget')
    write(target,manifest)
    return manifest


if __name__=='__main__':
    m=register();print(m['schema'],m['source_snapshot'])
