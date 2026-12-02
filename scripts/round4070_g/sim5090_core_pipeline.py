"""Persistent implemented Core-v1 acquisition -> reference audit -> training.

Uses the existing append-only ordinary budget and single-Kit worker, not a new
physics scheduler. It never retries an already disposed task ID. Confirmation
families are reserved before outcomes and are not opened for method selection.
"""
import copy,fcntl,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from run_sim5090_core_research import ROOT,BASE,OUT,REP,queue,preflight
from run_sim5090_v1 import read,write,sha
from sim5090_core_dataset import update,assemble
from sim5090_core_rules import run as run_rules


def status(name,**kw):
    write(OUT/'PROGRESS_CHECKPOINT.json',dict(schema='SIM5090_CORE_V1_PROGRESS',status=name,pid=os.getpid(),heartbeat_utc=queue.now(),research_complete=False,**kw))

def ingest():
    records=update();cohort=assemble();run_rules()
    from sim5090_core_report import snapshot
    snapshot()
    node=Path('/home/ivy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node')
    if node.exists():
        subprocess.run([str(node),str(ROOT/'scripts/round4070_g/build_sim5090_core_coverage.mjs')],cwd=ROOT,stdout=subprocess.DEVNULL,check=True,timeout=90)
    steps=0;success=0;errors={}
    for row in records:
        p=Path(row['run'])/'ordinary_skill_result.json'
        if not p.exists():continue
        r=read(p);steps+=r.get('native_steps',0)
        if r.get('acceptance',{}).get('ordinary_probe')and not(r.get('physical_error')or r.get('technical_error')or r.get('failures')):success+=1
        reason=r.get('physical_error')or r.get('technical_error')
        if reason:errors[reason]=errors.get(reason,0)+1
    return dict(native_runs=sum((Path(x['run'])/'run_config.json').exists()for x in records),native_steps=steps,
        accepted_standing_probes=success,supervised_episodes=len(cohort['episodes']),groups=cohort['group_counts'],counts=cohort['side_label_counts'],failure_reasons=errors,actual_Y_now=0,closed_loop_model_runs=0)

def build_family(draw,role):
    """Every draw changes physical material/width, all matched walls share a role."""
    rng=np.random.default_rng(4070900+draw)
    cat=read(OUT/'job_catalog_v1.json');base_job=read(OUT/'prepared_jobs_v1.json')['jobs'][0]
    protocol=read(OUT/'protocols/ordinary_core_v1r2_pilot250_BI_B_WALL_NOWALL_reference_left.json')
    source=read(OUT/'configs/pilot250_BI_B_WALL_NOWALL.json');jobs=[];records=[]
    # A real draw, not solver order or an initial seed as a fake configuration.
    mass=float(rng.uniform(.21,.30));width=float(rng.uniform(1.25,1.55));damping=float(rng.uniform(.04,.07));mu=float(rng.uniform(.40,.60))
    family=f'core_draw{draw:03d}_rgbdv2'
    cohort=read(OUT/'cohort_v1.json');validated={e['scene_id']for e in cohort['episodes']}
    audit=read(OUT/'run_audit_v1.json')['jobs']
    isolated=set()
    for sid in validated|{'BI_B_WALL_NOWALL'}:
        for branch in ('probe','reference_left','reference_right'):
            recent=[r for r in audit if r['id'].startswith('ordinary_core_v1_core_draw')and r['scene_id']==sid and r['role']==branch and r['status']!='NOT_RUN'][-2:]
            if len(recent)==2 and all(r['status']=='TECHNICALLY_BLOCKED'for r in recent)and str(recent[0].get('technical_reason'))==str(recent[1].get('technical_reason')):isolated.add((sid,branch))
    isolation=[]
    for sid,gap in [('BI_B_WALL_NOWALL',None),('BI_B_WALL_02CM',.02),('BI_B_WALL_04CM',.04),('BI_B_WALL_06CM',.06)]:
        if gap is not None and sid not in validated:
            isolation.append(dict(scene_id=sid,reason='No clean baseline independent blocking reference; do not scale a failed condition.'));continue
        asset=copy.deepcopy(source);s=asset['scene_config'];asset['scene_id']=s['scene_id']=sid
        s['geometry']['width_m']=width;s['physics'].update(density_kg_m3=mass/s['physics']['thickness_m'],damping=damping,static_friction=mu,dynamic_friction=mu*.8)
        s['wall']=None if gap is None else dict(bottom_z_m=0.,center_y_m=0.,fixed=True,height_m=2.02,initial_gap_m=gap,thickness_m=.04,width_m=width)
        s.pop('physical_config_id',None)
        cfgid=queue.digest(s)[:16];asset['physical_config_id']=s['physical_config_id']=cfgid
        asset['core_provenance'].update(matched_family=family,split=role,parent_scene_id=sid,physical_draw_seed=4070900+draw)
        asset['core_material'].update(areal_mass_kg_m2=mass,width_m=width,nominal_total_sheet_mass_kg=mass*width*s['geometry']['height_m'])
        path=OUT/'configs'/f'{family}_{sid}.json';write(path,asset)
        roles=['reference_left','reference_right','probe']if gap is None else['probe']
        roles=[r for r in roles if(sid,r)not in isolated]
        for seed in (7362,7363):
            for branch in roles:
                p=copy.deepcopy(protocol);p.update(core_role='probe'if branch=='probe'else'reference_pass',core_rgbd_approach=True,passage_side='center'if branch=='probe'else branch.split('_')[1],core_dock_stand_off_m=.425)
                name=f'ordinary_core_v1_{family}_{sid}_{branch}_s{seed}';pp=OUT/'protocols'/f'{name}.json';write(pp,p)
                j=copy.deepcopy(base_job);j.update(id=name,scene_config=str(path),standing_protocol=str(pp),episode_s=175.,seed=seed,cloth_stand_off_m=1.1,side='right'if branch=='probe'else branch.split('_')[1])
                jobs.append(j);records.append(dict(id=name,name=family,path=str(path),scene_id=sid,physical_config_id=cfgid,matched_family=family,split=role,seed=seed,role=branch,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),common_initial_replay=True,mid_contact_restore=False,acquisition_contract='MATCHED_ALL_RGBD_V2'))
    write(OUT/'condition_isolation.json',dict(no_unrepaired_repeated_tasks=True,unvalidated_baselines=isolation,repeated_condition_failures=[dict(scene_id=s,branch=b)for s,b in sorted(isolated)]))
    return jobs,records

def run_pipeline():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'core_pipeline.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last_signature=None
        while True:
            cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');signature=(len(cp['completed']),cp.get('status'))
            if signature!=last_signature:
                summary=ingest();last_signature=signature
            status('RUNNING'if cp.get('current_job')else'WAITING_TASK_BOUNDARY',ordinary_manifest=cp.get('manifest'),current_task=cp.get('current_job'),ordinary_queue_status=cp['status'],**summary)
            if cp.get('current_job')or not queue.kit_available():time.sleep(10);continue
            try:
                with queue.queue_lock():pass
            except BlockingIOError:time.sleep(10);continue
            latest=queue.versions()[-1]
            if (cp['status']=='PREFLIGHT_STOP_NO_NATIVE_CHARGE'
                    and Path(cp['manifest'])!=Path(latest)
                    and read(latest).get('repair_reason')):
                # A genuine registered source repair supersedes the old
                # preflight stop. The queue still verifies every current hash
                # and never retries the disposed old ID.
                status('RUNNING',stage='REGISTERED_SOURCE_REPAIR',**summary)
                queue.run_queue(latest,recover=True);continue
            if cp['status']in ('ZERO_STEP_CIRCUIT_BREAKER','GLOBAL_RESOURCE_STOP','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):
                status('TECHNICALLY_BLOCKED',reason=cp['status'],remaining=cp.get('remaining_jobs'),**summary);return
            # Reuse existing registered pending IDs before generating anything new.
            disposed={r['id']for r in cp['completed']}
            registered_pending=[j['id']for j in read(latest)['jobs']if j['id']not in disposed]
            if registered_pending:
                status('RUNNING',stage='REGISTERED_PENDING',**summary)
                queue.run_queue(latest,recover=True);continue
            status('RUNNING',stage='POSTPROCESS_AND_TRAIN',**summary)
            env=os.environ.copy();env['PYTHONPATH']='.:scripts/round4070_g';env['OPENBLAS_NUM_THREADS']='1'
            if not(OUT/'response_smoke_v1/result.json').exists():
                subprocess.run([sys.executable,str(ROOT/'scripts/round4070_g/train_sim5090_core.py'),'--response-smoke'],env=env,cwd=ROOT,check=True,timeout=600)
            subprocess.run([sys.executable,str(ROOT/'scripts/round4070_g/train_sim5090_core.py')],env=env,cwd=ROOT,check=True,timeout=14000)
            cohort=read(OUT/'cohort_v1.json');actual_ref=sum(any(v==1 for v in e['labels'].values())for e in cohort['episodes']);actual_block=sum(any(v==0 for v in e['labels'].values())for e in cohort['episodes'])
            if not(actual_ref and actual_block):
                status('TECHNICALLY_BLOCKED',reason='No independent PASS and BLOCKED references after implemented pilot. Do not scale failed executor or synthesize labels.',**summary);return
            draws=read(OUT/'draw_registry.json')if(OUT/'draw_registry.json').exists()else dict(draws=[])
            # A milestone is not a task cap. Never expand a repeatedly failing
            # condition without a material repair; independent valid families
            # continue through the same physical budget ledger.
            fits=OUT/'training_status.json'
            if fits.exists()and read(fits).get('status')=='RESOURCE_YIELD_RESUMABLE':
                status('RESOURCE_YIELD_RESUMABLE',stage='TRAINING_RESUME',**summary);time.sleep(10);continue
            if fits.exists()and read(fits).get('status')=='COMPLETED':
                from evaluate_sim5090_core import evaluate
                training=OUT/'training'/read(fits)['cohort_sha256']
                write(OUT/'evaluation_status.json',evaluate(training))
            draw=len(draws['draws'])+1
            active_draws=[d for d in draws['draws']if not d.get('cancelled_before_native')]
            role=['train','validation','calibration','test','confirmation'][(len(active_draws)//2)%5]
            jobs,records=build_family(draw,role)
            if not jobs:
                status('TECHNICALLY_BLOCKED',reason='No technically validated physical family available for a new draw',**summary);return
            for j in jobs:preflight(j)
            m=queue.register(jobs,f'CORE_V1 rolling physical draw {draw}: actual mass/width/friction/damping; paired no/2/4/6cm walls; role {role}; two initial-condition repeats, not independent configurations',rolling=True)
            cat=read(OUT/'job_catalog_v1.json');cat['jobs']+=records;write(OUT/'job_catalog_v1.json',cat)
            draws['draws'].append(dict(draw=draw,role=role,manifest=m['manifest_path'],physical_configs=len({r['physical_config_id']for r in records}),native_tasks=len(jobs),registered_utc=queue.now()));write(OUT/'draw_registry.json',draws)
            write(OUT/'active_queue.json',dict(manifest=m['manifest_path'],stage=f'DRAW_{draw}'))
            queue.run_queue(m['manifest_path'],recover=True)
