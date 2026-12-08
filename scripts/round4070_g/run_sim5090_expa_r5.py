"""R5 gap-driven two-candidate campaign. Append-only jobs, one existing Kit lock.

Every round audits actual evidence, creates only unmet reference/pair tasks,
trains only two candidates in substantial batches, calibrates on held-out data,
then evaluates common panels. Exhausted local faults are explicit blockers.
"""
import argparse,copy,fcntl,json,os,subprocess,sys,threading,time
from pathlib import Path
from collections import Counter
import numpy as np
from run_sim5090_core_v4_experiment_a import A,BASE,V,ROOT,REP,SCENES,pair,immutable,queue,preflight,read,write,sha
from sim5090_expa_registry import identities,validate_partitions,REVISION

D=A/'final_r5';R=REP/'experiment_a';REV='EXPA_R5_FINAL_V1'
REQUEST=Path('/home/ivy/.codex/attachments/c799989f-17fb-4da1-84b9-38aeb267791d/Pasted text.txt')
METHODS=('Causal-TCN','R2-M')

def state(status,**kw):
    write(D/'CHECKPOINT.json',dict(utc=queue.now(),status=status,coordinator_pid=os.getpid(),research_complete=False,**kw))

def heartbeat():
    while True:
        try:
            c=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
            write(D/'HEARTBEAT.json',dict(utc=queue.now(),coordinator_pid=os.getpid(),worker_pid=c.get('worker_pid'),
                task=c.get('current_job'),native_physics_steps=c.get('native_physics_steps'),queue_status=c.get('status')))
        except (OSError,ValueError):pass
        time.sleep(15)

def done():return {x['id']:x for x in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']}

def catalog():return read(D/'CATALOG.json')['jobs'] if (D/'CATALOG.json').exists() else []

def plan():
    path=D/'FINAL_COMPARISON_REGISTRATION.json'
    if path.exists():return read(path)
    # Split ranges are fixed independently of outcomes. New physical families
    # are never rebranded old Test/Confirmation families.
    d=dict(revision=REV,request=dict(path=str(REQUEST),sha256=sha(REQUEST)),methods=list(METHODS),
        scenes=[dict(family=f,scene_id=s) for f,s,_ in SCENES],split_configurations={'train':5,'validation':2,'calibration':3,'test':5,'confirmation':5},
        seed=5090501,maximum_advance_s=5.5,hold_s=.3,reference_speed_mps=.05,
        TCN_history_repair='127-frame/6.3s receptive field; old31-frame model preserved',
        early_block_phases=['ADVANCE','HOLD'],early_pass=False,full_budget_pass_threshold=.5,
        threshold_grid=[.01,.03,.05,.1,.2],persistence_updates=3,minimum_decision_s=.5,
        candidate_selection='Validation paired balanced P/B task success first; B active decisions/time second; simpler deployment if unresolved tie; no test tuning',
        physical_families_are_sampling_unit=True,old_test_development_only=True,
        no_new_PPO=True,no_other_models=True,no_bypass=True,native_budget='capacity for concrete registered rolling tasks; historical ledger preserved',
        final_confirmation_requires_valid_all_nine_scenes=True,
        randomization_status='bounded simulation assumptions; physical native readback required; no claim of G1 hardware calibration',
        appearance='native cloth diffuse/roughness and light color/intensity; causal exposure/RGB/depth noise and small intrinsic scale error',
        not_implemented_visual_variants=['texture_patterns','decorations','camera_extrinsic_error','sensor_delay'],
        robot_noise_not_hardware_calibrated=True)
    immutable(path,d);return d

def design(counts=None,starts=None):
    cfg=plan();rows=[]
    for split,original_n in cfg['split_configurations'].items():
        n=(counts or {}).get(split,original_n)
        start=(starts or {}).get(split,0)
        for k in range(start,start+n):
            rng=np.random.default_rng(int(queue.digest([cfg['seed'],split,k])[:12],16))
            common=dict(family=f'expa_r5_{split}_{k:03d}_outer',split=split,
                width_m=float(rng.uniform(1.22,1.58)),damping=float(rng.uniform(.045,.06)),static_friction=float(rng.uniform(.44,.54)))
            visual=dict(seed=int(rng.integers(10000,999999)),cloth_rgb=rng.uniform(.25,.85,3).tolist(),roughness=float(rng.uniform(.65,.9)),
                light_intensity=float(rng.uniform(1500,2100)),light_rgb=rng.uniform(.85,1.,3).tolist(),exposure=float(rng.uniform(.95,1.05)),
                rgb_noise_std=1.,depth_noise_std_m=.001,depth_dropout=.002,focal_scale=float(rng.uniform(.998,1.002)))
            physical=dict(stretch_scale=float(rng.uniform(.9,1.1)),bend_scale=float(rng.uniform(.9,1.1)),
                thickness_scale=float(rng.uniform(.95,1.05)),pleat_amplitude_m=float(rng.uniform(.001,.004)),
                ankle_hem_m=float(rng.uniform(.02,.04)))
            for f,sid,mass in SCENES:
                m=float(rng.uniform(.22,.29) if f!='S2' else rng.uniform(.32,.39))
                # Light cloth and hidden walls share exact outer properties.
                if f in ('S1','S4','S5','S6'):m=.225+.012*(k%5)+.0001*(k//5%20)+.001*list(cfg['split_configurations']).index(split)
                rows.append(dict(scene=f,scene_id=sid,split=split,index=k,outer=common,visual=visual,
                    physical=physical,mass=m,seed=8500+100*list(cfg['split_configurations']).index(split)+k,
                    mode='rgbd' if k%2==1 or split in ('test','confirmation') else 'controlled'))
    return rows

def build(row,method='REFERENCE',frozen=None):
    f=row['scene'];outer=copy.deepcopy(row['outer']);phy=row['physical']
    if f not in ('S1','S4','S5','S6'):outer['family']+='_'+f
    overrides={'geometry':dict(bottom_z_m=phy['ankle_hem_m'],height_m=2.02-phy['ankle_hem_m'],pleat_amplitude_m=phy['pleat_amplitude_m'])}
    if f=='S9':overrides['topology']=dict(rail_jamb_height_m=2.,rail_viscous_damping_ns_m=2.+.15*(row['index']%5),rail_resistance_force_limit_n=1.,rail_limit_m=.28+.005*(row['index']%5))
    j,i=pair(f,row['scene_id'],row['mass'],'REFERENCE',row['seed'],outer,
        adapter='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1' if f in ('S7','S8') else None,
        passage_leg_s=50. if row.get('execution_revision')=='R5_EXISTING_ROUTE_50S_REPAIR_V1' else None,
        registry_revision=REVISION,alignment_revision='EXPA_CONTROLLED_STATIONARY_ALIGNMENT_V2',scene_overrides=overrides)
    p=read(j['standing_protocol']);asset=copy.deepcopy(read(j['scene_config']));scene=asset['scene_config'];ph=scene['physics']
    if scene['geometry']['kind']=='surface':
        oldareal=ph['density_kg_m3']*ph['thickness_m'];ph['thickness_m']*=phy['thickness_scale'];ph['density_kg_m3']=oldareal/ph['thickness_m']
        ph['stretch_stiffness']*=phy['stretch_scale'];ph['bend_stiffness']*=phy['bend_scale']
        if f in ('S7','S8'):ph['density_kg_m3']*=.9+.05*(row['index']%5)
        if f=='S7':
            # The existing six-strip proxy must span the randomized aperture;
            # changing only its parent width would leave old strip placement.
            old_span=max(s['center_y_m']+s['width_m']/2 for s in scene['sheets'])-min(s['center_y_m']-s['width_m']/2 for s in scene['sheets'])
            scale=outer['width_m']/old_span
            for sheet in scene['sheets']:
                sheet['center_y_m']*=scale;sheet['width_m']*=scale
        if f=='S8':scene['geometry']['net_hole_period']=2+row['index']%2
    # Only actually supported builder fields are randomized. No solver-seed
    # trick is counted as an independent material configuration.
    scene.pop('physical_config_id',None);cfgid=queue.digest(scene)[:16];scene['physical_config_id']=asset['physical_config_id']=cfgid
    asset['r5_material_proxy']=f in ('S7','S8','S9')
    if f in ('S7','S8','S9'):
        asset.setdefault('core_material',{}).update(source_physics_preserved=False,
            source_base_then_bounded_R5_physical_DR=True,material_calibrated=False)
    cp=D/'configs'/f'{f}_{cfgid}.json'
    if cp.exists() and read(cp)!=asset:cp=cp.with_name(cp.stem+'_file_'+queue.digest(asset)[:12]+'.json')
    immutable(cp,asset)
    tagparts=[row,method,'INIT_STANDOFF_RANGE_V2',None if frozen is None else frozen['cohort_sha256']]
    if row['index']>0:tagparts.append('R5_NATIVE_STRIPES_ENVIRONMENT_V2')
    tag=queue.digest(tagparts)[:20]
    task=f'expa_r5_{row["split"]}_{f}_{method.replace("-","_")}_{tag}'
    p.update(expa_r5_revision=REV,advance_budget_s=5.5,hold_s=.3,core_v4_first_response_hold_grace_s=.2,
        expa_reference_response_revision='EXPA_R4_EARLY_REFERENCE_HOLD_V1',
        independent_reference_capture_policy='EXPA_R5_INDEPENDENT_REFERENCE_V1',
        r5_domain_randomization=dict(visual=row['visual'],physical=row['physical'],simulation_assumptions=True),
        core_rgbd_approach=row['mode']=='rgbd',r5_initialization_mode=row['mode'],r5_two_model_only=True)
    p.pop('core_online_controller',None)
    if row['index']>0:p['r5_native_appearance_revision']='R5_NATIVE_STRIPES_ENVIRONMENT_V2'
    # A far initialization is an authored task start, never a deployment pose
    # measurement. Docking thereafter is real camera + foot odometry feedback.
    init=copy.deepcopy(read(j['initial_pose']));init['r5_initialization_assumption']=True
    dock_offset=.003*(row['index']%3)
    # Foundation.reset authors x from cloth_stand_off_m, not root_state[0].
    # Keep the recorded root byte as provenance; perturb the real task input.
    init['r5_standoff_offset_m']=dock_offset
    if row.get('r2m_final_dr'):
        from scipy.spatial.transform import Rotation
        dr=row['r2m_final_dr'];root=np.asarray(init['root_state'],dtype=float)
        rotation=Rotation.from_euler('z',dr['initial_yaw_rad'])*Rotation.from_quat(root[[4,5,6,3]])
        root[[4,5,6,3]]=rotation.as_quat();init['root_state']=root.tolist()
        init['q']=(np.asarray(init['q'])+np.asarray(dr['initial_joint_offset_rad'])).tolist()
        init['r2m_final_dr']=dr
        p['r2m_final_dr']=dr
        if row.get('alignment_readiness_revision'):
            p['core_alignment_readiness_revision']=row['alignment_readiness_revision']
    initial=D/'initial'/f'{tag}.json';immutable(initial,init)
    if method!='REFERENCE':
        results=read(Path(frozen['training_dir'])/'results.json');fit=next(x for x in results['selected'] if x['method']==method and x['seed']==frozen['seed'])
        selected=read(frozen['policy_path'])['selected'][method]
        p['core_online_controller']=dict(kind=method,method=method,comparison_name=method,seed=frozen['seed'],
            model_implementation='EXPA_R5_FINAL_TWO_CANDIDATES_V1',training_dir=frozen['training_dir'],
            training_manifest_sha256=sha(Path(frozen['training_dir'])/'frozen_training_manifest.json'),
            training_results_sha256=sha(Path(frozen['training_dir'])/'results.json'),cohort_sha256=frozen['cohort_sha256'],
            checkpoint_sha256=fit['checkpoint_sha256'],block_probability_threshold=selected['block_threshold'],
            budget_pass_probability_threshold=.5,persistence_updates=3,minimum_decision_s=.5,early_block_enabled=True,
            decision_source_schema='EXPERIMENT_A_V1',status='R5_CALIBRATED_DEVELOPMENT_NOT_RISK_CERTIFIED')
    pp=D/'protocols'/f'{task}.json';immutable(pp,p)
    j.update(id=task,scene_config=str(cp),standing_protocol=str(pp),initial_pose=str(initial),episode_s=160.,
        cloth_stand_off_m=float(j['cloth_stand_off_m']+(.65 if row['mode']=='rgbd' else 0.)+dock_offset),controlled_initialization=row['mode']=='controlled')
    if row.get('r2m_final_dr'):
        j['robot_mass_scale']=row['r2m_final_dr']['robot_mass_scale']
    i.update(id=task,run=str(BASE/'ordinary_skills_queue'/task),protocol=str(pp),scene_config=str(cp),physical_config_id=cfgid,
        protocol_revision=REV,acquisition_contract=REV,method=method,role='reference' if method=='REFERENCE' else 'online',
        initialization_adapter='R5_'+row['mode'],r5_design=row,r5_max_advance_s=5.5,file_identity=queue.digest(asset),**identities(scene))
    i['physical_parameters'].update(actual_authored_areal_kg_m2=ph['density_kg_m3']*ph['thickness_m'],
        thickness_m=ph['thickness_m'],stretch_stiffness=ph['stretch_stiffness'],bend_stiffness=ph['bend_stiffness'])
    return j,i

def run_task(j,i):
    if i['id'] in done():return
    c=catalog()
    if i['id'] not in {x['id'] for x in c}:
        preflight(j);validate_partitions(c+[i],read)
        selected_only=bool(i.get('input_revision') or i.get('r5_design',{}).get('r2m_final_dr'))
        owner=ROOT.parent.parent/'.codex/attachments/183b2aca-4d1c-4054-b2bd-a4a44104e3c4/Pasted text.txt' if selected_only else REQUEST
        reg=queue.register([j],f'{"R2-M selected-only development" if selected_only else "R5 TCN/R2-M"} gap task; owner {owner}',repair_reason='R5 explicit full history, native appearance, one-way B and independent labels/return records; protections unchanged',rolling=True)
        c.append(i);write(D/'CATALOG.json',dict(jobs=c));immutable(D/'registrations'/f'{i["id"]}.json',dict(manifest=reg['manifest_path']))
    else:reg=read(D/'registrations'/f'{i["id"]}.json')
    state('RUNNING_ACTUAL_ISAAC',task=i['id'],method=i['method'],scene=i['scene_family'])
    queue.run_queue(reg['manifest_path'] if 'manifest_path' in reg else reg['manifest'],recover=True,max_jobs=1)
    cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
    if cp.get('boundary_stop_requested') or cp['status'] in ('GLOBAL_RESOURCE_STOP','ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):
        raise RuntimeError(cp['status'])

def audit(item, history_destination=None):
    from sim5090_core_v4_dataset import causal_history,scene_binding,raw_probe_return,wall_coverage,cloth_interaction
    from sim5090_core_dataset import _passage_proof
    from report_sim5090_experiment_a import rigid_return_audit
    run=Path(item['run']);raw=read(run/'ordinary_skill_result.json');out=dict(id=item['id'],label=-1,reason='NO_VALID_INDEPENDENT_REFERENCE',return_success=False)
    if raw.get('physical_error') or raw.get('technical_error'):
        out['reason']=raw.get('physical_error') or raw.get('technical_error');return out
    h=causal_history(item,history_destination or D/'histories');scene,binding=scene_binding(item,run)
    ret=rigid_return_audit(run,h) if scene['geometry']['kind']=='rigid_board' else raw_probe_return(run,h,True)
    out.update(history=h,scene_binding=binding,return_audit=ret,return_success=ret['valid'])
    passage=_passage_proof(run)
    if passage:out.update(label=1,reason='INDEPENDENT_FULL_BODY_3M_RELEASE',passage=passage);return out
    if not (scene.get('wall') or {}).get('fixed'):return out
    p=read(item['protocol']);coverage=wall_coverage(scene,p,item['reference_protocol'],run,h)
    initial=read(run/'core_initial_rigid_clearance.json')
    if scene['geometry']['kind']=='rigid_board':
        # Native fixed barrier spanning the full direct path: truth independent
        # of classifier and failed locomotion. Return success is separate.
        from audit_sim5090_expa_hidden_geometry import wall_geometry
        geo=wall_geometry(run)
        from sim5090_core_v4_dataset import load_chunks
        from audit_sim5090_expa_hidden_geometry import hands,LIB
        _,legal,_=load_chunks(run,'legal_proprio_200hz')
        active=np.flatnonzero(np.isin(legal['phase'],['ADVANCE','HOLD']));library=read(LIB)
        prox=False;min_gap=None;response=0.
        if len(active) and 'front_x_m' in geo:
            with np.load(run/'standing_trace.npz') as z:
                # These arrays share exact 200Hz step IDs, without interpolation.
                if not np.array_equal(z['step'],legal['step']):raise ValueError('R5_RIGID_NATIVE_LEGAL_TIME_MISMATCH')
                gaps=[]
                for at in active[::4]:
                    vertices=hands(dict(body_pos=z['body_pos'][at],body_quat=z['body_quat'][at]),library)
                    gaps.append([geo['front_x_m']-float(v[:,0].max()) for v in vertices])
                gaps=np.asarray(gaps);min_gap=float(gaps.min());prox=bool(np.any((gaps<=.01)&(gaps>=-.005)))
            names=read(run/'legal_proprio_200hz/index.json')['joint_names']
            js=[j for j,n in enumerate(names) if any(k in n for k in ('shoulder','elbow','wrist'))]
            err=np.sqrt(np.mean((legal['q_cmd'][:,js]-legal['q'][:,js])**2,axis=1))
            before=(legal['time']<legal['time'][active[0]])&(legal['time']>=legal['time'][active[0]]-1.)
            response=float(err[active].max()-np.median(err[before])) if before.any() else 0.
        interaction=dict(valid=bool(h.get('probe_complete') and prox and response>=.01),
            mode='NATIVE_EXTRACTED_HAND_SURFACE_PROXIMITY_AND_MEASURED_JOINT_RESPONSE',geometry=geo,
            minimum_hand_front_wall_gap_m=min_gap,tracking_rmse_increase_rad=response,
            exact_cooked_hull_contact_certificate=False,no_contact_callback_assumption=True,
            predeclared_proxy_limits=dict(proximity_m=.01,minimum_gap_m=-.005,tracking_increase_rad=.01))
        contact=read(run/'native_contact_audit.json')
        valid=coverage['valid'] and geo.get('collision_enabled') and initial.get('minimum_native_AABB_gap_m',-1)>=.005 and interaction['valid'] and not contact.get('violations') and not contact.get('ground_failure_events')
    else:
        interaction=cloth_interaction(run,h,diagnostic_speed_only=True)
        if not interaction['valid']:
            from audit_sim5090_expa_face_proximity import audit as face_audit
            face=face_audit(run,h,D/'face_audits');interaction['face_proxy']=face
            interaction['valid']=bool(face.get('valid_proximity_proxy') and interaction.get('cloth_deformation_from_last_preprobe_sample_m',0)>=.01 and interaction.get('preprobe_last_second_motion_m',1)<=.005 and not any(v for k,v in interaction.get('structural_guard_triggers',{}).items() if k!='speed_trigger'))
        valid=coverage['valid'] and interaction['valid'] and initial.get('minimum_native_AABB_gap_m',-1)>=.005
    out.update(coverage=coverage,interaction=interaction)
    if valid:out.update(label=0,reason='R5_INDEPENDENT_NATIVE_BARRIER_AND_VALID_PHYSICAL_HISTORY_RETURN_SEPARATE')
    return out

def refresh():
    cp=done();rows=[];evidence=read(D/'REFERENCE_EVIDENCE.json')['references'] if (D/'REFERENCE_EVIDENCE.json').exists() else []
    proofs={x['id']:x for x in evidence}
    for i in catalog():
        raw=cp.get(i['id'],{})
        if raw and i['role']=='reference' and i['id'] not in proofs:
            from sim5090_r2m_evidence import cached_audit
            proofs[i['id']]=cached_audit(i)
        rows.append(dict(id=i['id'],scene=i['scene_family'],method=i['method'],split=i['split'],physical_config_id=i['physical_config_id'],
            status=raw.get('status','NOT_RUN'),reason=raw.get('reason'),steps=raw.get('native_physics_steps',0),label=proofs.get(i.get('source_independent_reference',i['id']),{}).get('label',-1),run=i['run']))
    write(D/'REFERENCE_EVIDENCE.json',dict(references=list(proofs.values()),model_predictions_never_truth=True))
    write(D/'ACTUAL_TASK_MATRIX.json',dict(utc=queue.now(),rows=rows,statuses=dict(Counter(x['status'] for x in rows)),research_complete=False))
    return rows,proofs

def cohort():
    _,proofs=refresh();es=[]
    for i in catalog():
        # Opt-in repaired exploration has a different stopping contract and a
        # dedicated quality-reviewed collector. Never relabel it as old R5.
        if i.get('repair_revision')=='R2M_EFFECTIVE_PROBE_V2':continue
        e=proofs.get(i['id'],{})
        if e.get('label',-1)<0 or 'history' not in e:continue
        es.append(dict(episode_id=i['id'],split=i['split'],physical_config_id=i['physical_config_id'],physical_family=i['physical_family'],
            scene_id=i['scene_id'],label=e['label'],history=e['history'],protocol_revision=REV,formal_eligible=False,label_evidence=e))
    c=dict(schema='EXPA_R5_LONG_REFERENCE_COHORT',episodes=es,protocol_versions=[REV],history_scope='R5_full_common_budget_5p5s_with_safe_early_motor_hold',
        reference_protocols=['EXPERIMENT_A_RGBD_CENTER_DIRECT_3M_V1'],old_protocols_not_pooled=True,development_only=True)
    write(D/'COHORT.json',c);return c

def train_if_ready(c):
    fit=[e for e in c['episodes'] if e['split'] in ('train','validation')]
    if not all(len({e['physical_family'] for e in fit if e['split']==sp and e['label']==y})>=2 for sp in ('train','validation') for y in (0,1)):return None
    latest=D/'LATEST_TRAINING.json'
    if latest.exists():
        old=read(latest)
        if len(fit)<old.get('labeled_count',0)+12:return old
    c=copy.deepcopy(c);c['episodes']=fit;key=queue.digest(c);p=D/'cohorts'/f'{key}.json';immutable(p,c);out=D/'training'/key
    if not (out/'results.json').exists():
        state('TRAINING_TWO_CANDIDATES',labeled=len(fit),output=str(out))
        with (D/'training.log').open('a') as log:
            subprocess.run([sys.executable,'-u','scripts/round4070_g/train_sim5090_expa_r5.py','--cohort',str(p),'--output',str(out),'--epochs','60'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=14400)
    result=dict(training_dir=str(out),cohort_sha256=sha(p),seed=50900,labeled_count=len(fit))
    write(D/'LATEST_TRAINING.json',result);return result

def initial_development_finished():
    ids={ (i['split'],i['r5_design']['index'],i['scene_family']):i['id'] for i in catalog() if i['method']=='REFERENCE'}
    finished=done()
    rows=read(D/'ACTUAL_TASK_MATRIX.json')['rows']
    return all(ids.get((r['split'],r['index'],r['scene'])) in finished or fused(r,rows) for r in design() if r['split'] in ('train','validation'))

def calibrate(frozen,c,policy_path=None,methods=METHODS):
    import torch
    from sim5090_expa_r5_models import make_model
    es=[e for e in c['episodes'] if e['split']=='calibration']
    if not all(len({e['physical_family'] for e in es if e['label']==y})>=2 for y in (0,1)):return None
    path=Path(policy_path) if policy_path is not None else D/'POLICY_FREEZE.json'
    if path.exists():return dict(frozen,policy_path=str(path))
    result=read(Path(frozen['training_dir'])/'results.json');selected={}
    for method in methods:
        f=next(f for f in result['selected'] if f['method']==method and f['seed']==50900);z=torch.load(f['checkpoint'],map_location='cpu',weights_only=True)
        model=make_model(method,z['feature_names'],z['feature_groups'],z['mean'],z['std'],False);model.load_state_dict(z['model']);model.eval();hist=[]
        for e in es:
            with np.load(e['history']['observations_path']) as a:x=torch.tensor(a['observations']);t=a['timestamps']-a['timestamps'][0]
            with torch.inference_mode():p=model(x[None],torch.tensor([len(x)]))['p_trav'][0].numpy()
            hist.append((e,t,p))
        candidates=[]
        for threshold in plan()['threshold_grid']:
            decisions=[]
            for e,t,p in hist:
                streak=0;choice=bool(p[-1]>=.5);early=False;when=float(t[-1])
                for j in range(len(t)):
                    streak=streak+1 if t[j]>=.5 and p[j]<=threshold else 0
                    if streak>=3:choice=False;early=True;when=float(t[j]);break
                decisions.append((e['label'],choice,when,early))
            fp=sum(y==0 and p for y,p,_,_ in decisions);fn=sum(y==1 and not p for y,p,_,_ in decisions)
            candidates.append(dict(block_threshold=threshold,score=fp*100+fn*10+sum(t for y,p,t,early in decisions if y==0),FP=fp,FN=fn))
        bcount=sum(e['label']==0 for e in es)
        allowed=[x for x in candidates if x['FP']/bcount<=.05]
        if not allowed:
            write(path.with_name(path.stem+'_BLOCKER.json'),dict(method=method,reason='NO_REGISTERED_STOPPING_THRESHOLD_MEETS_EMPIRICAL_FP_TARGET',candidates=candidates,
                action='No Test/Confirmation deployment; additional independent Calibration evidence or specific technical repair required'))
            return None
        selected[method]=min(allowed,key=lambda x:x['score'])
    immutable(path,dict(schema='R5_TRAIN_VALIDATION_MODELS_CALIBRATION_ONLY_BLOCK_POLICY',selected=selected,training=frozen,
        calibration_ids=[e['episode_id'] for e in es],risk_below5_percent_certified=False,no_early_pass=True,test_used=False))
    return dict(frozen,policy_path=str(path))

def fused(row,rows):
    # Scene-wide fuse after two repeated faults; no exploding count of the
    # same known fault across renamed physical configurations.
    modes={i['id']:i['r5_design']['mode'] for i in catalog()}
    failures=[r.get('reason') for r in rows if r['scene']==row['scene'] and modes.get(r['id'])==row['mode'] and r['status'] in ('PHYSICAL_PROTECTION_STOP','TECHNICAL_FAILURE','TASK_INCOMPLETE')]
    return any(n>=2 for n in Counter(failures).values())

def expanded_design():
    rows=design()
    for path in sorted((D/'supplements').glob('*.json')):rows+=read(path)['configurations']
    return rows

def append_route_repairs():
    """One evidence-based route fix, not retries of unchanged PVC timeouts."""
    cp=done();added=False
    for item in catalog():
        if item['scene_family']!='S7' or item['method']!='REFERENCE':continue
        if cp.get(item['id'],{}).get('reason')!='FEEDBACK_LEG_TIME_BUDGET':continue
        if item['r5_design'].get('execution_revision'):continue
        path=D/'supplements'/('route50_'+item['id']+'.json')
        if path.exists():continue
        row=copy.deepcopy(item['r5_design']);row['execution_revision']='R5_EXISTING_ROUTE_50S_REPAIR_V1'
        row['repair_of_task']=item['id']
        immutable(path,dict(utc=queue.now(),configurations=[row],
            reason='Reuse existing registered 50s feedback-route implementation; original35s timeout retained U',
            probe_reference_unchanged=True,new_independent_physical_configuration=False,
            bounded_one_repair_per_source=True))
        added=True
    return added

def append_validation_gap(rows,proofs):
    # Add genuinely new physical families, never extra model architectures or
    # repeated IDs/seeds counted as new physics. Known-fault branches stay fused.
    active=expanded_design();new=[]
    valid_counts={s:len({i['physical_config_id'] for i in catalog() if i['method']=='REFERENCE' and i['split']=='validation' and i['scene_family']==s and proofs.get(i['id'],{}).get('label',-1)>=0}) for s,_,_ in SCENES}
    all_covered=all(n>=5 for n in valid_counts.values())
    for scene,_,_ in SCENES:
        if valid_counts[scene]>=5 and not all_covered:continue
        existing=[r for r in active if r['split']=='validation' and r['scene']==scene]
        if any(r['id'] not in done() for r in catalog() if r['split']=='validation'):return False
        next_index=max((r['index'] for r in existing),default=-1)+1
        for k in range(next_index,next_index+3):
            row=next(r for r in design({'validation':k+1}) if r['split']=='validation' and r['index']==k and r['scene']==scene)
            if not fused(row,rows):new.append(row)
    if not new:return False
    (D/'supplements').mkdir(exist_ok=True);number=len(list((D/'supplements').glob('*.json')))+1
    immutable(D/'supplements'/f'{number:03d}.json',dict(utc=queue.now(),configurations=new,
        reason='Validation panel below five valid configurations/scene or paired uncertainty inconclusive; new physical families only',
        selection_rule_before_results=dict(minimum_valid_configurations_per_scene=5,minimum_balanced_task_success=.8,
            observed_false_pass_max=.05,task_equivalence_ci95=[-.05,.05],active_B_gap=.10,
            tie_preference='Causal-TCN simple feedforward deployment; no claim that absence of significance establishes equivalence'),
        old_design_preserved=True))
    return True

def main():
    D.mkdir(parents=True,exist_ok=True);plan()
    with (V/'coordinator.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with queue.queue_lock():
            path=BASE/'ORDINARY_SKILLS_CHECKPOINT.json';cp=read(path)
            if cp.get('current_job') or cp.get('worker_pid'):raise RuntimeError('R5_SINGLE_KIT_IDLE_BOUNDARY_REQUIRED')
            cp.setdefault('continuation_resume_events',[]).append(dict(utc=queue.now(),reason='Owner R5 scope: only TCN/R2-M; old paused task IDs preserved, not replayed'))
            cp.update(boundary_stop_requested=False);write(path,cp)
        threading.Thread(target=heartbeat,daemon=True).start()
        design_rows=design();immutable(D/'PAIRED_EXPERIMENT_DESIGN.json',dict(
            configurations=design_rows,planned_reference=len(design_rows),planned_model_pairs=2*len(design_rows),
            all_nine_scenes=True,not_executed_until_actual_matrix=True,confirmation_unseen_physical_families=True))
        state('ROLLING_GAP_DRIVEN_EXECUTION')
        if (D/'FINAL_SELECTION.json').exists():
            from sim5090_expa_r5_scaling import continue_selected
            continue_selected(read(D/'FINAL_SELECTION.json'))
            return
        # The outer loop checks real coverage after every batch. It has no call
        # ceiling or short campaign timer. Blocked scenes are never silently
        # replaced by more copies of S1/S6.
        while True:
            append_route_repairs()
            design_rows=expanded_design()
            # Validate one genuinely randomized RGB-D approach early, before
            # spending many controlled-start references on untested perception.
            design_rows.sort(key=lambda r:0 if r.get('execution_revision') else 1 if (r['split']=='train' and r['index']==1 and r['scene']=='S1') else 2)
            rows,proofs=refresh();c=cohort();policy=read(D/'CANDIDATE_FREEZE.json') if (D/'CANDIDATE_FREEZE.json').exists() else None
            frozen=policy or train_if_ready(c)
            # Freeze both candidates before opening any Calibration family.
            # Checkpoint selection is fixed seed50900; other four seeds quantify
            # initialization variability and are never chosen using held-out data.
            if frozen and initial_development_finished() and not (D/'CANDIDATE_FREEZE.json').exists():immutable(D/'CANDIDATE_FREEZE.json',frozen)
            if not (D/'CANDIDATE_FREEZE.json').exists():frozen=None
            deployment=calibrate(frozen,c) if frozen else None
            from report_sim5090_expa_r5 import report,select_if_supported
            summary=report();selection=select_if_supported()
            from video_sim5090_expa_r5 import representative
            representative()
            made_progress=False
            for row in design_rows:
                # Reserved data stay unopened until candidates are frozen.
                if row['split'] in ('calibration','test','confirmation') and frozen is None:continue
                if row['split'] in ('test','confirmation') and deployment is None:continue
                if row['split'] in ('test','confirmation') and selection is None:continue
                j,i=build(row)
                if i['id'] in done() or fused(row,rows):continue
                run_task(j,i);made_progress=True;rows,proofs=refresh()
                if sum(r['method']=='REFERENCE' for r in rows)%9==0:break
            # Interleave the two algorithms on each same reference configuration.
            if deployment:
                for source in catalog():
                    if source['method']!='REFERENCE' or proofs.get(source['id'],{}).get('label',-1)<0:continue
                    for method in METHODS:
                        row=source['r5_design'];j,i=build(row,method,deployment);i['source_independent_reference']=source['id']
                        if i['id'] in done() or fused(row,rows):continue
                        run_task(j,i);made_progress=True;rows,proofs=refresh()
            if not made_progress:
                report();selection=select_if_supported()
                if deployment and selection is None and append_validation_gap(rows,proofs):continue
                if selection and all(r['status']!='NOT_RUN' for r in rows) and len({r['split'] for r in rows})==5:
                    # Confirmation is an execution check of the frozen winner,
                    # never an opportunity to choose another checkpoint/threshold.
                    confirmed=summary['splits']['confirmation'][selection['method']]
                    from report_sim5090_expa_r5 import actual_rows
                    confirmation_rows=actual_rows()
                    if confirmed['balanced_task_success'] is not None and confirmed['balanced_task_success']>=.8 and all(confirmed[k]>=.8 for k in ('P_task_success','B_task_success')) and confirmed['false_pass']<=.05 and all(sum(r['executed'] and r['reference_label']>=0 and r['split']=='confirmation' and r['scene']==s and r['method']==selection['method'] for r in confirmation_rows)>=5 for s,_,_ in SCENES):
                        final=dict(utc=queue.now(),method=selection['method'],independent_confirmation=confirmed,
                            input_architecture_and_protocol_frozen=True,risk_below5_percent_certified=False,
                            next_phase='selected-model-only supervised scaling with fresh independent Calibration/Test/Confirmation')
                        immutable(D/'FINAL_SELECTION.json',final)
                        from sim5090_expa_r5_scaling import continue_selected
                        continue_selected(final)
                        return
                missing=[dict(scene=f,reason='local repeated physical/technical fault' if any(fused(dict(scene=f,mode=m),rows) for m in ('controlled','rgbd')) else 'missing independent P/B training/calibration, valid paired coverage or sufficient selection/confirmation evidence') for f,_,_ in SCENES]
                state('TECHNICALLY_BLOCKED',blockers=missing,
                    actual_source_repair_required=True,no_read_only_supervision_claim=True)
                return

if __name__=='__main__':
    try:main()
    except Exception as exc:
        if str(exc)=='PAUSED_AT_JOB_BOUNDARY':
            state('PAUSED_AT_JOB_BOUNDARY',intentional_source_reload=True,no_worker_interruption=True)
            sys.exit(0)
        state('TECHNICALLY_BLOCKED',error=type(exc).__name__+': '+str(exc));raise
