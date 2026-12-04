"""Read-only Experiment A evidence and denominator-aware metrics; no model fit."""
from __future__ import annotations
import csv, json
from collections import Counter
from pathlib import Path
import numpy as np
from run_sim5090_core_v4 import V, BASE, ROOT, REP, queue
from run_sim5090_v1 import read,write,sha
from sim5090_core_v4_dataset import causal_history,raw_probe_return,scene_binding,wall_coverage,cloth_interaction,load_chunks
from sim5090_core_dataset import _passage_proof
from analyze_sim5090_experiment_a import metrics as method_metrics, deadlines, physical_cost
A=V/'experiment_a';R=REP/'experiment_a'

def analysis_family(item):
    # The initial no-wall/2/4/6cm panel shares one outer cloth. Preserve its
    # original task/catalog identifiers, while grouping related conditions
    # together for analysis and any new training split/support calculation.
    if item.get('outer_physical_family_id'):return item['outer_physical_family_id']
    if item['physical_family'] in ('expa_panel_S1','expa_panel_S4','expa_panel_S5','expa_panel_S6'):
        return 'expa_panel_matched_outer252'
    return item['physical_family']

def csvout(p,rows,fields=None):
    p.parent.mkdir(exist_ok=True,parents=True)
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w')as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)


def rigid_return_audit(run,history):
    """Same return limits, without asking a bare wall for cloth telemetry."""
    _,raw,sources=load_chunks(run,'legal_proprio_200hz')
    with np.load(run/'standing_trace.npz',allow_pickle=False)as z:
        t=z['time_s'];phase=z['phase']
        if not np.array_equal(raw['step'],z['step'])or not np.allclose(raw['time'],t,atol=1e-7,rtol=0):
            raise ValueError('RIGID_RETURN_NATIVE_LEGAL_TIME_MISMATCH')
        start=float(raw['time'][np.flatnonzero(raw['phase']=='ADVANCE')[0]]-.005)
        before=(t>=start-1)&(t<start-1e-9)
        final=np.flatnonzero(phase=='final_settle')[-100:]
        active=np.isin(phase,['extend','hold','retract','final_settle'])
        if not before.any()or len(final)!=100:return dict(valid=False,reason='RIGID_MISSING_SETTLED_RETURN')
        errors=np.linalg.norm(z['tip'][final].mean(0)-z['tip'][before].mean(0),axis=1)
        pelvis=np.ptp(z['root'][active,:3],axis=0)
    contacts=read(run/'native_contact_audit.json')
    clean=not contacts.get('violations')and not contacts.get('ground_failure_events')
    return dict(valid=bool(max(errors)<.06 and max(pelvis[:2])<.08 and clean),
        reason='RAW_RIGID_RETURN_SAME_6CM_HAND_8CM_BODY_LIMITS',world_return_error_LR_m=errors.tolist(),
        pelvis_xyz_range_m=pelvis.tolist(),native_rigid_audit_clean=clean,
        cloth_guard_applicable=False,sources=[sources[0],dict(path=str(run/'native_contact_audit.json'),sha256=sha(run/'native_contact_audit.json'))])

def evidence(item):
    run=Path(item['run']);r=read(run/'ordinary_skill_result.json')
    out=dict(label=-1,reason='INDEPENDENT_REFERENCE_NOT_ESTABLISHED')
    if any(r.get(k)for k in('physical_error','technical_error','failures'))or r.get('phase')!='complete':
        out['reason']='REFERENCE_TECHNICAL_OR_PHYSICAL_STOP';return out
    h=causal_history(item,A/'histories');out['history']=h
    scene,binding=scene_binding(item,run);out['scene_binding']=binding
    rigid=scene['geometry']['kind']=='rigid_board'
    ret=rigid_return_audit(run,h)if rigid else raw_probe_return(run,h,quality_annotation_only=True);out['raw_return']=ret
    if not ret['valid']:out['reason']='RAW_RETURN_NOT_VALID';return out
    if item['role']=='free_response_control':
        _,guard,sources=load_chunks(run,'cloth_guard_200hz')
        keep=(guard['time_s']>=h['cutoff_s']-(h['samples']-1)*.05)&(guard['time_s']<=h['cutoff_s'])
        gaps={side:float(guard['hand_'+side+'_node_aabb_gap_m'][keep].min())for side in('left','right')}
        out.update(reason='VERIFIED_FAR_NO_HAND_CONTACT_TRAIN_RESPONSE_ONLY'if min(gaps.values())>.20 else'FREE_RESPONSE_CONTACT_EXCLUSION_NOT_PROVEN',
                   free_response=bool(min(gaps.values())>.20),minimum_hand_node_aabb_gap_LR_m=gaps,
                   contact_exclusion_source=sources[0],classification_supervision=False)
        return out
    protocol=read(item['protocol'])
    if item['role']=='reference':
        proof=_passage_proof(run)
        if proof:
            out.update(label=1,reason='INDEPENDENT_FULL_BODY_DIRECT_3M_AND_RELEASE',passage_proof=proof)
        elif (scene.get('wall')or{}).get('fixed'):
            cov=wall_coverage(scene,protocol,item['reference_protocol'],run,h);inter=cloth_interaction(run,h,diagnostic_speed_only=True)
            from run_sim5090_core_v4_experiment_a import REV
            if not rigid and item['protocol_revision']==REV and not inter['valid']:
                # A coarse mesh node can miss a face touching the same hand
                # AABB. Preserve the old result and Euclidean 5mm tolerance;
                # only an explicit same-step triangle witness can supplement
                # proximity. This remains a proxy, never native contact.
                from audit_sim5090_expa_face_proximity import audit,REVISION
                face=audit(run,h,A/'face_proximity_audits')
                out['node_only_interaction_before_face_revision']=inter.copy()
                thresholds=inter.get('thresholds',{})
                baseline=inter.get('preprobe_last_second_motion_m')
                response=inter.get('cloth_deformation_from_last_preprobe_sample_m',0)
                structural=inter.get('structural_guard_triggers',{})
                other=bool(baseline is not None and baseline<=thresholds.get('preprobe_motion_m_max',.005)
                           and response>=thresholds.get('deformation_m',.01)
                           and not any(v for k,v in structural.items()if k!='speed_trigger'))
                inter.update(face_proximity_revision=REVISION,face_proximity_audit=face,
                             valid=bool(other and face['valid_proximity_proxy']))
                if inter['valid']:
                    inter.update(mode='CLOTH_MEDIATED_FACE_PROXIMITY',
                        reason='DEFORMED_CLOTH_WITH_SAME_STEP_FACE_NEAR_HAND_AND_QUIET_BASELINE')
            if rigid:
                contact=run/'standing_result.json'
                records=read(contact).get('board_contact_records',[])if contact.exists()else[]
                with np.load(ROOT/h['observations_path'],allow_pickle=False)as data:start=float(data['timestamps'][0])
                observed=[v for v in records if start<=v['step']*.005<=h['cutoff_s']and v['separation_m']>=-.005]
                inter=dict(valid=bool(observed),mode='NATIVE_RIGID_HAND_CONTACT',contact_samples=len(observed),
                    source_sha256=sha(contact)if contact.exists()else None,global_contacts_not_used=True)
            out.update(coverage=cov,interaction=inter)
            initial=read(run/'core_initial_rigid_clearance.json')if(run/'core_initial_rigid_clearance.json').exists()else{}
            if rigid and protocol.get('independent_reference_capture_policy') in ('EXPA_RECOVERY_STATIONARY_FULL_REFERENCE_V3','EXPA_R4_UNIFORM_REFERENCE_V1'):
                # Registered new rule only: a native fixed barrier spanning the
                # walking aperture does not require deliberate collision. The
                # reference's clean return was independently checked above.
                from audit_sim5090_expa_hidden_geometry import wall_geometry
                native=wall_geometry(run)
                span=native.get('world_max_m',[0,0,0])[1]-native.get('world_min_m',[0,0,0])[1]
                valid=bool(cov['valid']and native.get('collision_enabled')and native.get('meters_per_unit')==1.
                    and span>=scene['geometry']['width_m']-.001
                    and native.get('world_min_m',[0,0,1])[2]<=.005
                    and initial.get('minimum_native_AABB_gap_m',-1)>=.005)
                out['registered_native_barrier_geometry_v3']=dict(valid=valid,actual_usd=native,
                    hand_contact_required=False,reference_motion_return_separately_validated=True,legacy_evidence_unchanged=True)
                if valid:
                    out.update(label=0,reason='V3_INDEPENDENT_NATIVE_FIXED_BARRIER_COVERAGE_AND_CLEAN_REFERENCE_RETURN')
                    return out
            if cov['valid']and inter['valid']and initial.get('minimum_native_AABB_gap_m',-1)>=.005:
                out.update(label=0,reason='INDEPENDENT_COVERAGE_AND_'+inter.get('mode','CLOTH_MEDIATED')+'_INTERACTION')
            else:out['reason']='RIGID_OR_CLOTH_INTERACTION_NOT_ESTABLISHED'
    return out

def report():
    R.mkdir(parents=True,exist_ok=True)
    cat=read(A/'CATALOG.json')['jobs']if(A/'CATALOG.json').exists()else[]
    rows=[];proofs={};audit=[]
    from run_sim5090_core_v4_experiment_a import REV
    # Only explicitly registered independent reference workers establish truth.
    for item in cat:
        if item['role']not in('reference','free_response_control')or not(Path(item['run'])/'ordinary_skill_result.json').exists():continue
        try:e=evidence(item)
        except ImportError:
            # An incorrectly launched auditor is an infrastructure error, not
            # new evidence that a previously valid physical reference is U.
            # Abort before replacing any aggregate evidence/cohort files.
            raise
        except Exception as exc:e=dict(label=-1,reason='EVIDENCE_AUDIT_ERROR',error=f'{type(exc).__name__}:{exc}')
        audit.append(dict(id=item['id'],**e))
        key=(item['physical_family'],item['physical_config_id'],item['protocol_revision'])
        # A failed repeated reference cannot erase an independently valid
        # same-config proof. Every failed repeat remains in the audit above.
        previous=proofs.get(key)
        if previous is not None and previous['label']>=0 and e['label']>=0 and previous['label']!=e['label']:
            raise ValueError('CONFLICTING_INDEPENDENT_SAME_CONFIG_LABELS:'+str(key))
        if previous is None or e['label']>=0 or previous['label']<0:proofs[key]=e
    checkpoint=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
    disposed={r['id']:r for r in checkpoint['completed']}
    attempts={}
    for attempt in checkpoint['attempts']:
        attempts.setdefault(attempt['id'],[]).append(attempt)
    for item in cat:
        run=Path(item['run']);p=run/'ordinary_skill_result.json'
        row={k:item[k]for k in('id','scene_id','scene_family','physical_config_id','physical_family','split','method','role')}
        row['initialization_adapter']=item.get('initialization_adapter','LEGACY_SVD')
        row['analysis_outer_family']=analysis_family(item)
        row.update(status='NOT_RUN',label='U',decision=None,decision_source=None,decision_time_s=None,execution_success=False)
        row.update(t_first_contact_proxy=None,first_contact_proxy_status='NO_CERTIFIED_FIRST_CONTACT_TIME',
                   t_first_correct_prediction=None,first_correct_prediction_posthoc_only=True,
                   stop_timing_measurement='200Hz legal encoder FK plus own odometry; native state depth is separate offline evaluation')
        calls=attempts.get(item['id'],[])
        row.update(actual_worker_invocations=len(calls),native_calls_charged=sum(bool(a.get('native_charged'))for a in calls),
                   actual_native_launched=any(a.get('native_charged')or a.get('native_physics_steps',0)>0 for a in calls))
        if item['id']==checkpoint.get('current_job'):
            row.update(status='RUNNING',native_steps=checkpoint.get('native_physics_steps',0))
        row.update(protocol_revision=item['protocol_revision'],comparison_eligible=item['protocol_revision']==REV)
        row['queue_terminal_status']=disposed.get(item['id'],{}).get('status')
        ref=proofs.get((item['physical_family'],item['physical_config_id'],item['protocol_revision']),{})
        row.update(label={1:'P',0:'B',-1:'U'}[ref.get('label',-1)],reference_reason=ref.get('reason','WAITING_FOR_INDEPENDENT_REFERENCE'))
        if not p.exists()and item['id']in disposed:
            prior=disposed[item['id']]
            row.update(status=prior['status'],error=prior.get('reason'),native_steps=prior.get('native_physics_steps',0))
        if p.exists():
            d=read(p);trace=read(run/'online_decision_trace.json')if(run/'online_decision_trace.json').exists()else{}
            dec=trace.get('committed_decision')or{};tim=dec.get('control_timing',{});ex=read(run/'experiment_a_execution.json')if(run/'experiment_a_execution.json').exists()else{}
            error=d.get('physical_error')or d.get('technical_error')or d.get('failures')
            if disposed.get(item['id'],{}).get('status')=='TECHNICAL_FAILURE':
                error=error or disposed[item['id']].get('reason')
            row.update(status='PHYSICAL_OR_TECHNICAL_STOP'if error else'COMPLETED'if d['phase']=='complete'else'INCOMPLETE',native_steps=d['native_steps'],error=str(error)if error else'',decision=dec.get('decision'),decision_source=dec.get('decision_source')or('SAFETY_OVERRIDE'if d.get('physical_error')else'TECHNICAL_INVALID'if error else None),decision_time_s=dec.get('elapsed_probe_s'),t_committed_decision=dec.get('simulation_time_s'),t_probe_start=trace.get('trace',[{}])[0].get('simulation_time_s')if trace.get('trace')else None,t_stop_advance_command=tim.get('t_stop_advance_command'),t_actual_advance_stopped=tim.get('t_actual_advance_stopped'),t_retract_start=tim.get('t_retract_start'),t_retract_complete=tim.get('t_retract_complete'),t_passage_complete=tim.get('t_passage_or_bypass_complete'),execution_status=ex.get('status'),bypass_status=ex.get('bypass_status'),inference_p95_ms=trace.get('inference_time_ms_p95'),result_sha256=sha(p))
            row['correct']=row['label']in('P','B')and row['decision']=={'P':'PASSABLE','B':'BLOCKED'}.get(row['label'])
            if row['label']in('P','B'):
                matches=[v['simulation_time_s']for v in trace.get('trace',[])if v.get('p_trav')is not None
                         and (float(v['p_trav'])>=.5)==(row['label']=='P')]
                row['t_first_correct_prediction']=min(matches)if matches else None
            row['execution_success']=bool(row['correct']and d.get('acceptance',{}).get('full_return')is True and(ex.get('status')=='DECISION_COMPLETE_AND_RETRACTED'if row['label']=='B'else ex.get('full_passage')and ex.get('status')=='DIRECT_PASSAGE_COMPLETE'))
            if row['queue_terminal_status']=='TASK_INCOMPLETE'and not error:
                row.update(status='TASK_INCOMPLETE',error=disposed[item['id']].get('reason'))
            try:row.update(physical_cost(item,trace))
            except Exception as exc:row.update(cost_status='UNAVAILABLE:'+str(exc))
        rows.append(row)
    write(A/'REFERENCE_EVIDENCE.json',dict(references=audit,truth_from_models=False,utc=queue.now()))
    write(A/'RESULTS.json',dict(rows=rows,research_complete=False,utc=queue.now()))
    items={i['id']:i for i in cat};episodes=[]
    for proof in audit:
        item=items[proof['id']]
        if item['protocol_revision']!=REV or not proof.get('history'):continue
        if item.get('classification_history_eligible')is False:continue
        episodes.append(dict(episode_id=item['id'],split=item['split'],physical_config_id=item['physical_config_id'],
            physical_family=analysis_family(item),original_catalog_family=item['physical_family'],scene_id=item['scene_id'],label=proof['label'],history=proof['history'],
            label_evidence={k:v for k,v in proof.items()if k!='history'},protocol_revision=REV,
            initialization_adapter=item.get('initialization_adapter','LEGACY_SVD'),
            role='independent_reference_full_budget',formal_eligible=False))
        if proof.get('free_response')is True:episodes[-1]['is_free_response']=True
    write(A/'COHORT_DEVELOPMENT.json',dict(schema='EXPERIMENT_A_CAUSAL_REFERENCE_COHORT_V1',protocol_versions=[REV],
        reference_protocols=['EXPERIMENT_A_RGBD_CENTER_DIRECT_3M_V1'],episodes=episodes,development_only=True,
        old_protocols_not_pooled=True,utc=queue.now()))
    csvout(R/'ONLINE_TRIALS.csv',rows)
    groups=[]
    for s in read(A/'PLAN.json')['scenes']:
        previous=[r for r in rows if r['scene_family']==s['family']and not r['comparison_eligible']]
        rr=[r for r in rows if r['scene_family']==s['family']and r['comparison_eligible']];done=[r for r in rr if r['actual_native_launched']]
        valid=[r for r in done if r['label']in('P','B')]
        groups.append(dict(scene_family=s['family'],scene_id=s['scene_id'],protocol=REV,registered=len(rr),actual_runs=len(done),historical_other_protocol_native_runs=sum(r['actual_native_launched']for r in previous),worker_invocations=sum(r['actual_worker_invocations']for r in rr),native_calls_charged=sum(r['native_calls_charged']for r in rr),cancelled_before_native=sum(r['status']=='CANCELLED_BEFORE_NATIVE'for r in rr),independent_configs=len({r['physical_config_id']for r in done}),independent_P_configs=len({r['physical_config_id']for r in valid if r['label']=='P'}),independent_B_configs=len({r['physical_config_id']for r in valid if r['label']=='B'}),U=sum(r['label']=='U'for r in done),online_complete=sum(r['role']=='online'and r['status']=='COMPLETED'for r in done),technical_stops=sum(r['status']in('PHYSICAL_OR_TECHNICAL_STOP','TECHNICAL_FAILURE')for r in done)))
    csvout(R/'SCENE_COVERAGE.csv',groups)
    complete_metrics=[];complete_deadlines=[];scene_metrics=[]
    for method in sorted({r['method']for r in rows if r['role']=='online'}):
        rr=[r for r in rows if r['method']==method and r['comparison_eligible']and r['actual_native_launched']and r['status']!='RUNNING']
        complete_metrics.append(dict(method=method,**method_metrics(rr)))
        complete_deadlines.extend(dict(method=method,**d)for d in deadlines(rr))
        for family in sorted({r['scene_family']for r in rr}):
            scene_metrics.append(dict(method=method,scene_family=family,**method_metrics([r for r in rr if r['scene_family']==family])))
    csvout(R/'METHOD_METRICS.csv',complete_metrics,['method']if not complete_metrics else None)
    csvout(R/'CORRECT_DECISION_BY_DEADLINE.csv',complete_deadlines,['method']if not complete_deadlines else None)
    csvout(R/'PER_SCENE_METHOD_METRICS.csv',scene_metrics,['method']if not scene_metrics else None)
    csvout(R/'PHYSICAL_INTERACTION_COSTS.csv',[r for r in rows if r.get('cost_status')=='RAW_200HZ'],['id']if not any(r.get('cost_status')=='RAW_200HZ'for r in rows)else None)
    original=list(csv.DictReader((REP/'SCENE56_CORE_V4_STATUS.csv').open()));active={s['scene_id']for s in read(A/'PLAN.json')['scenes']}
    for r in original:r['experiment_a_scope']='ACTIVE'if r['scene_id']in active else'CONTROL_ONLY'if r['scene_id']=='BI_A03_EMPTY_CONTROL'else'MISSING_REAL_ASSET_PRESERVED'if r['scene_id']in('BI_E_REAL_CLOTH','BI_E_REAL_MESH','BI_E_REAL_PVC')else'DISABLED_BY_CURRENT_RESEARCH_SCOPE'
    csvout(R/'SCENE56_EXPERIMENT_A_STATUS.csv',original)
    summary='\n'.join('|{scene_family}|{actual_runs}|{independent_configs}|{independent_P_configs}|{independent_B_configs}|{U}|{technical_stops}|'.format(**g)for g in groups)
    (R/'EXPERIMENT_A_LIVE_RESULTS_ZH.md').write_text('# Experiment A 实际阶段结果\n\n九类场景使用受控初始站位、机载 RGB-D/合法 FK 对齐和冻结 FALCON。A1 仅开放提前 BLOCKED 及预算末端算法 PASSABLE；未校准，不是双向提前停止结果。P 后中心直接路线至帘后 3m；B 撤回后结束，不执行绕行。\n\n|场景|实际运行|配置|有效P配置|有效B配置|U运行|技术/保护停止|\n|---|---:|---:|---:|---:|---:|---:|\n'+summary+'\n\n参考真值仅来自独立参考运行的原始物理证据；没有参考的运行保留 U。指标保留有标签但没有决定的运行作为全试验分母。当前不宣布任何方法获胜；Test/Confirmation 未用于开发筛选。\n\n实际队列见 CHECKPOINT.json，原始逐任务结果见 ONLINE_TRIALS.csv；本报告不是研究完成标志。\n')
    print(json.dumps(dict(status='ACTUAL_RESULTS_REFRESHED',native_runs=sum(r['actual_native_launched']for r in rows),registered_jobs=len(rows),independent_valid_references=sum(e['label']>=0 for e in proofs.values()),research_complete=False)))
    return rows

if __name__=='__main__':report()
