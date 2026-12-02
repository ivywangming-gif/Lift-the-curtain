"""Build provenance-backed report inputs from actual Core V1 native artifacts."""
import json
from pathlib import Path
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_core_dataset import OUT,REP


def snapshot():
    catalog=read(OUT/'job_catalog_v1.json')['jobs'];audit=read(OUT/'run_audit_v1.json')['jobs'];cohort=read(OUT/'cohort_v1.json')
    byid={r['id']:r for r in audit};rows=[];actual=[]
    for spec in sorted((ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs').glob('BI_*.json')):
        base=read(spec);sid=base['scene_id'];items=[r for r in catalog if r['scene_id']==sid];results=[]
        for r in items:
            p=Path(r['run'])/'ordinary_skill_result.json'
            if p.exists():results.append((r,read(p)))
        clean=[(r,x)for r,x in results if not(x.get('physical_error')or x.get('technical_error')or x.get('failures'))and x.get('native_steps',0)>0]
        resources=[]
        for item,_ in results:
            path=Path(item['run'])/'summary.json'
            if path.exists():resources.append(read(path).get('resource_peak',{}))
        labels=[e for e in cohort['episodes']if e['scene_id']==sid];refvalid=bool(labels)
        missing='ASSET_REQUIRED_NOT_PRESENT'in base['scene_config']['material_fidelity']
        params=[]
        for item in items:
            s=read(item['path'])['scene_config'];g=s['geometry'];p=s['physics']
            params.append(dict(areal_g_m2=1000*p['density_kg_m3']*p['thickness_m'],width_m=g['width_m'],bottom_z_m=g['bottom_z_m'],height_m=g['height_m'],topology=s['topology']['kind'],wall_gap_m=None if not s.get('wall')else s['wall']['initial_gap_m']))
        unique_params={json.dumps(p,sort_keys=True)for p in params}
        reasons=sorted({str(x.get('physical_error')or x.get('technical_error')or x.get('failures'))for _,x in results if x.get('physical_error')or x.get('technical_error')or x.get('failures')})
        interaction=refvalid or any(x.get('acceptance',{}).get('ordinary_probe')for _,x in clean)
        row=dict(scene_id=sid,category=base['category'],enabled='MISSING_REAL_ASSET'if missing else'HISTORICAL_RETAINED_NOT_CORE_MAIN'if sid=='BI_B_WALL_08CM'else'CORE_CANDIDATE',
            builder_status='REAL_ASSET_MISSING'if missing else'BUILDER_READY_RETAINED',
            core_physics_status='REFERENCE_LABEL_VALID'if refvalid else'INTERACTION_VALID'if interaction else'PHYSICS_VALID'if clean else'TECHNICALLY_BLOCKED'if results else'NOT_RUN',
            actual_native_launches=sum((Path(r['run'])/'run_config.json').exists()for r in items),completed_native_runs=len(results),
            native_physics_steps_completed=sum(x.get('native_steps',0)for _,x in results),clean_physics_runs=len(clean),
            effective_standing_probes=sum(bool(x.get('acceptance',{}).get('ordinary_probe'))for _,x in clean),
            actual_physical_configurations=len({r['physical_config_id']for r,x in results if x.get('native_steps',0)>0}),
            sampled_gpu_peak_mib=max((r.get('gpu_mib',0)for r in resources),default=0),sampled_rss_peak_mib=max((r.get('rss_mib',0)for r in resources),default=0),
            valid_supervised_episodes=len(labels),P=sum(1 in e['labels'].values()for e in labels),B=sum(set(e['labels'].values())=={0}for e in labels),
            unknown_reference_runs=sum(byid.get(r['id'],{}).get('label')=='U'for r,_ in results),
            left_P=sum(e['labels']['left']==1 for e in labels),left_B=sum(e['labels']['left']==0 for e in labels),right_P=sum(e['labels']['right']==1 for e in labels),right_B=sum(e['labels']['right']==0 for e in labels),
            full_body_crossings=sum(bool(x.get('full_body_passage_records'))for _,x in results),valid_complete_passage_references=sum(x.get('acceptance',{}).get('passage',False)and not(x.get('failures')or x.get('physical_error')or x.get('technical_error'))for _,x in results),
            actual_detours=0,closed_loop_model_runs=0,splits=';'.join(sorted({e['split']for e in labels})),
            formal_eligible_episodes=sum(e.get('formal_eligible',False)for e in labels),
            entered_formal_dataset=any(e.get('formal_eligible',False)for e in labels),
            parameters=' | '.join(sorted(unique_params)),failures=' | '.join(reasons),source_spec_sha256=sha(spec),source_run_ids=';'.join(r['id']for r,_ in results),
            material_fidelity=base['scene_config']['material_fidelity'],new_video='NONE_NO_ONLINE_MODEL_YET')
        rows.append(row)
        for item,result in results:
            resource=read(Path(item['run'])/'summary.json').get('resource_peak',{})if(Path(item['run'])/'summary.json').exists()else{}
            actual.append(dict(id=item['id'],scene_id=sid,role=item['role'],native_steps=result.get('native_steps',0),phase=result.get('phase'),physical_error=result.get('physical_error'),technical_error=result.get('technical_error'),failures=result.get('failures'),resource_peak=resource,
                probe_acceptance=result.get('acceptance',{}).get('ordinary_probe'),full_return=result.get('acceptance',{}).get('full_return'),depth_m=result.get('peak_depth_behind_initial_plane_m'),extension_m=result.get('extension_world_travel_m'),full_body_crossings=len(result.get('full_body_passage_records',[])),run=item['run']))
    if len(rows)!=56 or len({r['scene_id']for r in rows})!=56:raise ValueError('ORIGINAL56_ID_SET_CHANGED')
    write(OUT/'scene56_coverage_source.json',dict(columns=list(rows[0]),rows=rows,readme='All counts Core V1 only. Historical status is not inherited. U is never B; valid references count episodes, not prefixes.'))
    live=read(OUT.parent/'sim5090_skills_v1/ORDINARY_SKILLS_CHECKPOINT.json')
    result=dict(schema='CORE_V1_ACTUAL_EXECUTION_SNAPSHOT',updated_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),native_results=actual,completed_native_runs=len(actual),zero_step_runs=sum(x['native_steps']==0 for x in actual),actual_physics_steps=sum(x['native_steps']for x in actual),
        valid_supervised_episodes=len(cohort['episodes']),side_label_counts=cohort['side_label_counts'],group_counts=cohort['group_counts'],
        actual_Y_now=0,actual_closed_loop_model_runs=0,new_decision_videos=0,old_FALCON_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),
        current_worker=read(OUT/'PROGRESS_CHECKPOINT.json')if(OUT/'PROGRESS_CHECKPOINT.json').exists()else None,
        native_worker={k:live.get(k)for k in('status','runner_pid','worker_pid','current_job','native_physics_steps','heartbeat_utc','manifest')},
        original56_scene_specs={p.name:sha(p)for p in sorted((ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs').glob('BI_*.json'))},
        not_research_complete=True)
    write(REP/'ACTUAL_EXECUTION_SNAPSHOT.json',result)
    return result


if __name__=='__main__':
    r=snapshot();print(json.dumps({k:r[k]for k in('completed_native_runs','zero_step_runs','actual_physics_steps','valid_supervised_episodes','side_label_counts')}))
