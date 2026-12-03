"""Representative multi-view videos from real recorded states and predictions."""
import argparse,copy,fcntl,subprocess,sys
import csv
from pathlib import Path
import numpy as np
from run_sim5090_core_v4_experiment_a import A,V,BASE,ROOT,REV,queue,read,write,sha


def render(kind):
    from report_sim5090_experiment_a import report,R
    report()
    evidence={r['id']:r for r in read(A/'REFERENCE_EVIDENCE.json')['references']}
    catalog={i['id']:i for i in read(A/'CATALOG.json')['jobs']}
    records=list(csv.DictReader((R/'ONLINE_TRIALS.csv').open()))
    if kind=='reference':
        candidates=[catalog[i]for i,e in evidence.items()if e.get('label')==1 and i in catalog and catalog[i]['protocol_revision']==REV]
        if not candidates:return dict(status='NO_ACTUAL_COMPLETED_SOURCE_YET',kind=kind)
        item=candidates[0];name='02_independent_cloth_direct3m_reference'
        sources=[dict(item=item,start=None,end=None,label='P',method='INDEPENDENT REFERENCE; NO TRAVERSABILITY MODEL')]
    else:
        online=[r for r in records if r['comparison_eligible']=='True' and r['role']=='online'and r['status']=='COMPLETED'and r['decision']]
        chosen=[]
        for family,label,decision in ([('S1','P','PASSABLE'),('S2','P','PASSABLE'),('S6','B','BLOCKED')]if kind=='online'else[]):
            options=[r for r in online if r['scene_family']==family and r['label']==label and r['decision']==decision and (label!='P'or r['execution_success']=='True')]
            if options:
                chosen.append(options[0]);continue
            if label=='B':
                options=[r for r in online if r['scene_family']==family and r['decision']=='BLOCKED'and r['execution_status']=='DECISION_COMPLETE_AND_RETRACTED']
                if options:chosen.append(options[0])
        if kind=='materials':
            for family in('S7','S8','S9'):
                options=[r for r in records if r['comparison_eligible']=='True'and r['role']=='online'and r['scene_family']==family
                         and r.get('native_steps')and int(r['native_steps'])>0
                         and(Path(catalog[r['id']]['run'])/'online_decision_trace.json').exists()]
                if options:chosen.append(options[0])
        if kind=='comparisons':
            methods=('E1','E2','R1','R2','R2_FIXED');by_config={}
            for row in records:
                if row['comparison_eligible']!='True'or row['role']!='online'or row['scene_family']!='S6':continue
                if not(Path(catalog[row['id']]['run'])/'online_decision_trace.json').exists():continue
                by_config.setdefault(row['physical_config_id'],{})[row['method']]=row
            panel=next((m for m in by_config.values()if all(k in m for k in methods)),None)
            if panel:chosen=[panel[m]for m in methods]
        chosen=chosen[:5]
        if not chosen:return dict(status='NO_ACTUAL_COMPLETED_SOURCE_YET',kind=kind)
        name={'online':'01_online_actual_P_and_B_development_r2','materials':'03_materials_recorded_online','comparisons':'04_wall6_same_config_method_comparison'}[kind]
        sources=[]
        for row in chosen:
            item=catalog[row['id']];source=Path(item['run']);ix=read(source/'legal_proprio_200hz/index.json');times=[]
            for chunk in ix['chunks']:
                with np.load(chunk['path'],allow_pickle=False)as z:
                    ids=np.flatnonzero(np.isin(z['phase'],['ADVANCE','HOLD']))
                    if len(ids):times.append(float(z['time'][ids[0]]))
            if not times:continue
            with np.load(source/'native_states.npz',allow_pickle=False)as z:end=float(z['time'][-1])
            traces=read(source/'online_decision_trace.json');prediction=traces.get('committed_decision')or{}
            sources.append(dict(item=item,start=max(0,min(times)-1.),end=end,label=row['label'],method=prediction.get('decision_source','NO_COMMITTED_DECISION'),online_method=traces.get('comparison_name')))
        if not sources:return dict(status='NO_ACTUAL_PROBE_SAMPLES_FOR_VIDEO',kind=kind)
    output=A/'videos'/(name+'.mp4');proof=output.with_suffix('.json')
    if output.exists():
        if not proof.exists()or read(proof).get('mp4_sha256')!=sha(output):raise RuntimeError('PRESERVE_UNVERIFIED_VIDEO')
        return read(proof)
    output.parent.mkdir(exist_ok=True,parents=True)
    event_id='EXPERIMENT_A_VIDEO_'+name
    with queue.queue_lock():
        ledger=read(BASE/'budget_ledger.json')
        if not any(e.get('event_id')==event_id for e in ledger['events']):
            last=ledger['events'][-1];e=copy.deepcopy(last)
            e.update(version=last['version']+1,event_id=event_id,utc=queue.now(),additional_native_invocations=1,
                new_total_native_invocations=last['new_total_native_invocations']+1,additional_training_updates=0,
                queue_family='experiment_a_recorded_video',reason='Experiment A requested real intermediate 1080p synchronized evidence; saved robot and cloth states only; no physics replay',authorization='Owner Experiment A instruction')
            ledger['events'].append(e);write(BASE/'budget_ledger.json',ledger)
    queue.resources()
    cmd=[sys.executable,'-u',str(ROOT/'scripts/round4070_g/render_sim5090_falcon_skills.py')]
    sequence_path=None
    if kind!='reference':
        segments=[]
        for spec in sources:
            item=spec['item'];source=Path(item['run'])
            segments.append(dict(source=str(source),start_s=spec['start'],end_s=spec['end'],label=item['scene_family']+' / '+spec['method'],online_method=spec['online_method'],reference_label=spec['label']))
        sequence_path=output.with_suffix('.sequence.json')
        write(sequence_path,dict(schema='EXPERIMENT_A_ONLINE_P_B_VIDEO_V1',segments=segments,
            distinct_actual_episodes=True,truth_shown_only_on_postrun_card=True,predictions_only_from_saved_causal_traces=True))
        cmd += ['--sequence-json',str(sequence_path),'--online-diagnostic']
    else:
        source=Path(sources[0]['item']['run']);index=read(source/'legal_proprio_200hz/index.json');times=[]
        for chunk in index['chunks']:
            with np.load(chunk['path'],allow_pickle=False)as z:
                ids=np.flatnonzero(np.isin(z['phase'],['ADVANCE','HOLD']))
                if len(ids):times.append(float(z['time'][ids[0]]))
        start=max(0,min(times)-1.)
        with np.load(source/'native_states.npz',allow_pickle=False)as z:end=float(z['time'][-1])
        cmd += ['--source',str(source),'--start-s',str(start),'--end-s',str(end)]
    cmd += ['--output',str(output),'--wall-limit-s','1500']
    checkpoint=A/('VIDEO_'+kind+'_CHECKPOINT.json')
    write(checkpoint,dict(status='RENDERING_RECORDED_REAL_STATES',sources=[str(x['item']['run'])for x in sources],argv=cmd,utc=queue.now(),physics_reexecuted=False))
    with (A/(name+'_render.log')).open('a')as log:
        subprocess.run(cmd,cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1650)
    if not proof.exists():
        write(checkpoint,dict(status='FAILED_MISSING_VERIFIED_OUTPUT',preserved_render_log=str(A/(name+'_render.log')),utc=queue.now()))
        raise RuntimeError('RENDER_RETURNED_WITHOUT_VERIFIED_PROOF:'+str(proof))
    result=read(proof)
    if result.get('status')!='VERIFIED'or result['mp4_sha256']!=sha(output):raise RuntimeError('VIDEO_DECODE_NOT_VERIFIED')
    result.update(experiment='A1_DEVELOPMENT_ONLINE_UNCALIBRATED',kind='INDEPENDENT_REFERENCE_NO_MODEL'if kind=='reference'else'ACTUAL_ONLINE_CONTROL_RECORDED_REPLAY',source_episode_ids=[x['item']['id']for x in sources],budget_event=event_id,source_result_sha256=[sha(Path(x['item']['run'])/'ordinary_skill_result.json')for x in sources],physics_reexecuted=False)
    write(proof,result);write(checkpoint,dict(status='VERIFIED',video=str(output),sha256=sha(output),utc=queue.now()))
    index_path=R/'VIDEO_INDEX.json';old=read(index_path)if index_path.exists()else dict(videos=[])
    old['videos']=[x for x in old['videos']if x.get('video_id')!=event_id];old['videos'].append(dict(video_id=event_id,path=str(output),proof_path=str(proof),sha256=sha(output),sources=[dict(id=x['item']['id'],label=x['label'],role=x['item']['role'])for x in sources],kind=kind))
    write(index_path,old)
    lines=['# Experiment A 视频索引','', '视频来自真实保存的 Isaac/PhysX 状态；渲染不重跑物理。ONLINE 预测只读取同一 episode 的已保存因果输出；独立参考标签只显示在后运行结果卡片。']
    for row in old['videos']:lines.append(f"- [{row['video_id']}]({row['path']}) SHA256 `{row['sha256']}`; sources: "+', '.join(f"{s['id']} ({s['label']}, {s['role']})"for s in row['sources']))
    (R/'VIDEO_INDEX.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['online','reference','materials','comparisons','both'],default='both');args=p.parse_args()
    with(V/'coordinator.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for kind in(['online','reference']if args.kind=='both'else[args.kind]):print(render(kind),flush=True)
