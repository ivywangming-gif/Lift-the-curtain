"""Bounded representative recorded-state rendering, serialized with physics."""
import copy,subprocess,sys
from pathlib import Path
from run_sim5090_expa_r5 import D,BASE,ROOT,queue,read,write,sha,catalog,done,state

def representative():
    videos=D/'videos';videos.mkdir(exist_ok=True)
    records=[];finished=done();seen=set();rendered=False
    for item in catalog():
        group=(item['scene_family'],item['method'],item['r5_design']['mode'] if item['method']=='REFERENCE' else 'candidate')
        # One actual reference and one actual episode per candidate per scene;
        # first failures are retained instead of successful-only selection.
        if group in seen or item['id'] not in finished:continue
        run=Path(item['run'])
        if not all((run/n).exists() for n in ('native_states.npz','ordinary_skill_result.json','summary.json')):continue
        if item['scene_family']!='S3' and not (run/'cloth_states.npz').exists():continue
        seen.add(group)
        initial=group[:2]==('S1','REFERENCE') and item['id']=='expa_r5_train_S1_REFERENCE_1e377e49659ef4406bea'
        target=videos/('01_R5_full_budget_cloth_reference_recorded.mp4' if initial else f'{group[0]}_{group[1].replace("-","_")}_{item["id"][-20:]}.mp4')
        proof=target.with_suffix('.json');failure=target.with_name(target.stem+'_failure.json')
        if not proof.exists() and not failure.exists() and not rendered:
            if target.exists():
                write(failure,dict(status='PRESERVE_PARTIAL_RENDER',reason='Existing video without verified proof; no repeat/overwrite',path=str(target)))
                continue
            eventid='R5_VIDEO_'+item['id']
            with queue.queue_lock():
                ledger=read(BASE/'budget_ledger.json')
                if not any(x.get('event_id')==eventid for x in ledger['events']):
                    event=copy.deepcopy(ledger['events'][-1]);event.update(version=event['version']+1,event_id=eventid,utc=queue.now(),
                        additional_native_invocations=1,new_total_native_invocations=event['new_total_native_invocations']+1,
                        additional_training_updates=0,queue_family='expa_r5_video',authorization='R5 FINAL owner real intermediate videos',
                        reason='One representative same-tick actual robot + cloth recorded-state replay; no new physics')
                    ledger['events'].append(event);write(BASE/'budget_ledger.json',ledger)
            queue.resources();state('RENDERING_ACTUAL_RECORDED_STATES',task=item['id'],video=str(target))
            import numpy as np
            with np.load(run/'native_states.npz') as z:end=float(z['time'][-1])
            cmd=[sys.executable,'-u','scripts/round4070_g/render_sim5090_falcon_skills.py','--source',str(run),
                '--output',str(target),'--end-s',str(end),'--wall-limit-s','900']
            if item['method']!='REFERENCE':cmd+=['--online-diagnostic']
            try:
                with target.with_suffix('.render.log').open('a') as log:subprocess.run(cmd,cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,timeout=990,check=True)
            except Exception as exc:
                write(failure,dict(status='RENDER_FAILED',error=str(exc),physics_preserved=True))
            rendered=True
        if proof.exists():
            p=read(proof)
            if p.get('status')!='VERIFIED' or sha(target)!=p.get('mp4_sha256'):raise ValueError('R5_VIDEO_PROOF_IDENTITY')
            records.append(dict(scene=item['scene_family'],method=item['method'],path=str(target),proof=str(proof),
                sha256=sha(target),frames=p['frames'],duration_s=p['duration_s'],id=item['id'],
                initialization_mode=item['r5_design']['mode'],actual_online_control=item['method']!='REFERENCE',
                presentation='Offline replay of saved actual robot and cloth; 10Hz source, no interpolation; RGB-D inset last timestamped camera frame; post-run annotations are evaluation'))
    write(D/'VIDEO_INDEX.json',dict(utc=queue.now(),videos=records,research_complete=False,failed_render_files_preserved=True))
    (D/'VIDEO_INDEX.md').write_text('R5 实际记录视频；1920×1080，10Hz 原始状态采样。回放原 episode 的机器人和布料状态；不重跑物理、不补造观测。RGB-D 子窗标有其真实采集时间；POST-RUN 为事后评价。\n\n'+
        '\n'.join(f'- [{v["scene"]} / {v["method"]}]({v["path"]})：{v["duration_s"]}秒，{v["frames"]}帧；{v["initialization_mode"]}。' for v in records)+'\n')
    return rendered
