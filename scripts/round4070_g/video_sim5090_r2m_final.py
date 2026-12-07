"""Render only the new R2-M's actual saved robot/cloth/online decision trace."""
import copy
import os
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from run_sim5090_expa_r5 import D,BASE,ROOT,queue,read,write,sha,catalog,done


def representative():
    destination=D/'r2m_final_v1'/'videos';destination.mkdir(parents=True,exist_ok=True)
    videos=[];seen=set();rendered=False
    for item in sorted(catalog(),key=lambda i:int(i['scene_family'][1:])):
        if item.get('input_revision')!='R2M_PROPRIO_SENSOR_ASSUMPTIONS_V1' or item['id'] not in done():continue
        if item['scene_family'] in seen:continue
        source=Path(item['run'])
        if not all((source/n).exists() for n in ('online_decision_trace.json','native_states.npz','summary.json')):continue
        seen.add(item['scene_family'])
        output=destination/f'{item["scene_family"]}_R2M_actual_{item["id"][-20:]}_captions3.mp4'
        proof=output.with_suffix('.json');failure=output.with_name(output.stem+'_failure.json')
        if not output.exists() and not proof.exists() and not failure.exists() and not rendered:
            with queue.queue_lock():
                ledger=read(BASE/'budget_ledger.json');eid='R2M_FINAL_VIDEO_CAPTIONS3_'+item['id']
                if not any(x.get('event_id')==eid for x in ledger['events']):
                    event=copy.deepcopy(ledger['events'][-1]);event.update(version=event['version']+1,event_id=eid,utc=queue.now(),
                        additional_native_invocations=1,new_total_native_invocations=event['new_total_native_invocations']+1,
                        additional_training_updates=0,queue_family='r2m_final_video',authorization='Owner R2-M FINAL DEVELOPMENT section16',
                        reason='One representative actual new R2-M robot+cloth state replay with saved online inference; no synthetic physics')
                    ledger['events'].append(event);write(BASE/'budget_ledger.json',ledger)
            queue.resources()
            with np.load(source/'native_states.npz') as z:end=float(z['time'][-1])
            command=[sys.executable,'-u',str(ROOT/'scripts/round4070_g/render_sim5090_falcon_skills.py'),
                '--source',str(source),'--output',str(output),'--end-s',str(end),'--wall-limit-s','900','--online-diagnostic']
            try:
                with output.with_suffix('.render.log').open('a') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT)
                    write(destination.parent/'RENDER_STATUS.json',dict(utc=queue.now(),status='RUNNING',
                        coordinator_pid=os.getpid(),renderer_pid=child.pid,source_episode=item['id'],output=str(output),
                        new_physics=False,Kit_scope='single shared Kit renderer lock; causal recorded states only'))
                    try:code=child.wait(timeout=990)
                    except subprocess.TimeoutExpired:
                        child.terminate()
                        try:child.wait(timeout=15)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                        raise
                    if code:raise subprocess.CalledProcessError(code,command)
                    write(destination.parent/'RENDER_STATUS.json',dict(utc=queue.now(),status='COMPLETED',renderer_pid=None,source_episode=item['id'],output=str(output),new_physics=False))
            except Exception as exc:
                write(failure,dict(status='RENDER_FAILED',error=str(exc),source=str(source),no_physics_repeated=True))
            rendered=True
        if proof.exists():
            p=read(proof)
            if p.get('status')!='VERIFIED' or sha(output)!=p.get('mp4_sha256'):raise ValueError('R2M_VIDEO_IDENTITY_OR_FULL_DECODE_QA_FAILED')
            videos.append(dict(scene=item['scene_family'],id=item['id'],path=str(output),proof=str(proof),frames=p['frames'],duration_s=p['duration_s'],sha256=sha(output),
                actual_R2M_online_physics=True,presentation='Replay of actual robot AND dynamic cloth, saved causal model predictions only; 10Hz source; no interpolation'))
    write(destination.parent/'VIDEO_INDEX.json',dict(videos=videos,reference_videos_never_R2M_evidence=True))
    (destination.parent/'VIDEO_INDEX.md').write_text('新R2-M真实在线运行的机器人、布料和已保存概率同步回放；1920×1080、10Hz原始记录；不补帧。每片完成全帧解码及黑帧检查。\n\n'+
        '\n'.join(f'- [{v["scene"]} / R2-M]({v["path"]})：{v["duration_s"]:.1f}s，{v["frames"]}帧。' for v in videos)+'\n')
    return rendered


if __name__=='__main__':representative()
