"""At most eight original-state composites, serial with physics and training."""
import subprocess
import sys
import time
from datetime import datetime,timezone
import cv2
from run_sim5090_v1 import ROOT,read,sha,write
from run_sim5090_v3_queue import runtime_environment

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5'


def inspect(path):
    reader=cv2.VideoCapture(str(path));fps=reader.get(cv2.CAP_PROP_FPS);n=0;black=0
    while True:
        ok,frame=reader.read()
        if not ok:break
        n+=1;black+=int((frame[::8,::8].max(2)<=2).mean()>.98)
    reader.release()
    if n<=0 or black or fps<=0:raise ValueError('Missing/black/undecodable video')
    return dict(frames=n,fps=fps,duration_s=n/fps,black_frames=black,sha256=sha(path))


def advance_videos(manifest,completed,diagnostic_task=None):
    folder=OUT/'representative_videos';folder.mkdir(exist_ok=True)
    index=folder/'index.json';entries=read(index) if index.exists() else []
    if len(entries)>=8:return dict(status='VIDEO_LIMIT_REACHED',maximum=8)
    if diagnostic_task and any(e.get('failure_diagnostic') for e in entries):return dict(status='ONE_FAILURE_DIAGNOSTIC_ALREADY_RECORDED')
    # Finish action validation before low-priority rendering; never spawn a
    # second Kit. Each scene has just one bounded rendering invocation.
    stage_a={t['task_id'] for t in manifest['tasks'] if t['stage']=='A_ACTION_VALIDATION'}
    done={r['task_id'] for r in completed}
    if not diagnostic_task and not stage_a.issubset(done):return dict(status='WAITING_FOR_ACTION_VALIDATION',completed=len(entries))
    for scene in manifest['video_scenes'][:8]:
        if any(e['scene_id']==scene for e in entries):continue
        candidates=[r for r in completed if r['scene_id']==scene and
            ((diagnostic_task and r['task_id']==diagnostic_task) or (not diagnostic_task and r['status']=='REFERENCE_AUDITED' and not r.get('protocol_retired_from_current_cohort')))]
        if not candidates:continue
        row=candidates[0];target=folder/row['task_id'];raw=ROOT/row['raw_path'];log=folder/(row['task_id']+'.log')
        record=dict(scene_id=scene,task_id=row['task_id'],source_run=row['raw_path'],status='STARTED',
            replay='Actual 10 Hz robot + cloth nodes + dynamic bodies, no interpolation or new physical observations',
            model_predictions='Not available: no trained V5 model claimed',failure_diagnostic=bool(diagnostic_task),
            outcome='TECHNICAL_STOP; NOT A BLOCKED LABEL' if diagnostic_task else row.get('side_label'),
            source_summary_sha256=sha(raw/'summary.json'))
        entries.append(record);write(index,entries)
        try:
            with log.open('a') as h:
                argv=[sys.executable,'-u',str(ROOT/'scripts/round4070_g/sim5090_video_replay_natural_v5.py'),
                    '--source',str(raw),'--output',str(target),'--g1','--render-time-limit-s','900']
                if diagnostic_task:argv+=['--start-time-s','80','--end-time-s','172']
                child=subprocess.Popen(argv,cwd=ROOT,env=runtime_environment(),stdout=h,stderr=subprocess.STDOUT)
                start=time.monotonic()
                while child.poll() is None:
                    state=read(OUT/'state.json');state.update(status='RENDERING_RECORDED_REPRESENTATIVE',
                        heartbeat_utc=datetime.now(timezone.utc).isoformat(),child_pid=child.pid,
                        video_task=row['task_id']);write(OUT/'state.json',state)
                    if time.monotonic()-start>1050:child.terminate()
                    if time.monotonic()-start>1080:child.kill()
                    time.sleep(5)
                if child.returncode:raise RuntimeError('Renderer return '+str(child.returncode))
            quality=read(target/'video_quality.json')
            if quality['status']!='PASS':raise ValueError('Actual RGB quality failed')
            output=folder/(row['task_id']+'_composite.mp4')
            subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(target/'front.mp4'),'-i',str(target/'side.mp4'),
                '-i',str(target/'hand_closeup.mp4'),'-filter_complex',
                '[0:v]scale=640:360[a];[1:v]scale=640:360[b];[2:v]scale=640:360[c];[a][b][c]hstack=inputs=3[v]',
                '-map','[v]','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',
                '-movflags','+faststart',str(output)],check=True,timeout=180)
            info=inspect(output)
            if info['frames']!=quality['views']['front']['decoded_frames']:raise ValueError('Composite dropped frames')
            record.update(status='VERIFIED',path=str(output.relative_to(ROOT)),quality=info)
            # Keep only the requested composite; remove only our NEW temporary
            # view MP4s after independent composite verification. Old videos stay.
            for view in ('front','side','hand_closeup'):(target/(view+'.mp4')).unlink()
        except Exception as exc:record.update(status='TECHNICAL_RENDER_FAILURE',reason=str(exc))
        write(index,entries)
        (folder/'VIDEO_INDEX.md').write_text('\n'.join(['# V5 actual-state composites','',
            '10 Hz actual recorded states; no synthetic intermediate observations. Offline models have not controlled these actions.','']+
            [f"- {e['scene_id']}: {e.get('path',e['status'])}" for e in entries])+'\n')
        break
    return dict(status='BOUNDED_LOW_PRIORITY_VIDEO_QUEUE',completed=sum(e['status']=='VERIFIED' for e in entries),
                failed=sum(e['status']=='TECHNICAL_RENDER_FAILURE' for e in entries),maximum=8,index=str(index.relative_to(ROOT)))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--diagnostic-task',required=True);a=p.parse_args()
    print(advance_videos(read(OUT/'campaign_manifest.json'),read(OUT/'state.json')['completed'],a.diagnostic_task))
