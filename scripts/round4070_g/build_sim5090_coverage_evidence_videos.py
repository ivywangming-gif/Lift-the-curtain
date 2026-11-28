"""CPU composites of real coverage17 RGB and synchronized telemetry.

No Kit, physical replay, interpolation, inference or manufactured predictions.
The three original views already contain recorded G1 AND cloth deformation.
"""
import argparse
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np
from run_sim5090_v1 import ROOT, read, sha, write

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
DEST = OUT/'videos_memory/coverage17_actual_interaction_v1'


def build(original):
    quality = read(original/'video_quality.json')
    run_id = quality['source_run']; source = OUT/'raw'/run_id
    summary = read(source/'summary.json')
    if quality['status'] != 'PASS' or summary['status'] != 'V4_MOTION_DIAGNOSTIC_PASS':
        return
    target_dir = DEST/run_id
    if (target_dir/'video_quality.json').exists():
        saved = read(target_dir/'video_quality.json')
        if sha(target_dir/'actual_interaction.mp4') != saved['video_sha256']:
            raise ValueError('Composite bytes changed')
        return
    if target_dir.exists():
        raise FileExistsError('Incomplete composite preserved; use a new output revision')
    views = ('front','side','hand_closeup')
    for view in views:
        if sha(original/(view+'.mp4')) != quality['views'][view]['mp4_sha256']:
            raise ValueError('Source RGB changed')
    with np.load(source/'synchronized_bilateral_diagnostic.npz', allow_pickle=False) as f:
        raw = {k:f[k].copy() for k in ('physics_time_s','hand_pos','q','q_cmd','pd_effort_proxy','root','step')}
    times = np.asarray(quality['actual_source_physics_times_s'])
    ids = np.searchsorted(raw['physics_time_s'], times)
    if not np.allclose(raw['physics_time_s'][ids],times,atol=1e-7):
        raise ValueError('RGB/telemetry ticks differ')
    fps = float(quality['fps'])
    if len(times) > 1 and not np.allclose(np.diff(times),1/fps,atol=1e-6):
        raise ValueError('Nonuniform source clock; do not invent uniform video time')
    target_dir.mkdir(parents=True)
    target = target_dir/'actual_interaction.mp4'
    caps = [cv2.VideoCapture(str(original/(v+'.mp4'))) for v in views]
    writer = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24',
        '-s','1920x1080','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-threads','2',
        '-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],stdin=subprocess.PIPE)
    def text(panel,line,y,color=(230,230,230),size=.58):
        cv2.putText(panel,line,(20,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    start = time.monotonic()
    try:
        for t,i in zip(times,ids):
            if time.monotonic()-start > 1200:
                raise RuntimeError('CPU video wall limit')
            canvas = np.zeros((1080,1920,3),np.uint8)
            for cap,(x,y) in zip(caps,((0,0),(960,0),(0,540))):
                ok,img = cap.read()
                if not ok:
                    raise ValueError('Original RGB ended early')
                canvas[y:y+540,x:x+960] = cv2.resize(img,(960,540),interpolation=cv2.INTER_AREA)
            panel = canvas[540:,960:]
            scene = summary['scene_id']
            text(panel,'ACTUAL RECORDED INTERACTION | NOT MODEL CONTROL',35,(40,210,255),.65)
            text(panel,scene,76,(230,230,230),.65)
            text(panel,run_id[:100],110,size=.4)
            text(panel,f'Native time {t:.3f} s | {fps:g} genuine RGB samples/s',152)
            events = [e for e in summary.get('motion_phase_events',[]) if e['control_step']<=int(raw['step'][i])]
            text(panel,'Phase: '+str(events[-1]['phase'] if events else 'RECORDED_STATE'),190)
            depth = 1000*(raw['hand_pos'][i,:,0]-summary['initial_surface_plane_x_m'])
            text(panel,f'FK link +X depth L/R: {depth[0]:.1f} / {depth[1]:.1f} mm',232)
            text(panel,'FK link origins are not palm contact surfaces.',263)
            error = raw['q_cmd'][i,15:]-raw['q'][i,15:]
            effort = raw['pd_effort_proxy'][i,15:]
            text(panel,f'Tracking RMS L/R: {np.linalg.norm(error[:7])/np.sqrt(7):.3f} / {np.linalg.norm(error[7:])/np.sqrt(7):.3f} rad',302)
            text(panel,f'Effort proxy RMS L/R: {np.linalg.norm(effort[:7])/np.sqrt(7):.2f} / {np.linalg.norm(effort[7:])/np.sqrt(7):.2f} Nm',341)
            text(panel,f'Actual body +X travel: {raw["root"][i,0]-raw["root"][0,0]:.3f} m',380)
            text(panel,'Predictions / Q_CONTINUE: unavailable; no fabricated output.',424)
            text(panel,'Passage labels require separate candidate outcomes.',463)
            text(panel,'Actual cloth states; no new physics or interpolated frames.',505)
            writer.stdin.write(canvas.tobytes())
    finally:
        for cap in caps:
            cap.release()
        writer.stdin.close()
        code = writer.wait(timeout=120)
    if code:
        raise RuntimeError('Video encoder failed')
    cap = cv2.VideoCapture(str(target)); count = black = 0
    while True:
        ok,img = cap.read()
        if not ok:
            break
        count += 1; black += int(img.std()<2)
    cap.release()
    if count != len(times) or black:
        raise ValueError('Decoded frame integrity failed')
    report = dict(status='PASS',source_run=run_id,source_quality=str((original/'video_quality.json').relative_to(ROOT)),
        source_quality_sha256=sha(original/'video_quality.json'),source_summary_sha256=sha(source/'summary.json'),
        telemetry_sha256=sha(source/'synchronized_bilateral_diagnostic.npz'),source_script_sha256=sha(__file__),
        video_sha256=sha(target),decoded_frames=count,black_frames=black,fps=fps,duration_s=count/fps,
        resolution=[1920,1080],physics_steps=0,model_inference_calls=0,online_control=False,
        labels_shown=False,scope='Genuine recorded natural V4 interaction. Motion success does not certify passage.')
    write(target_dir/'video_quality.json',report)
    print('ACTUAL_COVERAGE_COMPOSITE',run_id,count,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch',action='store_true'); args = parser.parse_args()
    while True:
        state = read(OUT/'continuations/v4_17_coverage_predictive_memory/state.json')
        queues = {j['main_queue'] for j in state.get('completed',[]) if j.get('main_queue')}
        if state.get('job'):
            # A completed main can already have RGB while its independent
            # candidate pair is still running.
            queues.update(p.parent.name for p in (OUT/'queues').glob('v4_17_cover_*/state.json'))
        for name in sorted(queues):
            for row in read(OUT/'queues'/name/'state.json').get('completed',[]):
                video = row.get('video') or {}
                if video.get('status') == 'PASS' and row.get('status') == 'V4_MOTION_DIAGNOSTIC_PASS':
                    build(ROOT/video['path'])
        from build_sim5090_v3_scene56_video_index import build as update_index
        update_index()
        if not args.watch:
            break
        time.sleep(30)


if __name__ == '__main__':
    main()
