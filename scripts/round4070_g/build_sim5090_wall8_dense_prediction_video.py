"""Compose genuine synchronized RGB with saved Validation predictions only.

No Kit launch, interpolation, model inference, changed physics or labels.
Dense saved 200 Hz causal model scores are revealed at their real availability times. The
ground truth is withheld until reference exploration has actually finished.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np
from run_sim5090_v1 import ROOT,read,sha,write

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'


def build(destination):
    prediction=OUT/'natural_learning/m1_density20_validation_v1/validation_predictions.json'
    saved=read(prediction)
    episode=next(e for e in saved['episodes'] if e['scene_id']=='BI_B_WALL_08CM')
    source=OUT/'raw'/episode['run_id']
    folders=list((OUT/'videos_v4').glob(episode['run_id']+'_render*/video_quality.json'))
    if not folders:raise ValueError('No reliable original video')
    original=folders[0].parent;quality=read(folders[0]);summary=read(source/'summary.json')
    if quality['status']!='PASS' or not quality['synchronized_cloth_replayed']:raise ValueError('No actual cloth replay')
    for view,stats in quality['views'].items():
        if sha(original/(view+'.mp4'))!=stats['mp4_sha256']:raise ValueError('Original RGB bytes changed')
    history=OUT/'natural_diagnostic_histories'/episode['run_id']
    meta=read(history/'metadata.json')
    with np.load(history/'observations.npz',allow_pickle=False) as f:prefix_times=f['timestamps'].copy()
    # These absolute native times are the actual saved observation times.
    points=[]
    for fraction,row in episode['methods']['M1_SHARED_HAND_ACTION'][0]['fraction_outputs'].items():
        n=max(1,int(round(len(prefix_times)*float(fraction))))
        points.append(dict(fraction=float(fraction),native_time_s=float(prefix_times[n-1]),
            probability_left=row['sigmoid_scores'][0],probability_right=row['sigmoid_scores'][1]))
    points.sort(key=lambda p:p['native_time_s'])
    dense_folder=OUT/'natural_learning/wall8_dense_validation_diagnostic_v1'
    dense_manifest=read(dense_folder/'prediction_manifest.json')
    dense_path=dense_folder/'dense_predictions.npz'
    if sha(dense_path)!=dense_manifest['dense_prediction_sha256'] or dense_manifest['episode']!=episode['run_id']:
        raise ValueError('Dense saved prediction source differs')
    with np.load(dense_path,allow_pickle=False) as f:
        dense_times=f['timestamps'].copy();dense_elapsed=f['time_from_extension_s'].copy()
        model_index=list(f['model_names']).index('M1_SHARED_HAND_ACTION_40700')
        dense_scores=f['probabilities'][model_index].copy()

    with np.load(source/'synchronized_bilateral_diagnostic.npz',allow_pickle=False) as f:
        raw={k:f[k].copy() for k in ('physics_time_s','hand_pos','q','q_cmd','pd_effort_proxy','root')}
    times=np.array(quality['actual_source_physics_times_s'])
    assert len(times)==quality['views']['front']['decoded_frames']
    indexes=np.searchsorted(raw['physics_time_s'],times)
    if not np.allclose(raw['physics_time_s'][indexes],times,atol=1e-7):raise ValueError('RGB and telemetry clocks differ')
    if destination.exists():raise FileExistsError('Composite video is append-only')
    destination.mkdir(parents=True)
    target=destination/'wall8_offline_dense_prediction_reversal.mp4'
    captures=[cv2.VideoCapture(str(original/(v+'.mp4'))) for v in ('front','side','hand_closeup')]
    writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','10',
        '-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],stdin=subprocess.PIPE)
    def text(img,line,y,color=(230,230,230),scale=.6):cv2.putText(img,line,(18,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    start=time.monotonic()
    try:
        for frame,(timestamp,index) in enumerate(zip(times,indexes)):
            if time.monotonic()-start>1200:raise RuntimeError('CPU composite wall limit')
            canvas=np.zeros((1080,1920,3),np.uint8)
            for cap,(x,y) in zip(captures,((0,0),(960,0),(0,540))):
                ok,img=cap.read()
                if not ok:raise ValueError('Original RGB prematurely ended')
                canvas[y:y+540,x:x+960]=cv2.resize(img,(960,540),interpolation=cv2.INTER_AREA)
            panel=canvas[540:,960:]
            text(panel,'OFFLINE: saved dense M1 seed 40700 scores',28,(40,210,255),.7)
            text(panel,'Real G1 + cloth states | 10 Hz | no interpolation',54)
            text(panel,f'BI_B_WALL_08CM  native t={timestamp:.2f}s',80)
            dense_index=np.searchsorted(dense_times,timestamp,side='right')-1
            if dense_index>=0:
                last=min(dense_index,len(dense_times)-1);score=dense_scores[last]
                text(panel,f'Saved causal score: P_L={score[0]:.4f} P_R={score[1]:.4f}',108)
            else:text(panel,'Prediction pending: exploration has not begun',108)
            if timestamp>=meta['actual_physics_cutoff_boundary_time_s']:
                text(panel,'POSTHOC independent reference outcome: L=B R=B',136,(60,170,255))
            else:text(panel,'Reference labels withheld until exploration cutoff',136)
            text(panel,'Q_CONTINUE: unavailable for this frozen model',162)
            text(panel,'No model stopping/control executed in this recording',188)
            plane=summary['initial_surface_plane_x_m']
            depth=1000*(raw['hand_pos'][index,:,0]-plane)
            tracking=raw['q_cmd'][index,15:]-raw['q'][index,15:]
            effort=raw['pd_effort_proxy'][index,15:]
            text(panel,f'FK world +X depth L/R: {depth[0]:.1f}/{depth[1]:.1f} mm',215)
            text(panel,f'Tracking RMS L/R: {np.linalg.norm(tracking[:7])/np.sqrt(7):.3f}/{np.linalg.norm(tracking[7:])/np.sqrt(7):.3f} rad',241)
            text(panel,f'Effort proxy RMS L/R: {np.linalg.norm(effort[:7])/np.sqrt(7):.2f}/{np.linalg.norm(effort[7:])/np.sqrt(7):.2f} Nm',267)
            text(panel,f'Actual root +X displacement: {raw["root"][index,0]-raw["root"][0,0]:.2f} m',293)
            x0,y0,w,h=70,480,800,140
            cv2.line(panel,(x0,y0),(x0+w,y0),(150,150,150),1);cv2.line(panel,(x0,y0),(x0,y0-h),(150,150,150),1)
            if dense_index>=0:
                last=min(dense_index,len(dense_times)-1)
                ids=np.unique(np.r_[np.arange(0,last+1,5),last])
                xx=x0+(w*dense_elapsed[ids]/32.).astype(int)
                for side,color in ((0,(80,210,80)),(1,(255,170,40))):
                    yy=y0-(h*dense_scores[ids,side]).astype(int)
                    line=np.stack((xx,yy),-1).astype(np.int32)
                    if len(line)>1:cv2.polylines(panel,[line],False,color,1,cv2.LINE_AA)
            text(panel,'Only past saved causal outputs; no online stop action',517)
            writer.stdin.write(canvas.tobytes())
    finally:
        for cap in captures:cap.release()
        writer.stdin.close()
        code=writer.wait(timeout=120)
    if code:raise RuntimeError('H264 encoding failed')
    cap=cv2.VideoCapture(str(target));count=black=0
    while True:
        ok,img=cap.read()
        if not ok:break
        count+=1;black+=int(img.std()<2)
    cap.release()
    if count!=len(times) or black:raise ValueError('Composite frame integrity failed')
    report=dict(status='PASS',decoded_frames=count,black_frames=black,fps=10,duration_s=count/10,
        resolution=[1920,1080],video_sha256=sha(target),source_quality=str(folders[0].relative_to(ROOT)),
        source_quality_sha256=sha(folders[0]),saved_prediction_path=str(prediction.relative_to(ROOT)),saved_prediction_sha256=sha(prediction),
        revealed_saved_prefix_points=points,posthoc_label_reveal_time_s=meta['actual_physics_cutoff_boundary_time_s'],
        actual_source_physics_times_s=times.tolist(),source_indices=indexes.tolist(),dense_prediction_sha256=sha(dense_path),dense_prediction_manifest_sha256=sha(dense_folder/'prediction_manifest.json'),model_inference_calls=0,
        physics_steps=0,online_control=False,source_script_sha256=sha(__file__),
        scope='Actual recorded 5m approach/continuous probe/diagnostic navigation, not model-controlled early stopping. No confidence or safety guarantee from this single Validation episode.')
    write(destination/'video_quality.json',report);print('ACTUAL_COMPOSITE',str(target),count,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    build(parser.parse_args().output.resolve())
