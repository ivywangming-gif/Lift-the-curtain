"""Replace an occluded auxiliary view with explicitly labelled native-data XY.

Preserves side-follow camera, overhead hand camera, and actual onboard RGB-D.
This is an audit plot of saved same-tick states, not another camera or physics.
"""
import argparse,subprocess
from pathlib import Path
import cv2
import numpy as np
from run_sim5090_v1 import read,write,sha

def annotate(source):
    evidence=read(source.with_suffix('.json'));assert evidence['status']=='VERIFIED'
    run=Path(evidence['source']);target=source.with_name(source.stem+'_audited.mp4')
    if target.exists():
        assert read(target.with_suffix('.json'))['mp4_sha256']==sha(target);return
    native=dict(np.load(run/'native_states.npz'));cloth=dict(np.load(run/'cloth_states.npz'));body=dict(np.load(run/'standing_trace.npz'))
    assert evidence['fps']==10 and len(native['time'])==evidence['frames']
    assert np.allclose(native['time'],cloth['time'],rtol=0,atol=1e-7)
    indices=np.searchsorted(body['step'],cloth['step']);assert np.array_equal(body['step'][indices],cloth['step'])
    config=read(run/'run_config.json');protocol=read(config['standing_protocol']);hand=0 if protocol['passage_side']=='right'else 1
    rest=np.load(run/'cloth_guard_200hz/native_rest.npz')['positions'];result=read(run/'ordinary_skill_result.json');wall=result['feedback_v34'].get('minimum_refined_wall_clearance_m')
    xlow=min(float(native['root'][:,0,0].min())-.3,float(rest[:,0].min())-.2);xhigh=max(float(native['root'][:,0,0].max())+.4,2.)
    def project(p):
        p=np.asarray(p);return np.column_stack([np.clip(12+(p[:,0]-xlow)/(xhigh-xlow)*455,1,478),np.clip(190-p[:,1]/1.05*110,68,250)]).astype(int)
    rest_uv=project(rest);tips=body['tip'][indices,hand];tip_uv=project(tips);root_uv=project(native['root'][:,0,:3])
    cap=cv2.VideoCapture(str(source));temp=target.with_name(target.stem+'_encoding.mp4');writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),10.,(1920,1080));assert writer.isOpened()
    index=0;qa=[]
    while True:
        ok,frame=cap.read()
        if not ok:break
        assert frame.shape[:2]==(1080,1920)and index<len(indices)
        panel=np.full((295,480,3),26,np.uint8)
        def text(s,y,color=(245,245,245)):cv2.putText(panel,s,(9,y),cv2.FONT_HERSHEY_SIMPLEX,.40,color,1,cv2.LINE_AA)
        text('NATIVE DATA XY / POST-RUN AUDIT',18);text('Saved cloth + hand; NOT an extra camera',37)
        text('Green=rest cloth; blue=current; pink=active hand',55)
        uv=project(cloth['positions'][index]);panel[rest_uv[:,1],rest_uv[:,0]]=(50,140,50);panel[uv[:,1],uv[:,0]]=(255,170,50)
        if index:cv2.polylines(panel,[tip_uv[:index+1]],False,(255,90,255),1);cv2.polylines(panel,[root_uv[:index+1]],False,(130,130,130),1)
        cv2.circle(panel,tuple(tip_uv[index]),5,(255,90,255),-1);cv2.circle(panel,tuple(root_uv[index]),7,(240,240,240),1)
        text(f"Actual t={native['time'][index]:.2f}s / {body['phase'][indices[index]]}",270)
        text('Refined native wall min='+('not queried'if wall is None else f'{1000*wall:.1f}mm')+'; contacts='+str(result['feedback_v34']['native_sidewall_contact_points']),289)
        frame[25:320,1420:1900]=panel
        writer.write(frame)
        if index in (min(300,len(indices)-1),len(indices)-1):
            image=target.with_name(target.stem+f'_qa_{index:04d}.jpg');assert cv2.imwrite(str(image),frame);qa.append(str(image))
        index+=1
    cap.release();writer.release();assert index==evidence['frames']
    subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(temp),'-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True,timeout=180)
    cap=cv2.VideoCapture(str(target));decoded=0;black=0
    while True:
        ok,f=cap.read()
        if not ok:break
        assert f.shape[:2]==(1080,1920);decoded+=1;black+=int(np.mean(f[::8,::8].max(2)<=2)>.98)
    cap.release();assert decoded==index and not black
    write(target.with_suffix('.json'),dict(evidence,status='VERIFIED',mp4_sha256=sha(target),source_camera_video=str(source),source_camera_video_sha256=sha(source),native_xy_plot_NOT_camera=True,geometry_for_postrun_audit_only=True,raw_video_preserved=True,frames=decoded,black_frames=black,actual_frame_qa_images=qa,annotator_sha256=sha(Path(__file__))))
    temp.unlink();print(target,decoded,'frames verified',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);a=p.parse_args();annotate(a.source)
