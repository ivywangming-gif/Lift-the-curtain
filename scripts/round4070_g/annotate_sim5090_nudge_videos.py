"""Add truthful post-run audit banner to four new videos; originals preserved.

No generated frames/physics/interpolation. SHA, full decode, frame count and
resolution checked. Old videos12-15 are never touched.
"""
import subprocess
from pathlib import Path
import cv2
from run_sim5090_ordinary_skills_queue import OUT,read,write,sha,now


def main():
    req=read(OUT/'ordinary_nudge_video_request_16_19.json');rows=[]
    for spec in req['videos']:
        src=OUT/'videos'/spec['filename'];evidence=read(src.with_suffix('.json'))
        dst=src.with_name(src.stem+'_audited.mp4');proof=dst.with_suffix('.json')
        caption='POST-RUN AUDIT: all-body crossing only; complete cloth release NOT verified.'
        if spec['filename'].startswith('17_'):caption='AUDIT: NO ACTIVE LEFT TRANSLATION; mirror hand motion ran; cloth release NOT verified.'
        if spec['filename'].startswith('18_'):caption='AUDIT: PHYSICAL STOP - cloth node speed 5.054m/s; passage skill FAILED.'
        if not proof.exists():
            if dst.exists():raise RuntimeError('PRESERVE_EXISTING_UNVERIFIED_VIDEO:'+str(dst))
            text=OUT/(src.stem+'_audit_banner.txt');text.write_text(caption+'\n')
            vf="drawbox=x=0:y=1026:w=iw:h=54:color=black@0.85:t=fill,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:textfile="+str(text)+":x=18:y=1041:fontsize=25:fontcolor=yellow"
            subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(src),'-vf',vf,'-c:v','libx264','-preset','fast','-crf','18','-threads','4','-an','-fps_mode','passthrough',str(dst)],check=True)
            capture=cv2.VideoCapture(str(dst));frames=0;size=None
            while True:
                ok,image=capture.read()
                if not ok:break
                size=[image.shape[1],image.shape[0]];frames+=1
            capture.release()
            if frames!=evidence['frames']or size!=[1920,1080]:raise ValueError('ANNOTATED_VIDEO_DECODE_FRAME_MISMATCH')
            data=dict(status='VERIFIED',episode=spec['episode'],source=str(src),source_sha256=sha(src),output=str(dst),mp4_sha256=sha(dst),width=1920,height=1080,fps=10,frames=frames,duration_s=frames/10,caption=caption,all_frames_decoded=True,original_video_unchanged=True,physics_reexecuted=False,interpolation=False,utc=now());write(proof,data)
        else:data=read(proof)
        if data['mp4_sha256']!=sha(dst):raise ValueError('AUDITED_OUTPUT_CHANGED')
        rows.append(data);print('AUDITED_VIDEO_VERIFIED',dst.name,data['frames'],flush=True)
    write(OUT/'ordinary_nudge_audited_video_index.json',dict(videos=rows,original12_15_unchanged=True))

if __name__=='__main__':main()
