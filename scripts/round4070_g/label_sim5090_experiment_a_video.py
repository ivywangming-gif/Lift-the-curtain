"""Add the controlled-start notice to the verified intermediate video only."""
import copy,json,subprocess
from pathlib import Path
import cv2
from run_sim5090_core_v4_experiment_a import read,write,sha
from report_sim5090_experiment_a import R


def main():
    index=read(R/'VIDEO_INDEX.json');row=next(v for v in index['videos']if v['kind']=='online')
    if row.get('controlled_stance_banner'):return
    source=Path(row['path']);proof=read(row['proof_path'])
    if sha(source)!=proof['mp4_sha256']:raise ValueError('INPUT_VIDEO_SHA256')
    source_checks=[]
    for episode in proof['segments']:
        p=Path(episode['source'])/'core_trial_result.json';core=read(p)
        if core['initial_stance']!='CONTROLLED_INITIAL_STANCE':raise ValueError('MIXED_INITIALIZATION')
        source_checks.append(dict(path=str(p),sha256=sha(p),initial_stance=core['initial_stance']))
    target=source.with_name(source.stem+'_controlled.mp4');raw=target.with_name(target.stem+'_encoding.mp4')
    if target.exists()or raw.exists():raise ValueError('PRESERVE_EXISTING_ANNOTATION')
    cap=cv2.VideoCapture(str(source));writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),10.,(1920,1080));n=0
    if not writer.isOpened():raise RuntimeError('ENCODER_UNAVAILABLE')
    while True:
        ok,frame=cap.read()
        if not ok:break
        cv2.rectangle(frame,(0,1035),(1920,1080),(24,30,36),-1)
        cv2.putText(frame,'CONTROLLED_INITIAL_STANCE | A1 DEVELOPMENT / UNCALIBRATED | early BLOCKED; PASS only at full budget',
                    (22,1066),cv2.FONT_HERSHEY_SIMPLEX,.72,(245,247,250),2,cv2.LINE_AA)
        writer.write(frame);n+=1
    writer.release();cap.release()
    if n!=proof['frames']:raise ValueError('SOURCE_DECODE_COUNT')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(raw),'-an','-c:v','libx264','-preset','fast','-crf','20',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True,timeout=180)
    cap=cv2.VideoCapture(str(target));decoded=black=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        if frame.shape[:2]!=(1080,1920):raise ValueError('WRONG_RESOLUTION')
        black+=int(frame[::8,::8].max()<3);decoded+=1
    cap.release()
    if decoded!=n or black:raise ValueError('ANNOTATION_DECODE_FAILURE')
    out=copy.deepcopy(proof);out.update(mp4_sha256=sha(target),frames=decoded,black_frames=black,
        annotation_source_video=str(source),annotation_source_sha256=sha(source),controlled_initial_stance=True,
        controlled_stance_source_checks=source_checks,controlled_stance_banner=True,actual_physics_reexecuted=False)
    write(target.with_suffix('.json'),out)
    row.update(path=str(target),proof_path=str(target.with_suffix('.json')),sha256=sha(target),controlled_stance_banner=True)
    write(R/'VIDEO_INDEX.json',index)
    (R/'VIDEO_INDEX.md').write_text('# Experiment A 视频索引\n\n1920×1080，10Hz 原始状态采样；真实已保存的同一步机器人和布料状态，无重跑物理、无补帧。三个真实 episode 分段显示，并标注 CONTROLLED_INITIAL_STANCE / A1 DEVELOPMENT / UNCALIBRATED。在线预测来自原 episode 的因果 trace；独立参考标签只出现在事后结果卡。\n\n'+
        '\n'.join(f"- [{v['video_id']}]({v['path']})；SHA256 `{v['sha256']}`。"for v in index['videos'])+'\n\n当前合集：普通帘和重帘的独立参考标签 P；6cm 墙在视频生成时仍为 U。模型输出 BLOCKED 与参考 B 不是同一件事。\n')
    print(json.dumps(dict(status='VERIFIED',path=str(target),frames=decoded,duration_s=decoded/10,sha256=sha(target))))


if __name__=='__main__':main()
