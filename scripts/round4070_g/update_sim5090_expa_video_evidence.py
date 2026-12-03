"""Update only post-run cards after independent evidence becomes available.

Preserve the prior video, all actual frames/times and saved model predictions.
This CPU-only annotation never launches Kit or re-executes physics.
"""
import copy,csv,json,subprocess
from pathlib import Path
import cv2
import numpy as np
from run_sim5090_core_v4_experiment_a import A,read,write,sha
from report_sim5090_experiment_a import R


def main():
    index=read(R/'VIDEO_INDEX.json');row=next(v for v in index['videos']if v['kind']=='online')
    if row.get('evidence_annotation_revision')=='INDEPENDENT_FACE_REFERENCE_POSTRUN_V1':
        return
    source=Path(row['path']);proof=read(row['proof_path'])
    if sha(source)!=proof['mp4_sha256'] or not row.get('controlled_stance_banner'):
        raise ValueError('UNVERIFIED_SOURCE_OR_MISSING_CONTROLLED_STANCE_NOTICE')
    results={r['id']:r for r in csv.DictReader((R/'ONLINE_TRIALS.csv').open())}
    ranges=[];at=0;cards=[]
    for part,old in zip(proof['segments'],proof['postrun_cards']):
        at+=part['frames'];n=old['frames'];trial=results[Path(part['source']).name]
        picture=np.full((1080,1920,3),(35,43,52),np.uint8)
        lines=['POST-RUN INDEPENDENT EVIDENCE AUDIT',
               'Actual online method: '+trial['method']+' | decision: '+str(trial['decision']),
               'Independent obstacle reference: '+trial['label'],
               'Actual execution: '+str(trial.get('execution_status')),
               'Reference: '+trial['reference_reason'],
               'For hidden wall: geometry + cloth interaction; direct hand/wall contact NOT certified.',
               'A1 DEVELOPMENT / UNCALIBRATED | different episodes are separate segments.']
        for j,line in enumerate(lines):
            cv2.putText(picture,line,(55,240+85*j),cv2.FONT_HERSHEY_SIMPLEX,.66,(245,247,250),2,cv2.LINE_AA)
        cv2.putText(picture,'CONTROLLED_INITIAL_STANCE | saved causal predictions unchanged | labels appear only after each run',
                    (22,1066),cv2.FONT_HERSHEY_SIMPLEX,.65,(245,247,250),2,cv2.LINE_AA)
        ranges.append((at,at+n,picture));at+=n
        cards.append(dict(episode_id=trial['id'],reference_label=trial['label'],
                          reference_reason=trial['reference_reason'],start_frame=at-n,frames=n,
                          actual_execution=trial.get('execution_status'),post_run_only=True))
    if at!=proof['frames']:
        raise ValueError('SOURCE_SEGMENT_CARD_ACCOUNTING')
    target=source.with_name(source.stem+'_reference_v1.mp4')
    raw=target.with_name(target.stem+'_encoding.mp4')
    if target.exists() or raw.exists():
        raise ValueError('PRESERVE_EXISTING_ANNOTATION')
    cap=cv2.VideoCapture(str(source));fps=float(cap.get(cv2.CAP_PROP_FPS))
    writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,1080))
    if not writer.isOpened():
        raise RuntimeError('ENCODER_UNAVAILABLE')
    count=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        for start,end,picture in ranges:
            if start<=count<end:frame=picture;break
        writer.write(frame);count+=1
    cap.release();writer.release()
    if count!=proof['frames']:
        raise ValueError('SOURCE_DECODE_COUNT')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(raw),'-an','-c:v','libx264',
                    '-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],
                   check=True,timeout=180)
    cap=cv2.VideoCapture(str(target));decoded=black=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        if frame.shape[:2]!=(1080,1920):raise ValueError('WRONG_RESOLUTION')
        black+=bool(np.mean(frame[::8,::8].max(2)<=2)>.98);decoded+=1
    cap.release()
    if decoded!=count or black:
        raise ValueError('ANNOTATION_DECODE_FAILURE')
    revision=A/'FACE_PROXIMITY_EVIDENCE_REVISION_V1.json'
    out=copy.deepcopy(proof);out.update(mp4_sha256=sha(target),frames=decoded,black_frames=black,
        annotation_source_video=str(source),annotation_source_sha256=sha(source),
        evidence_annotation_revision='INDEPENDENT_FACE_REFERENCE_POSTRUN_V1',
        reference_evidence_revision_sha256=sha(revision),
        reference_evidence_snapshot_sha256=sha(A/'REFERENCE_EVIDENCE.json'),
        postrun_cards=cards,actual_physics_reexecuted=False)
    write(target.with_suffix('.json'),out)
    row.update(path=str(target),proof_path=str(target.with_suffix('.json')),sha256=sha(target),
               evidence_annotation_revision=out['evidence_annotation_revision'])
    for entry,card in zip(row['sources'],cards):entry['label']=card['reference_label']
    write(R/'VIDEO_INDEX.json',index)
    (R/'VIDEO_INDEX.md').write_text('# Experiment A 视频索引\n\n1920×1080，真实10Hz采样；机器人与布料同一步保存状态，无补帧、无重跑物理。ONLINE 合集来自真实在线控制，概率只读取已保存的因果预测；独立参考仅显示在运行后卡片。6cm参考经独立三角面交互审计补齐，原U版本视频仍保留。\n\n'+
        '\n'.join(f"- [{v['video_id']}]({v['path']})；SHA256 `{v['sha256']}`。"for v in index['videos'])+'\n')
    print(json.dumps(dict(status='VERIFIED',path=str(target),frames=decoded,duration_s=decoded/fps,black_frames=black)))


if __name__=='__main__':main()
