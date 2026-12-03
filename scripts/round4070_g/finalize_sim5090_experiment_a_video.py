"""Correct post-run result cards only; preserve verified Kit render and frames."""
from pathlib import Path
import copy,json,subprocess
import cv2
import numpy as np
from run_sim5090_core_v4_experiment_a import A,read,write,sha
from report_sim5090_experiment_a import R


def main():
    index=read(R/'VIDEO_INDEX.json')
    row=next(v for v in index['videos']if v['kind']=='online')
    original=Path(row['path']);proof=read(row['proof_path'])
    if proof.get('annotation_revision')=='AUDITED_POSTRUN_CARDS_V1':return
    if sha(original)!=proof['mp4_sha256']:raise ValueError('SOURCE_VIDEO_HASH')
    target=original.with_name(original.stem+'_audited.mp4')
    folder=target.with_suffix('');folder.mkdir(exist_ok=False)
    sequence=read(original.with_suffix('.sequence.json'))
    entries=[];cards=[]
    for i,(part,spec)in enumerate(zip(proof['segments'],sequence['segments'])):
        segment=original.parent/(original.stem+'_segments')/f'{i:02d}.mp4'
        if sha(segment)!=part['mp4_sha256']:raise ValueError('ACTUAL_SEGMENT_HASH')
        result_path=Path(spec['source'])/'ordinary_skill_result.json'
        result=read(result_path);execution=read(Path(spec['source'])/'experiment_a_execution.json')
        error=result.get('physical_error')or result.get('technical_error')or result.get('failures')
        state=execution['status'];label=spec['reference_label']
        lines=[f"POST-RUN AUDIT | {spec['label']}",f'Actual execution: {state}',
               f'Independent reference: {label}'+(' / NOT YET ESTABLISHED'if label=='U'else''),
               'Physical / technical error: '+str(error or 'NONE'),
               'Different episodes are separate segments. Labels appear only after their run.']
        picture=np.full((1080,1920,3),(35,43,52),np.uint8)
        for j,line in enumerate(lines):
            cv2.putText(picture,line,(70,310+100*j),cv2.FONT_HERSHEY_SIMPLEX,.86,(245,247,250),2,cv2.LINE_AA)
        raw=folder/f'{i:02d}_card_raw.mp4';card=folder/f'{i:02d}_card.mp4'
        writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),10.,(1920,1080))
        if not writer.isOpened():raise RuntimeError('CARD_ENCODER_UNAVAILABLE')
        for _ in range(20):writer.write(picture)
        writer.release()
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(raw),'-an','-c:v','libx264','-preset','fast',
                        '-crf','20','-pix_fmt','yuv420p',str(card)],check=True,timeout=120)
        entries.extend([segment,card]);cards.append(dict(path=str(card),frames=20,reference_label=label,
            actual_execution=state,source_result_sha256=sha(result_path),post_run_only=True))
    listing=folder/'concat.txt';listing.write_text(''.join("file '"+str(p.resolve())+"'\n"for p in entries))
    subprocess.run(['ffmpeg','-nostdin','-v','error','-f','concat','-safe','0','-i',str(listing),'-c','copy',
                    '-movflags','+faststart',str(target)],check=True,timeout=180)
    cap=cv2.VideoCapture(str(target));count=black=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        if frame.shape[:2]!=(1080,1920):raise ValueError('RESOLUTION')
        black+=bool(np.mean(frame[::8,::8].max(2)<=2)>.98);count+=1
    cap.release()
    if count!=proof['frames']or black:raise ValueError('DECODE_COUNT_OR_BLACK_FRAME')
    updated=copy.deepcopy(proof);updated.update(mp4_sha256=sha(target),frames=count,black_frames=black,
        annotation_revision='AUDITED_POSTRUN_CARDS_V1',original_composite=str(original),
        original_composite_sha256=sha(original),postrun_cards=cards,actual_physics_reexecuted=False)
    write(target.with_suffix('.json'),updated)
    row.update(path=str(target),proof_path=str(target.with_suffix('.json')),sha256=sha(target),annotation_revision=updated['annotation_revision'])
    write(R/'VIDEO_INDEX.json',index)
    (R/'VIDEO_INDEX.md').write_text('# Experiment A 视频索引\n\n真实已记录的在线控制及布料状态；1920×1080、10Hz 原始采样，无补帧、无重跑物理。独立标签只显示在运行后的结果卡。\n\n'+
        '\n'.join(f"- [{v['video_id']}]({v['path']})；SHA256 `{v['sha256']}`。"for v in index['videos'])+'\n\n普通帘与重帘有独立 P 参考；该视频中的 6cm 墙参考标签仍为 U，提前 BLOCKED 不计作已验证分类正确。\n')
    print(json.dumps(dict(status='VERIFIED',path=str(target),frames=count,duration_s=count/10,black_frames=black)))


if __name__=='__main__':main()
