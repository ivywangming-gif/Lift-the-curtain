"""Three actual V3 alignment episodes; original cloth/link states only."""
import argparse,copy,subprocess,sys
import numpy as np
from run_sim5090_core_research import ROOT,BASE,OUT,REP,queue
from run_sim5090_v1 import read,write,sha

def render(variant='rgbd_r6'):
    specs=[('BI_B_WALL_NOWALL','09_aligned_ordinary_cloth_actual'),('BI_B_WALL_06CM','10_aligned_wall6_actual'),('BI_C_THREE_MISSING_BOTTOM_LEFT','11_aligned_asymmetric_actual')]
    index=[]
    for sid,name in specs:
        source=BASE/'ordinary_skills_queue'/f'ordinary_core_align_v3_{sid}_{variant}_s7364';target=OUT/'videos'/f'{name}.mp4'
        if not(source/'ordinary_skill_result.json').exists():raise RuntimeError('WAIT_FOR_ACTUAL_NATIVE_RESULT:'+str(source))
        if not(OUT/'alignment_audit_traces'/(source.name+'.json')).exists():raise RuntimeError('WAIT_FOR_ACTUAL_AUDIT_TRACE')
        if target.exists():
            if not target.with_suffix('.json').exists()or read(target.with_suffix('.json')).get('mp4_sha256')!=sha(target):raise RuntimeError('PRESERVE_UNVERIFIED_EXISTING_VIDEO')
        else:
            with queue.queue_lock():
                if not queue.kit_available():raise RuntimeError('WAIT_FOR_SINGLE_KIT_BOUNDARY')
                ledger=read(BASE/'budget_ledger.json');event_id='CORE_ALIGNMENT_VIDEO_VIEW2_EXACT_CLOCK_'+name+'_'+sid
                if not any(e.get('event_id')==event_id for e in ledger['events']):
                    last=ledger['events'][-1];e=copy.deepcopy(last);e.update(version=last['version']+1,event_id=event_id,utc=queue.now(),additional_native_invocations=1,new_total_native_invocations=last['new_total_native_invocations']+1,additional_training_updates=0,reason='Owner explicitly requests actual aligned bimanual overhead/side/hand video; paused synchronized native replay, no new physics',authorization='Current owner Core V1 urgent bimanual alignment request',queue_family='core_alignment_video');ledger['events'].append(e);write(BASE/'budget_ledger.json',ledger)
            with np.load(source/'native_states.npz',allow_pickle=False)as z:end=float(z['time'][-1])
            cmd=[sys.executable,'-u',str(ROOT/'scripts/round4070_g/render_sim5090_falcon_skills.py'),'--source',str(source),'--output',str(target),'--start-s','0','--end-s',str(end),'--wall-limit-s','1500','--alignment-diagnostic']
            with (OUT/(name+'_render.log')).open('a')as log:subprocess.run(cmd,cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1650)
        record=read(target.with_suffix('.json'));assert record['status']=='VERIFIED' and record['black_frames']==0
        index.append(dict(scene_id=sid,path=str(target),**record))
        write(REP/'ALIGNMENT_V3_VIDEO_INDEX.json',dict(videos=index,prior_wall6_before_repair=str(OUT/'videos/07_repaired_wall6_probe_actual.mp4'),same_recorded_cloth_and_robot=True,exact_cloth_contact_callback_not_claimed=True))
        lines=['# 双手对齐修复：实际同步视频','', '全部1920×1080、原始10Hz时采样；暂停状态重放同一episode的机器人和真实布料节点。没有补帧或重新随机仿真。','', '修复前：[原wall6视频]('+str(OUT/'videos/07_repaired_wall6_probe_actual.mp4')+')。','', '|场景|真实视频|时长(s)|解码帧|黑帧|','|---|---|---:|---:|---:|']
        lines +=[f"|{r['scene_id']}|[{r['source'].split('/')[-1]}]({r['path']})|{r['duration_s']}|{r['frames']}|{r['black_frames']}|"for r in index]
        lines+=['','主视角为全身侧面随行；辅助视角为双手/航向俯视和斜前方接触近景，并保留真实机载RGB-D。标注为NO TRAVERSABILITY MODEL。','首次布料接触无精确原生callback，视频不将越过名义平面或AABB近邻当作精确接触时刻。诊断相机不参与控制。']
        (REP/'ALIGNMENT_V3_VIDEO_INDEX.md').write_text('\n'.join(lines)+'\n')
    return index

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variant',default='rgbd_r6');a=p.parse_args();render(a.variant)
