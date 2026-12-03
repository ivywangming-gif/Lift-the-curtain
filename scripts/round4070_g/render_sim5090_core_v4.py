"""Three original-state V4 diagnostics, using the existing single-Kit renderer.

Replays saved robot AND deforming-cloth samples at their original 10 Hz.
Does not run a new policy or manufacture post-termination observations.
"""
import argparse, copy, subprocess, sys
import numpy as np
from run_sim5090_core_v4 import ROOT, BASE, V, REP, CAT, queue, read, write, sha


def render(specs):
    index=[]
    for episode,name in specs:
        source=BASE/'ordinary_skills_queue'/episode
        result=read(source/'ordinary_skill_result.json')
        if not (source/'cloth_states.npz').exists():raise ValueError('NO_RELIABLE_CLOTH_REPLAY:'+episode)
        target=V/'videos'/(name+'.mp4');target.parent.mkdir(exist_ok=True,parents=True)
        if target.exists():
            if not target.with_suffix('.json').exists() or read(target.with_suffix('.json'))['mp4_sha256']!=sha(target):
                raise ValueError('PRESERVE_UNVERIFIED_VIDEO:'+str(target))
        else:
            with queue.queue_lock():
                ledger=read(BASE/'budget_ledger.json');event_id='CORE_V4_VIDEO_'+name
                if not any(e.get('event_id')==event_id for e in ledger['events']):
                    last=ledger['events'][-1];e=copy.deepcopy(last)
                    e.update(version=last['version']+1,event_id=event_id,utc=queue.now(),additional_native_invocations=1,
                             new_total_native_invocations=last['new_total_native_invocations']+1,additional_training_updates=0,
                             reason='Owner Core V4: original-state robot and cloth multiview diagnostic; renderer only, no new physical episode',
                             authorization='Owner Core V4 explicit instruction',queue_family='core_v4_video')
                    ledger['events'].append(e);write(BASE/'budget_ledger.json',ledger)
            with np.load(source/'native_states.npz',allow_pickle=False)as d:end=float(d['time'][-1])
            queue.resources()
            command=[sys.executable,'-u',str(ROOT/'scripts/round4070_g/render_sim5090_falcon_skills.py'),
                     '--source',str(source),'--output',str(target),'--start-s','0','--end-s',str(end),
                     '--wall-limit-s','1500','--alignment-diagnostic']
            with (V/(name+'_render.log')).open('a')as log:
                subprocess.run(command,cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1650)
        proof=read(target.with_suffix('.json'))
        if proof['status']!='VERIFIED':raise ValueError('VIDEO_NOT_VERIFIED')
        index.append(dict(episode_id=episode,path=str(target),physical_error=result.get('physical_error'),
                          technical_error=result.get('technical_error'),full_return=result.get('acceptance',{}).get('full_return'),**proof))
        write(V/'VIDEO_INDEX.json',dict(videos=index,actual_recorded_cloth=True,no_new_physics=True,no_model_predictions=True))
    write(REP/'CORE_V4_VIDEO_INDEX.json',read(V/'VIDEO_INDEX.json'))
    lines=['# Core V4 实际状态视频','','原始同步机器人与布料状态，1920×1080、10 Hz；无补帧，无重新随机仿真。部署传感器仍为机载 RGB-D 与本体感知。','']
    for row in index:
        lines.extend([f"- [{row['episode_id']}]({row['path']})：{row['frames']} 帧，{row['duration_s']:.1f} 秒，完整回位={row['full_return']}。"])
    (REP/'CORE_V4_VIDEO_INDEX.md').write_text('\n'.join(lines)+'\n')
    return index


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--specs',required=True);a=p.parse_args()
    render(read(a.specs)['specs'])
