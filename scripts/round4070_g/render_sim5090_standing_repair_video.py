"""Representative05: real repair histories, serial Native replay, no new physics."""
from datetime import datetime,timezone
from pathlib import Path
import subprocess,sys,time
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v3_queue import runtime_environment


def main():
    checkpoint=OUT/'standing_repair_video_checkpoint.json';begin=time.monotonic()
    while True:
        state=read(OUT/'PROGRESS_CHECKPOINT.json')
        write(checkpoint,dict(status='WAITING_FOR_FINITE_PHYSICS_QUEUE',current_job=state.get('current_job'),remaining_jobs=state.get('remaining_jobs'),research_complete=False))
        if not state.get('current_job') and not state.get('remaining_jobs'):break
        if state['status'] not in ('RUNNING','TASK_BOUNDARY','PAUSED_AT_JOB_BOUNDARY'):raise RuntimeError('QUEUE_STOP_READ_CHECKPOINT_NO_RENDER_LAUNCH')
        if time.monotonic()-begin>2700:raise RuntimeError('FINITE_VIDEO_WAIT_EXPIRED')
        time.sleep(10)
    segments=[]
    requested=[('standing_v64_E1_native_tip_empty',12.,17.,'Aligned initial native tips; original FALCON, actual empty calibration'),
        ('standing_v67_nowall_bounded',20.,44.,'New bounded ordinary curtain; inspect actual result and motion'),
        ('standing_v65_rigid',13.,25.,'Board FAILURE: program phases advanced but actual hands did not disengage'),
        *[(f'standing_v65_wall{gap:02d}',14.,23.,f'{gap}cm wall; actual protected/truncated matched history, not BLOCKED supervision') for gap in (2,4,6,8)],
        ('standing_v70_wall02_bias',14.,40.,'2cm wall corrected retreat test; compare actual result'),
        ('standing_v69_rgbd_brake_margin',14.,32.,'Live onboard RGBD approach and brake; truth only in offline evaluation')]
    for name,start,end,label in requested:
        source=OUT/'queue'/name
        if not (source/'native_states.npz').exists():continue
        data=np.load(source/'native_states.npz');actual_end=float(data['time'][-1])
        if (source/'cloth_states.npz').exists():actual_end=min(actual_end,float(np.load(source/'cloth_states.npz')['time'][-1]))
        end=min(end,actual_end)
        if end-start<.2:continue
        segments.append(dict(source=str(source),start_s=start,end_s=end,label=label,
            actual_result_sha256=sha(source/'standing_result.json')))
    if len(segments)<4:raise ValueError('INSUFFICIENT_ACTUAL_VIDEO_SOURCES')
    sequence=OUT/'standing_repair_video_sequence_v68.json';write(sequence,dict(segments=segments,separate_actual_episodes=True,no_invented_motion=True))
    target=OUT/'videos/05_standing_repair_hiddenwalls_multiview.mp4'
    if target.exists():raise FileExistsError(target)
    ledger=read(OUT/'budget_ledger.json');last=ledger['events'][-1]
    if last['new_total_native_invocations']+1>186:raise RuntimeError('23_CALL_REPAIR_WINDOW_LIMIT')
    ledger['events'].append(dict(version=last['version']+1,utc=datetime.now(timezone.utc).isoformat(),
        additional_native_invocations=1,new_total_native_invocations=last['new_total_native_invocations']+1,
        additional_training_updates=0,new_total_training_updates=last['new_total_training_updates'],
        used_native_invocations_before_increment=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log'))),
        used_training_updates_before_increment=1418,authorization='Owner explicitly requested corresponding actual videos; representative05 within8-video cap',
        reason='One serial paused Native Kit rendering of recorded same-time actual robot and cloth. No new physics, interpolation, model outputs or passage labels. Preserve representative04.'))
    write(OUT/'budget_ledger.json',ledger)
    command=[sys.executable,'-u',str(HERE/'render_sim5090_falcon_skills.py'),'--sequence-json',str(sequence),'--output',str(target),'--wall-limit-s','1000']
    write(checkpoint,dict(status='RENDERING',argv=command,renderer_sha256=sha(HERE/'render_sim5090_falcon_skills.py'),research_complete=False))
    with (OUT/'render_baseline_standing05_repair.log').open('x') as log:
        proc=subprocess.run(command,cwd=ROOT,env=runtime_environment(),stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    if proc.returncode:raise RuntimeError('READ_ACTUAL_RENDER_LOG_NO_AUTO_RETRY')
    result=read(target.with_suffix('.json'));result.update(path=str(target),representative_id='05',global_verified_count=5,global_cap=8)
    write(ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1/STANDING_REPAIR_VIDEO_INDEX.json',result)
    write(checkpoint,dict(status='VERIFIED',output=str(target),frames=result['frames'],sha256=sha(target),research_complete=False))
    print('VERIFIED',result['frames'],target,flush=True)


if __name__=='__main__':main()
