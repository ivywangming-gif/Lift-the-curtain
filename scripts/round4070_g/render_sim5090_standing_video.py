"""One bounded post-queue diagnostic video, serial with actual Kit physics."""
from datetime import datetime,timezone
from pathlib import Path
import subprocess,time,sys
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from run_sim5090_v3_queue import runtime_environment
from run_sim5090_falcon_skill_queue import OUT,HERE

def main():
    qa='--qa-rerender' in sys.argv
    checkpoint=OUT/'standing_video_checkpoint.json';begin=time.monotonic()
    while True:
        state=read(OUT/'PROGRESS_CHECKPOINT.json')
        write(checkpoint,dict(status='WAITING_FOR_FINITE_PHYSICS_QUEUE',current_job=state.get('current_job'),remaining_jobs=state.get('remaining_jobs'),research_complete=False))
        if not state.get('current_job') and not state.get('remaining_jobs'):break
        if state['status'] not in ('RUNNING','PAUSED_AT_JOB_BOUNDARY'):raise RuntimeError('QUEUE_TECHNICAL_STOP_REQUIRES_INSPECTION')
        if time.monotonic()-begin>1800:raise RuntimeError('VIDEO_WAIT_BUDGET')
        time.sleep(10)
    target=OUT/('videos/04_standing_rgbd_reach_multiview_v2.mp4' if qa else 'videos/04_standing_rgbd_reach_diagnostic.mp4')
    if target.exists():raise FileExistsError(target)
    latest=OUT/'queue/standing_v55_E3_measured_brake_contact';last=read(latest/'standing_result.json')
    if last.get('program_complete'):
        segments=[dict(source=str(latest),start_s=10.,end_s=float(np.load(latest/'native_states.npz')['time'][-1]),label='Actual approach / stop / standing reach; see measured result, not Stage1 certification')]
    else:
        segments=[dict(source=str(latest),start_s=13.,end_s=float(np.load(latest/'native_states.npz')['time'][-1]),label='RGBD approach and technical stop; docking NOT certified'),
            dict(source=str(OUT/'queue/standing_v43_E2_reserve_reach077'),start_s=12.,end_s=36.,label='Empty scene standing reach/retract; .77 command, measured pelvis about.749m'),
            dict(source=str(OUT/'queue/standing_v53_E4_normal_response_stop'),start_s=13.,end_s=35.,label='Isolated ordinary curtain; actual standing contact/retract, NOT end-to-end docking'),
            dict(source=str(OUT/'queue/standing_v44_E4_right_fixed'),start_s=13.,end_s=35.,label='Isolated right-fixed curtain; standing contact/retract, NOT end-to-end docking')]
    sequence=OUT/('standing_video_sequence_qa_v2.json' if qa else 'standing_video_sequence_v1.json');write(sequence,dict(segments=segments,separate_actual_episodes=True,no_invented_motion=True))
    ledger_path=OUT/'budget_ledger.json';ledger=read(ledger_path);last_event=ledger['events'][-1]
    used=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log')))
    ledger['events'].append(dict(version=last_event['version']+1,utc=datetime.now(timezone.utc).isoformat(),additional_native_invocations=1,
        new_total_native_invocations=last_event['new_total_native_invocations']+1,additional_training_updates=0,new_total_training_updates=last_event['new_total_training_updates'],
        used_native_invocations_before_increment=used,used_training_updates_before_increment=1418,
        authorization='Owner requested clear1080p multi-view standing diagnostic video within8representatives',reason='Auxiliary-camera QA revision of representative04, original derived version retained; no new physics or extra representative.' if qa else 'One paused Native Kit replay launch, actual same-time robot/cloth states only, no additional physics observations or PPO.'))
    write(ledger_path,ledger)
    command=[sys.executable,'-u',str(HERE/'render_sim5090_falcon_skills.py'),'--sequence-json',str(sequence),'--output',str(target),'--wall-limit-s','900']
    write(checkpoint,dict(status='RENDERING',argv=command,source_sequence_sha256=sha(sequence),video_global_count_before=3,video_cap=8,research_complete=False))
    with (OUT/('render_baseline_standing04_qa_v2.log' if qa else 'render_baseline_standing04.log')).open('x') as log:
        proc=subprocess.run(command,cwd=ROOT,env=runtime_environment(),stdout=log,stderr=subprocess.STDOUT,timeout=1100)
    if proc.returncode or not target.with_suffix('.json').exists():raise RuntimeError('VIDEO_RENDER_FAILED_READ_REAL_LOG')
    evidence=read(target.with_suffix('.json'));evidence.update(path=str(target),global_previous_verified_count=3,global_verified_count=4,global_cap=8)
    if qa:evidence.update(qa_previous_version_preserved=str(OUT/'videos/04_standing_rgbd_reach_diagnostic.mp4'),representative_id='04',render_attempts_for_this_representative=2)
    write(ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1/STANDING_VIDEO_INDEX.json',evidence)
    write(checkpoint,dict(status='VERIFIED',output=str(target),frames=evidence['frames'],sha256=sha(target),research_complete=False))
    print('STANDING_VIDEO_VERIFIED',evidence['frames'],target,flush=True)

if __name__=='__main__':main()
