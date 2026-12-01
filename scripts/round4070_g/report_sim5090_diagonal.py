"""Rolling actual V47 outcomes and opening mechanism; no Kit or new labels."""
import argparse,csv,fcntl,subprocess,sys,time
from pathlib import Path
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read,write,sha,now
from audit_sim5090_nudge import audit

REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
HERE=ROOT/'scripts/round4070_g'

def report():
    rows=[]
    runs=sorted([* (OUT/'ordinary_skills_queue').glob('ordinary_v47*'),* (OUT/'ordinary_skills_queue').glob('ordinary_v48*'),* (OUT/'ordinary_skills_queue').glob('ordinary_v49*')])
    for run in runs:
        if not all((run/f).exists()for f in ['ordinary_skill_result.json','summary.json','standing_trace.npz','cloth_states.npz']):continue
        item=audit(run)
        native=OUT/'nudge_derived_audits'/(run.name+'_'+sha(run/'ordinary_skill_result.json')[:12]+'_'+sha(HERE/'audit_sim5090_nudge_interaction.py')[:8]+'.json');native.parent.mkdir(exist_ok=True)
        if not native.exists():
            with native.with_suffix('.log').open('w')as log:subprocess.run([sys.executable,str(HERE/'audit_sim5090_nudge_interaction.py'),'--run',str(run),'--output',str(native)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=120,check=True)
        path=OUT/'diagonal_derived_audits'/(run.name+'_'+sha(run/'ordinary_skill_result.json')[:12]+'_'+sha(HERE/'audit_sim5090_diagonal.py')[:8]+'_'+sha(native)[:8]+'.json');path.parent.mkdir(exist_ok=True)
        if not path.exists():
            with path.with_suffix('.log').open('w')as log:
                subprocess.run([sys.executable,str(HERE/'audit_sim5090_diagonal.py'),'--run',str(run),'--output',str(path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=120,check=True)
        item['mechanism']=read(path);item['mechanism_evidence']=str(path);item['mechanism_sha256']=sha(path)
        action=run/'task_residual_action.json'
        item['task_residual_action']=read(action)if action.exists()else None
        rows.append(item)
    cp=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
    training_path=OUT/'diagonal_task_reference_ppo_v49/TRAINING_STATE.json';training=read(training_path)if training_path.exists()else dict(status='NOT_STARTED',actual_updates=0,actual_high_level_transitions=0)
    isolation=OUT/'diagonal_task_reference_ppo_v48/REWARD_GATE_ISOLATION_V49.json'
    if isolation.exists():training['legacy_reward_gate_isolation']=read(isolation)
    timing=OUT/'diagonal_task_reference_ppo_v48/TIMING_CORRECTION_V1.json'
    if timing.exists():training['independent_timing_correction']=read(timing)
    result=dict(schema='SIM5090_DIAGONAL_CONTACT_ACTUAL_RESULTS_V47_V48_V49',utc=now(),actual_runs=len(rows),physics_steps=sum(r['physics_steps']for r in rows),trials=rows,queue_status=cp['status'],current_job=cp.get('current_job'),remaining_jobs=cp.get('remaining_jobs'),research_complete=False,PPO_updates=training['actual_updates'],training=training,controller='Frozen original FALCON + visible-plane taskspace IK; opt-in bounded task-reference PPO only; no traversability model',thresholds_unchanged=True)
    video_rows=[];video_text=['# 新版斜前方拨帘：实际视频20–21','', '同一episode保存的原生机器人与布料状态同步回放，1920×1080。审计版保留真实侧面全身、俯视手部和机载RGB-D；被侧墙遮挡的额外镜头替换为明确标注的同帧原生数据XY图，该图不是新增相机。源记录10Hz，视频保持10fps，无补帧。机载RGB-D来自相同episode；斜前方、俯视镜头只作诊断。NO TRAVERSABILITY MODEL。','', '程序完成、全身越过及实际通道改善分别审核；本索引不把手部挥动认定为有效开帘。','']
    for filename in ['20_right_diagonal_sweep_actual_diagnostic.mp4','21_left_diagonal_sweep_actual_diagnostic.mp4']:
        path=OUT/'videos'/filename
        audited=path.with_name(path.stem+'_audited.mp4')
        if audited.exists()and audited.with_suffix('.json').exists():path=audited
        evidence=path.with_suffix('.json')
        if path.exists()and evidence.exists():
            e=read(evidence);valid=e.get('status')=='VERIFIED'and e.get('mp4_sha256')==sha(path)
            v=dict(path=str(path),verified=valid,source=e['source'],frames=e['frames'],fps=e['fps'],duration_s=e['duration_s'],black_frames=e['black_frames'],sha256=e['mp4_sha256'],stop_reason=e.get('technical_stop'));video_rows.append(v)
            video_text += [f"- [{filename}]({path}): verified={valid}；{e['frames']}帧，{e['duration_s']}秒；源 `{Path(e['source']).name}`；停止原因 `{e.get('technical_stop')}`。"]
        else:video_text += [f'- `{filename}`：尚未完成并校验；不计入已交付视频。']
    result['videos']=video_rows;(REP/'DIAGONAL_SWEEP_VIDEO_INDEX.md').write_text('\n'.join(video_text)+'\n')
    write(REP/'DIAGONAL_SWEEP_ACTUAL_RESULTS.json',result)
    flat=[]
    for r in rows:
        m=r['mechanism'];n=m['measures'].get('nudge',{});a=m['measures'].get('body_advance',{});flat.append(dict(episode=r['id'],method=m['method'],task_reference_PPO=bool(r['task_residual_action']),policy_checkpoint_update=r['task_residual_action']['checkpoint_update']if r['task_residual_action']else None,width_m=r['width_m'],side=r['side'],controlled_start=r['controlled_start'],physics_steps=r['physics_steps'],nudge_cloth_side_cm=100*n.get('max_cloth_side_m',0),nudge_cloth_forward_cm=100*n.get('max_cloth_forward_m',0),body_corridor_clear_gain_during_nudge=m['nudge_max_clear_gain_fraction'],max_body_advance_clear_fraction=a.get('max_clear_fraction'),all_body_crossed=r['all_body_crossed'],program_clean=m['native_result_decomposition']['program_clean'],cloth_body_penetration_status=m['cloth_body_penetration']['status'],min_wall_gap_m=r['min_wall_gap_lower_m'],refined_native_wall_gap_m=read(OUT/'ordinary_skills_queue'/r['id']/'ordinary_skill_result.json').get('feedback_v34',{}).get('minimum_refined_wall_clearance_m'),physical_or_technical_stop=r.get('physical_error')or r.get('technical_error'),mechanism_evidence=str(r['mechanism_evidence'])))
    if flat:
        with (REP/'DIAGONAL_SWEEP_COMPARISON.csv').open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(flat[0]),lineterminator='\n');w.writeheader();w.writerows(flat)
    text=['# 斜前方接触、连续侧拨及保持姿态：实际结果',f"更新时间UTC：{result['utc']}。实际{len(rows)}条、{result['physics_steps']}步；当前{cp['status']} / {cp.get('current_job')}。",'原始FALCON、弯肘初姿、500g/m²材料与真实侧墙、物理保护保持不变。旧25条及原56场景保留。','',
          '评价将手端运动、真实布料侧移、固定身体通道的覆盖变化、全身越过、最终脱离及脱离后布料异常分别记录。通道采用原生布料三角面在YZ平面的ALL-X并集，2cm分辨率及一格膨胀，单纯前推不能获得开口奖励。该指标只用于评价，不给部署控制器。','',
          '|实际episode|动作|侧移cm|前推cm|拨动期通道净空改善|全身越过|程序无保护完成|停止原因|','|---|---|---:|---:|---:|---|---|---|']
    for r in flat:text.append(f"|{r['episode']}|{r['method']} / PPO_ckpt={r['policy_checkpoint_update']}|{r['nudge_cloth_side_cm']:.2f}|{r['nudge_cloth_forward_cm']:.2f}|{r['body_corridor_clear_gain_during_nudge']:.3f}|{r['all_body_crossed']}|{r['program_clean']}|{r['physical_or_technical_stop']}|")
    text += ['',f"剩余已登记任务：{cp.get('remaining_jobs')}",f"任务参考PPO真实状态：{training['status']}；已保存更新{training['actual_updates']}，完整接触轨迹级transition数{training.get('actual_high_level_transitions',0)}。不是原FALCON PPO优化器恢复，底层ONNX冻结；四次小批更新属于可行性试验，不代表技能已学会。", '恢复物理队列：`systemctl --user start sim5090-ordinary-rolling.service`（V48未启动任务已隔离，仅执行新登记ID）。恢复任务参考训练：`OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/train_sim5090_diagonal_residual.py --resume`。后台runner只执行已实现任务，不会自动编写技能或把结束队列当作研究完成。','原生碰撞体与真实布料三角面逐个保存帧进行5mm穿透审核；10Hz离散清除不等于连续时间保证。训练不奖励已确认穿透或保守包络下未能验证的通过。','本表程序完成不能替代独立脱离审核；局部布料侧移不能替代通道开口；未形成开口时不会宣称有效拨帘。']
    (REP/'DIAGONAL_SWEEP_RESULTS_ZH.md').write_text('\n'.join(text)+'\n')
    print('DIAGONAL_ACTUAL',len(rows),result['physics_steps'],cp['status'],cp.get('current_job'),flush=True)
    return not cp.get('current_job')and not cp.get('remaining_jobs')and training['status']in ('NOT_STARTED','BOUNDED_TRAINING_AND_EVALUATION_ENDED','SPECIFIC_TECHNICAL_OR_PHYSICAL_STOP')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');a=ap.parse_args()
    while True:
        with (OUT/'diagonal_report.lock').open('a+')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);complete=report()
            if a.watch:
                from save_sim5090_diagonal_checkpoint import main as save_real_checkpoint
                save_real_checkpoint()
        if complete or not a.watch:break
        time.sleep(30)
