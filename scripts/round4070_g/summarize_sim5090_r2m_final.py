"""Timestamped actual development report; unfinished work stays unfinished."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/round4070_g')]
from run_sim5090_expa_r5 import D,R,BASE,SCENES,read,write,catalog,done,queue,sha,cohort


def main():
    out=D/'r2m_final_v1';report=R/'R2M_FINAL_DEVELOPMENT';report.mkdir(parents=True,exist_ok=True)
    # Reporting must not refresh/mutate the live coordinator's evidence files.
    c=read(D/'COHORT.json');es=c['episodes'];prepared=read(out/'LATEST_COHORT.json')['episodes']
    unknown=sum(e.get('label',-1)<0 for e in read(D/'REFERENCE_EVIDENCE.json')['references'])
    from sim5090_expa_registry import validate_partitions
    catalog_items=catalog()
    partition_check=validate_partitions(catalog_items,read)
    episode_ids={e['episode_id'] for e in es}
    cohort_partition_check=validate_partitions([i for i in catalog_items if i['id'] in episode_ids],read)
    assert len(es)==len({e['episode_id'] for e in es})
    assert len(es)==len({e['history']['observations_sha256'] for e in es})
    training=read(out/'LATEST_MODEL.json');fits=read(Path(training['training_dir'])/'results.json')['selected']
    trained=read(Path(training['training_dir'])/'frozen_training_manifest.json')['cohort']['episodes']
    n_train=sum(e['split']=='train' for e in trained);n_val=sum(e['split']=='validation' for e in trained)
    current_tv=sum(e['split'] in ('train','validation') for e in es)
    cal=[e for e in es if e['split']=='calibration']
    cal_p=sum(e['label']==1 for e in cal);cal_b=sum(e['label']==0 for e in cal)
    deployment=read(out/'LATEST_DEPLOYMENT.json');policy=read(deployment['policy_path'])
    calibration_ids=set(policy['calibration_ids'])
    policy_cal=[e for e in cal if e['episode_id'] in calibration_ids]
    if len(policy_cal)!=len(calibration_ids):raise ValueError('CALIBRATION_POLICY_SOURCE_EPISODES_MISSING')
    policy_cal_p=sum(e['label']==1 for e in policy_cal);policy_cal_b=sum(e['label']==0 for e in policy_cal)
    policy_results=policy['selected']['R2-M']
    next_refit_count=n_train+n_val+24
    latest_checkpoint=next(x['checkpoint_sha256'] for x in fits if x['seed']==training['seed'])
    deployed_fits=read(Path(deployment['training_dir'])/'results.json')['selected']
    deployed_checkpoint=next(x['checkpoint_sha256'] for x in deployed_fits if x['seed']==deployment['seed'])
    trained_not_deployed=training['cohort_sha256']!=deployment['cohort_sha256']
    blockers=[dict(path=str(p),**read(p)) for p in sorted(Path(training['training_dir']).parent.glob('*_BLOCKER.json'))]
    blocker_audit_path=Path(training['training_dir']).parent/'CALIBRATION_BLOCKER_REPLAY_AUDIT.json'
    blocker_audit=read(blocker_audit_path) if blocker_audit_path.exists() else None
    if blocker_audit:
        assert blocker_audit['checkpoint_sha256']==latest_checkpoint
        write(report/'LATEST_CALIBRATION_BLOCKER_REPLAY_AUDIT.json',blocker_audit)
    blocker_errors=[] if blocker_audit is None else [r for r in blocker_audit['rows'] if any(d['FP'] or d['FN'] for d in r['decisions'])]
    blocker_error_rows='\n'.join(f'|{r["id"]}|{r["label"]}|{r["final_p"]:.6f}|{r["decisions"][0]["elapsed_s"]:.2f}|{"误放行" if any(d["FP"] for d in r["decisions"]) else "误拒绝"}|' for r in blocker_errors)
    blocker_threshold_rows='\n'.join(f'|{v["block_threshold"]}|{v["FP"]}|{v["FN"]}|' for b in blockers for v in b['candidates'])
    blocker_risk_text='尚无最新权重的逐条复算证据。'
    if blocker_audit and blockers:
        bcount=blocker_audit['calibration_B']
        observed_fp=sorted({v['FP'] for b in blockers for v in b['candidates']})
        blocker_risk_text=f'注册阈值的FP计数为{observed_fp}，B分母为{bcount}，经验FP率为'+','.join(f'{100*k/bcount:.2f}%' for k in observed_fp)+'。旧权重的在线开发面板是不同权重、不同样本，不能相互抵消。'
    all_results=[read(p)['selected'] for p in (out/'fits').glob('*/training/results.json')]
    fit_cohorts=[]
    for path in (out/'fits').glob('*/training/results.json'):
        ff=read(path)['selected']
        ee=read(path.parent/'frozen_training_manifest.json')['cohort']['episodes']
        fit_cohorts.append(dict(directory=str(path.parent),train=sum(e['split']=='train' for e in ee),
            validation=sum(e['split']=='validation' for e in ee),completed_fits=len(ff),
            updates=sum(f['actual_optimizer_updates'] for f in ff),
            selected_seed50900_sha256=next(f['checkpoint_sha256'] for f in ff if f['seed']==50900)))
    fit_cohorts.sort(key=lambda f:f['train']+f['validation'])
    fit_cohort_rows='\n'.join(f'|{f["train"]}|{f["validation"]}|{f["completed_fits"]}|{f["updates"]}|{f["selected_seed50900_sha256"][:16]}|' for f in fit_cohorts)
    completed_fits=sum(len(batch) for batch in all_results)
    optimizer_updates=sum(f['actual_optimizer_updates'] for batch in all_results for f in batch)
    queue_state=read(out/'QUEUE_STATE.json')
    branch_fuses=[dict(path=str(p),**read(p)) for p in sorted((out/'branches').glob('*.json')) if read(p).get('status')=='LOCAL_BRANCH_FUSED']
    branch_rows='\n'.join(f'|{Path(f["path"]).stem}|{f["reason"]}|' for f in branch_fuses)
    curve_name=f'R2M_TRAINING_CURVES_{Path(training["training_dir"]).parent.name}.png'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for fit in fits:
        for ax,key in zip(axes,('train_loss','validation_loss')):
            ax.plot([r['epoch'] for r in fit['curve']],[r[key] for r in fit['curve']],label=str(fit['seed']))
            ax.set_xlabel('Epoch');ax.set_ylabel(key);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(f'Latest completed R2-M cohort: {n_train} Train / {n_val} Validation; deployment is separately calibrated')
    fig.tight_layout();fig.savefig(report/curve_name,dpi=150);plt.close(fig)
    from zoneinfo import ZoneInfo
    from datetime import datetime
    local_time=datetime.now(ZoneInfo('Asia/Hong_Kong')).strftime('%Y-%m-%d %H:%M:%S HKT')
    online=read(out/'ONLINE_ACTUAL_RESULTS.json');vid=read(out/'VIDEO_INDEX.json')
    qp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
    service=subprocess.check_output(['systemctl','--user','show','sim5090-r2m-final.service','-p','ActiveState','-p','SubState','-p','MainPID'],text=True)
    processes=subprocess.check_output(['ps','-eo','pid,ppid,args'],text=True)
    actual_processes=[l.strip() for l in processes.splitlines() if ('run_sim5090_expa_r5_selected.py' in l or 'render_sim5090_falcon_skills.py --source' in l or 'sim5090_expa_r5_worker.R5Skills' in l) and '/bin/python' in l and not '/bin/bash' in l]
    per_split={s:dict(episodes=sum(e['split']==s for e in es),P=sum(e['split']==s and e['label']==1 for e in es),
        B=sum(e['split']==s and e['label']==0 for e in es),families=len({e['physical_family'] for e in es if e['split']==s})) for s in ('train','validation','calibration')}
    scene_counts={s:Counter(e['split'] for e in es if e['scene_id']==s) for s in sorted({e['scene_id'] for e in es})}
    epoch_rows='\n'.join(f'|{f["seed"]}|{f["best_epoch"]}|{f["best_validation_loss"]:.4f}|{f["actual_optimizer_updates"]}|{f["checkpoint_sha256"][:16]}|' for f in fits)
    online_rows='\n'.join(f'|{r["scene"]}|{r["decision"]}|{r["elapsed_decision_s"]:.3f}|{1000*r["actual_stop_latency_s"]:.0f}|{"通过+脱离+3m目标" if r["reference_label"]==1 and r["task_success"] else "完整撤回" if r["task_success"] else "失败，查原始记录"}|{r["native_steps"]}|' for r in online['rows'])
    scene_rows='\n'.join(f'|{s}|{v.get("train",0)}|{v.get("validation",0)}|{v.get("calibration",0)}|' for s,v in scene_counts.items())
    online_scene_rows='\n'.join(
        f'|{s}|{v["executed"]}|{v["P_classification_correct"]}/{v["P"]}|{v["P_full_task_success"]}/{v["P"]}|'
        f'{v["B_classification_correct"]}/{v["B"]}|{v["B_full_return_success"]}/{v["B"]}|{v["FP"]}|{v["FN"]}|'
        for s,v in online['scenes'].items())
    by_checkpoint={}
    for row in online['rows']:
        sha0=row['checkpoint']['checkpoint_sha256'];by_checkpoint.setdefault(sha0,[]).append(row)
    checkpoint_rows=[]
    for checkpoint,rr in by_checkpoint.items():
        pp=[x for x in rr if x['reference_label']==1];bb=[x for x in rr if x['reference_label']==0]
        checkpoint_rows.append(f'|{checkpoint[:16]}|{len(rr)}|{sum(x["classification_correct"] for x in pp)}/{len(pp)}|'
            f'{sum(x["task_success"] for x in pp)}/{len(pp)}|{sum(x["classification_correct"] for x in bb)}/{len(bb)}|'
            f'{sum(x["task_success"] for x in bb)}/{len(bb)}|{sum(x["task_success"] for x in rr)}/{len(rr)}|')
    checkpoint_rows='\n'.join(checkpoint_rows)
    failure_rows=[]
    for row in online['rows']:
        if row['task_success']:continue
        ret=row.get('return_audit') or {};reason=row.get('technical_error') or ret.get('reason') or 'classification_or_passage_failure'
        if not row['classification_correct']:reason='CLASSIFICATION_FALSE_REJECT; '+reason
        if ret.get('world_return_error_LR_m'):
            lr='/'.join(f'{100*x:.1f}' for x in ret['world_return_error_LR_m'])
            pelvis=ret.get('pelvis_xyz_range_m') or [0,0,0]
            reason+=f'; hand return L/R {lr} cm, pelvis XY {100*pelvis[0]:.1f}/{100*pelvis[1]:.1f} cm'
        failure_rows.append(f'|{row["scene"]}|{row["id"]}|{row["decision"]}|{reason}|')
    failure_rows='\n'.join(failure_rows) or '|—|—|—|当前在线面板没有任务失败|'
    dr_counts={s:Counter() for s,_,_ in SCENES}
    for item in catalog():
        p=Path(item['run'])/'r2m_final_dr_execution.json'
        if not p.exists():continue
        d=read(p)
        if d.get('actual_steps',0)<=0:continue
        s=dr_counts[item['scene_family']];s['attempted']+=1
        frames=d.get('camera_transport',[])
        delayed=any(f.get('simulation_age_s',0)>0 and not f.get('stale',True) for f in frames)
        clean=bool(d.get('feedback_depth_uses_same_corrupted_exposure') and d.get('camera_delay_randomization_implemented')
            and d.get('physics_task_clean') and d.get('probe_completed') and delayed)
        s['verified_clean_delayed_probe']+=int(clean)
    dr_rows='\n'.join(f'|{s}|{v["attempted"]}|{v["verified_clean_delayed_probe"]}|' for s,v in dr_counts.items())
    online_by_id={r['id']:r for r in online['rows']}
    video_links='\n'.join(f'- [{v["scene"]} {"完整任务成功" if online_by_id[v["id"]]["task_success"] else "真实失败记录，不是成功示范"}]({v["path"]})：{v["duration_s"]:.1f}s，{v["frames"]}帧，SHA256 {v["sha256"]}。' for v in vid['videos'])
    video_markdown='真实R2-M在线视频索引\n\n全部视频来自checkpoint cc198e4d37a8d318的实际在线物理记录，包含保存的动态布料和因果概率。1920×1080，源记录10Hz，不补帧。S7为FEEDBACK_LEG_TIME_BUDGET失败记录，不代表后续已成功的PVC任务。\n\n'+video_links+'\n'
    (report/'VIDEO_INDEX.md').write_text(video_markdown)
    current=dict(utc=queue.now(),research_complete=False,service=service,processes=actual_processes,
        physics_worker_pid=qp.get('worker_pid'),physics_task=qp.get('current_job'),queue_status=qp.get('status'),
        heartbeat=read(D/'HEARTBEAT.json'),execution_checkpoint=read(out/'CHECKPOINT.json'),
        supervision=len(es),splits=per_split,partition_check=partition_check,
        valid_cohort_physical_fingerprints=cohort_partition_check,online=online,
        prepared_revised_input_episodes=prepared,
        deployment_policy=dict(path=deployment['policy_path'],sha256=sha(deployment['policy_path']),
            calibration_episodes=len(policy_cal),P=policy_cal_p,B=policy_cal_b,selected=policy_results),
        next_refit_Train_Validation_count=next_refit_count,
        remaining_Train_Validation_to_refit=max(0,next_refit_count-current_tv),
        model=training,latest_trained_checkpoint_sha256=latest_checkpoint,
        last_calibrated_deployment=deployment,last_calibrated_checkpoint_sha256=deployed_checkpoint,
        trained_not_deployed=trained_not_deployed,latest_calibration_blockers=blockers,
        calibration_blocker_replay_audit=blocker_audit,
        queue_state=queue_state,registered_branch_fuses=branch_fuses,
        completed_fits=completed_fits,completed_training_cohorts=len(all_results),
        completed_fit_cohorts=fit_cohorts,total_optimizer_updates=optimizer_updates,
        only_R2M_trained=True,video_index=vid,
        raw_trials_modified=False,test_confirmation_opened=False,final_algorithm_frozen=False)
    current['registered_growth']=[dict(path=str(p),sha256=sha(p),configurations=len(read(p)['configurations']),
        registration_is_not_completion=True) for p in sorted((out/'rounds').glob('*.json'))]
    qa_path=out/'VIDEO_FILE_RECHECK_20261208.json'
    if qa_path.exists():write(report/qa_path.name,read(qa_path))
    write(report/'ACTUAL_SNAPSHOT.json',current)
    text=f'''R2-M FINAL DEVELOPMENT 实际结果与续跑记录

记录时间：{local_time}（UTC {current['utc']}）。Experiment A尚未完成；本次已恢复真实执行、完成重审和新版训练，并取得新的在线P通过及主动B完整回位证据。原FALCON、56场景、旧模型、失败缓存和原始200Hz记录均保留；没有PPO或新方法训练。

**导入、缓存及局部熔断**

systemd原入口仅加入scripts目录，缺仓库根路径；另有5条审计需要pxr的Isaac原生动态库环境。新入口以实际FALCON解释器和queue.runtime_environment()重新exec，真实后台验证lift_curtain与pxr。新缓存键包含原始输入、审计源码及解释器/动态库路径，分别记录软件错误、文件不完整、物理无效及有效审核。旧错误缓存按原始字节SHA256备份，没有删除或将错误改写为B。

38条重审结果：38条均具备完整原始记录和合法因果历史，恢复30P/8B，无物理重跑。逐条记录见[REAUDIT_38_ACTUAL.json](REAUDIT_38_ACTUAL.json)。当前总计{len(es)}条经过参考真值及合法因果历史审核的开发监督（{sum(e['label']==1 for e in es)}P/{sum(e['label']==0 for e in es)}B）；另{unknown}条未知/无效参考仍保留在原证据库，不能计入P/B。新版派生输入已就绪{prepared}条，最新完成训练权重使用的Train/Validation cohort为{n_train+n_val}条；两者不同，未将尚未训练的新标签计入模型成绩。

|划分|有效|P|B|物理family|
|---|---:|---:|---:|---:|
'''+ '\n'.join(f'|{s}|{v["episodes"]}|{v["P"]}|{v["B"]}|{v["families"]}|' for s,v in per_split.items())+f'''

共{sum(v['families'] for v in per_split.values())}个已登记物理family，family定义按既有协议。限定当前有效cohort的原生场景配置指纹复核得到{cohort_partition_check['physical_conditions']}个物理条件、{cohort_partition_check['outer_families']}个匹配外层家族；外层身份排除墙体存在/距离及平移位置，不能把配对墙距当独立材料家族。实际物理及匹配外层指纹审计未发现跨split；episode ID与新版观测文件SHA256无重复。匹配无墙/有墙外层不能跨split。新Test/Confirmation尚未开启。当前cohort仍标记development_only、formal_eligible=false；不能把开发监督数量直接当成已完成正式独立验证。

|场景ID|Train|Validation|Calibration|
|---|---:|---:|---:|
{scene_rows}

局部熔断改为scene+初始化模式+方法+执行修订分别累计连续重复故障；TCN旧故障不再熔断REFERENCE或R2-M。S4/S5受控起点的OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN仍隔离，未取消保护；它不是已经解释清楚的精确穿透。本轮RGB-D分支已取得实际成功回位。S7历史仍有无可见平面、侧墙裕量和路段超时，保留原始证据，已有50s修订后在线通过，但新的PVC随机化参考仍会发生航向/侧墙/路段局部故障，尚未证明鲁棒修复。

**输入及实际网络**

保留R2-M的195,457参数结构：共享左右臂GRU109→64，Body-Action GRU153→64，L/R/Body拼接192→128ReLU，2头因果StageMemory，128→1sigmoid障碍级p_trav。49维条件为当前已知动作计划、阶段及保留任务指令。名义90s记忆窗口受实际127帧/6.3s协议上限约束。不含响应预测头、辅助响应损失或R3。图见[NETWORK_STRUCTURE.png](NETWORK_STRUCTURE.png)。241个通道及单位/顺序见[完整审计](NETWORK_INPUT_AND_STREAM_AUDIT_ZH.md)和同名JSON。

新输入版本R2M_PROPRIO_SENSOR_ASSUMPTIONS_V1将effort明确定义为clip(Kp*(q_cmd-q)-Kd*qdot,±limits)命令代理，加声明估计误差。不能将其称为真实外部力或已标定的G1 tau_est。PhysX实际力矩原始数据仍保留。q、q_cmd成对取相同传感器时刻，FK由编码器重算，身体位移只来自脚部/IMU里程计。RGB-D、真实根位置、布料节点、隐藏墙及停止原因不进入分类。硬件DDS映射、估计力矩标定和同步尚未在真机验证。

已真实施加：固定编码器偏置±0.001rad、AR噪声0.0003rad；速度AR0.004rad/s；代理增益0.98–1.02、偏置±0.05Nm、AR0.03Nm；IMU偏置/AR0.001rad/s；重力AR0.0003；相关时间常数0.1s；本体延迟0–10ms，50ms过期拒绝。全部是仿真假设，不是硬件标定。原始记录不改写，派生输入单独保存并与模型绑定。230/241通道实际改变；相同真实历史经在线适配器复算与导出逐位一致。

首批五初始化已完成Train-only归一化重算、流式/离线一致、未来扰动、episode重置及有效前缀padding独立审计。该审计最大流式logit误差约2.87e-6，未来前缀误差0；首批六条真正在线运行逐一复算200Hz→241通道，与保存的在线输入逐位相同；同一checkpoint离线因果概率与实际在线概率最大误差1.20e-7，详见ACTUAL_ONLINE_REPLAY_PARITY.json。实际Kit内模型p95约0.66–0.73ms，此值不包含全部特征生成和物理控制耗时。异常、缺失、过期和时间跳步按技术错误停止，不能产生未经验证的PASS。

**实际训练与校准**

最新完成训练的checkpoint仅{n_train}条Train参与梯度和归一化，{n_val}条Validation用于BCE评价及早停。最新完成训练不等于通过校准或已经上线。当前已审核Train+Validation为{current_tv}条；距初期120目标还差{max(0,120-current_tv)}，距400目标还差{max(0,400-current_tv)}。新审核数据可以先增加而不立刻重训；后台恢复会复用已冻结权重及其校准，约24条Train/Validation实质增长后再训练五初始化。训练是既有架构/优化器：AdamW lr0.001、weight_decay0.01、clip5、最多60epoch、patience8，合法固定0.5s因果前缀及末有效帧BCE。每episode先平均，不把前缀当独立物理样本；当前P/B仍不平衡，需要继续扩充独立B家族。

全部完成训练批次：

|Train|Validation|完成初始化|实际优化步|seed50900 SHA前16位|
|---|---:|---:|---:|---|
{fit_cohort_rows}

最新一批的逐初始化结果：

|seed|选定epoch|Validation BCE|实际优化步|checkpoint SHA前16位|
|---|---:|---:|---:|---|
{epoch_rows}

上表为最新一批五初始化，共{sum(f['actual_optimizer_updates'] for f in fits)}次真实优化更新。累计{len(all_results)}批、{completed_fits}次完成训练，共{optimizer_updates}次优化更新。最新实际曲线见[{curve_name}]({curve_name})；旧图保留。最新完成训练seed50900的checkpoint SHA256={latest_checkpoint}；目录为{training['training_dir']}，训练cohort文件SHA256={training['cohort_sha256']}。最近具有有效校准且已经执行在线物理测试的版本使用{deployment['labeled_count']}条Train/Validation，其checkpoint SHA256={deployed_checkpoint}；不能将其成绩记到最新训练版本。

当前Calibration库有{len(cal)}条（{cal_p}P/{cal_b}B），其中绑定最近已验证部署版本的规则实际只使用{len(policy_cal)}条（{policy_cal_p}P/{policy_cal_b}B）。新增Calibration记录不能自动算作已参与校准。当前规则为ADVANCE/HOLD下p_trav≤{policy_results['block_threshold']:.2f}连续3次20Hz满足，最早0.5s；只提前B，无提前P；完整有效探索后的终局PASS阈值0.5。该规则在其选用集合观察到FP{policy_results['FP']}/{policy_cal_b}B、FN{policy_results['FN']}/{policy_cal_p}P，但样本少且阈值在该集合选择，不提供5%风险保证。每次权重更新后重新校准。终局提交不被后续概率覆盖，立即取消推进并连续撤回；几何B真值与回位是否成功分开记录。

**最新权重的真实校准阻塞**

最新训练与最近已验证部署是否不同：{trained_not_deployed}。当前滚动队列实际绑定deployment={json.dumps(queue_state.get('deployment'),ensure_ascii=False)}。LATEST_DEPLOYMENT保留的是旧的成功版本，不能据此声称当前最新权重已经获得上线资格。最新阻塞原因：{'; '.join(b['reason'] for b in blockers) or '无已保存阻塞文件；以队列绑定与实际在线记录为准'}。

|已注册提前B阈值|Calibration FP|Calibration FN|
|---|---:|---:|
{blocker_threshold_rows}

复算的Calibration集合为{blocker_audit['calibration_P'] if blocker_audit else '未复算'}P/{blocker_audit['calibration_B'] if blocker_audit else '未复算'}B。{blocker_risk_text} 当前仍要求经验FP≤5%。

本次以冻结checkpoint及原Calibration历史逐条CPU复算，没有重训、调整阈值、修改标签或读取Test/Confirmation。复算证据见[LATEST_CALIBRATION_BLOCKER_REPLAY_AUDIT.json](LATEST_CALIBRATION_BLOCKER_REPLAY_AUDIT.json)。下表列出真实错误；概率为合法历史末帧，不是模型早停前已经知道的未来标签。

|Calibration episode|真实标签1=P/0=B|末帧p_trav|合法历史s|错误|
|---|---:|---:|---:|---|
{blocker_error_rows}

当前失败应作为模型/观测覆盖限制处理。不能将失败Calibration episode移入Train，不能追加容易的Calibration样本稀释错误率，不能在Test调阈值。先继续既有独立Train/Validation物理参考采集，保持注册停止规则及Test/Confirmation隔离，再评价后续版本。没有行政审批阻塞。

**新R2-M真实在线结果**

以下为{len(by_checkpoint)}个R2-M checkpoint的真实PhysX开发运行，参考标签来自对应参考记录；{sum(r['split']=='validation' for r in online['rows'])}条Validation及{sum(r['split']=='train' for r in online['rows'])}条Train运行。同一代表配置会在不同checkpoint重复评价，不能当成全部独立物理样本。最终Test/Confirmation未开启，合并分数不等于一个冻结checkpoint的未见评估。

|场景|正式判断|判断用时s|判断至测得停止ms|实际结果|物理步|
|---|---|---:|---:|---|---:|
{online_rows}

当前混合{len(by_checkpoint)}个版本checkpoint的开发面板为{sum(r['task_success'] for r in online['rows'])}/{len(online['rows'])}完整任务成功，分类正确{sum(r['classification_correct'] for r in online['rows'])}/{len(online['rows'])}；P通过{online['overall']['P_full_task_success']}/{online['overall']['P']}，B回位{online['overall']['B_full_return_success']}/{online['overall']['B']}；FP{online['overall']['FP']}/{online['overall']['B']}，FN{online['overall']['FN']}/{online['overall']['P']}，主动B{online['overall']['active_correct_B']}，B条件budget fallback {online['overall']['B_budget_fallback']}，全体fallback {sum(r['source']=='BUDGET_FALLBACK_BLOCKED' for r in online['rows'])}，独立物理保护{online['overall']['independent_protection']}。总体结果只能作开发记录，不能当成一个冻结checkpoint或独立泛化估计。按checkpoint拆分如下：\n\n|Checkpoint SHA前16位|运行|P分类正确|P完整通过|B分类正确|B完整回位|完整任务|\n|---|---:|---:|---:|---:|---:|---:|\n{checkpoint_rows}\n\n按场景结果（每格为正确数/该类运行数）：\n\n|场景|运行|P分类|P完整通过|B分类|B完整回位|FP|FN|\n|---|---:|---:|---:|---:|---:|---:|---:|\n{online_scene_rows}\n\n未完成任务逐条为：\n\n|场景|任务|决定|执行结果|\n|---|---|---|---|\n{failure_rows}\n\n混合开发面板的完整任务成功率Wilson 95%区间为{100*online['uncertainty']['full_task_success_wilson95'][0]:.1f}%–{100*online['uncertainty']['full_task_success_wilson95'][1]:.1f}%；FP 0/{online['overall']['B']}的区间上界为{100*online['uncertainty']['FP_wilson95'][1]:.1f}%。这些是相关episode的描述，不是独立风险保证。逐项证据、Wilson95%区间和完整控制时刻见[实际快照](ACTUAL_SNAPSHOT.json)及{out/'ONLINE_ACTUAL_RESULTS.json'}。

本轮在线面板累计{sum(r['native_steps'] for r in online['rows']):,}个200Hz物理步。普通帘、重帘、PVC、网状代理及滑轨均有完整通过任务；刚板及2/4/6cm墙均出现正确主动B判断，其中105条Train/Validation权重版本的2/4/6cm墙三次回位失败仍保留（见失败表）；后续129条版本在同一九类代表面板取得9/9分类及完整任务成功。这是开发重复验证，不能据此认定回位控制故障已彻底修复，也不能记到尚未上线的最新权重。保护阈值未放宽；在线记录中独立物理保护触发为{online['overall']['independent_protection']}。

真实前伸深度、速度、动作参考、tracking、PD命令代理、IMU和在线概率曲线保存在{out/'figures'}，*_mechanism_v2.png明确标出决策及决策后区间，不用未来响应解释先前决定。

**Domain Randomization实际范围及剩余工作**

既有原生物理随机化继续：宽度1.22–1.58m、普通面密度约220–290g/m²、重帘320–390g/m²、实际网格/厚度/弯拉刚度/阻尼/摩擦/褶皱/脚踝下摆；无墙与隐藏墙共享外层。PVC为原有条片代理，网状为参数化代理，滑轨保留真实自由度；不能将代理称为真实材料标定。

本轮新增机器人初始yaw/关节、0.99–1.01真实质量惯量、0/20ms控制延迟及相机小标定误差/局部深度缺失，已登记在新任务而不是修改旧任务。原生质量读回接口沿用已有实现。这些组合已有九类分支的实际步进和部分原生读回，下表分别列出带延迟RGB-D的干净探测记录；仍不能宣称全部随机因子及分布范围已完整验证。

视觉发现并修复深度旁路：导航原来重新读取未扰动原生深度；新版本与DINO/SAM/停靠使用同一已扰动曝光。新增0/1真实历史曝光的RGB-D延迟，保留原曝光时刻、匹配encoder自体排除，并使用合法IMU/足里程计将旧相机投影到当前机体；不延迟物理步、不使用真实根位姿补偿。10个已保存真实帧检查通过，见[CAMERA_TRANSPORT_REPLAY_CHECK.json](CAMERA_TRANSPORT_REPLAY_CHECK.json)。实际延迟、缺失及标定误差必须以新任务的r2m_final_dr_execution.json和RGB-D证据为准。

新增组合已真正执行1次Native普通帘参考：10,644物理步、45个真实RGB-D帧，实际读回机器人质量、20ms PD目标延迟及旧曝光导航输入均有证据。实际帧龄包括0、0.2s及一次1.0s间隔，超过0.2s的旧曝光明确拒绝。但停靠后航向对齐反复起停，25s对齐预算结束时合法yaw误差约4.85°，触发CORE_PRECONTACT_ALIGNMENT_TASK_TIMEOUT；没有进入有效探测，没有物理保护错误。这不是P/B监督或随机化闭环成功，未重复同一失败任务，且自动跳过依赖它的新在线配对，继续PVC独立分支。原始轨迹进一步定位到转身步态肩部摆动造成四次假就绪：即时肩部误差约0.78–2.63°，对应停稳肩部参考的身体方向实际仍差3.47–6.31°；已登记独立V2修订，转身使用最近停稳的肩部偏角、停稳后检查实际方向，并停止等待期积分累积，未放宽验收或运动上限。修订已通过下述V2真实参考复验。见ALIGNMENT_FAILURE_MECHANISM.json。详见[DR_NATIVE_ACTUAL.json](DR_NATIVE_ACTUAL.json)。该首轮故障已进入修复复验，不计入成功分母。

后续V2真实复验已完成：17,292物理步、154个机载RGB-D帧，航向对齐成功，停稳实际合法yaw误差约3.18°，沿用既有就绪容差而未放宽；完整探测、收手、全身通过、脱离和帘后3m目标均通过，且无物理/技术错误。独立审核新增1条P参考，原失败仍保留。原生质量读回、控制延迟、曝光帧龄及保护状态见[DR_NATIVE_REPAIRED_ACTUAL.json](DR_NATIVE_REPAIRED_ACTUAL.json)。单配置通过仍不足以宣称九场景鲁棒DR完成。

较早checkpoint的随机化普通帘运行完成16,220物理步并出现误拒：合法有界探索结束1.815s时p_trav=0.2956，按冻结终局0.5阈值提交BUDGET_FALLBACK_BLOCKED，并在40ms后测得停止、完整撤回；无物理或技术保护错误。该次初始指端仍在名义布面前21.6/22.2cm，探索结束时仍在前14.2/17.2cm；独立参考相应为17.3/17.7cm及11.5/13.8cm。两次都被已有motor-response HOLD有限结束，未证明获得充分近场接触信息。因此，这是系统误拒与有效探测覆盖不足的开发失败，不能仅归因于网络。该参考后来进入R2-M Train cohort，故此误拒只作为训练前的开发诊断，不作为当前checkpoint未见评估。参考的后续完整通行只证明P真值，不证明探测阶段已有可区分信息。

不能把安全回位算作正确分类或P任务成功，也不能用独立参考的通过视频替代本次失败。该条在线失败使用旧checkpoint；参考episode后来已进入最新Train cohort，因此不能作为当前checkpoint未见评估。保留该开发错误，不针对单条改阈值。参考与在线受Native非确定性影响，实际初态及探测历史不逐位相同；报告已保存两次实际状态，不能把它们当成完全相同物理轨迹。详见[DR_ONLINE_FALSE_REJECT_ACTUAL.json](DR_ONLINE_FALSE_REJECT_ACTUAL.json)。

九个场景分支的Domain Randomization记录和带延迟RGB-D的干净探测次数如下。计数只表示至少完成一次该组合下的物理探测，不代表每种随机因子、每个场景家族或视觉外观组合均已验证：\n\n|场景|有实际步进的DR任务|完整干净探测且使用同一延迟/扰动深度|\n|---|---:|---:|\n{dr_rows}\n\n因此，九场景已各有至少一次实际DR/延迟RGB-D探测，但完整视觉外观、全部随机化因子及独立分布范围仍未覆盖；PVC条片属性和全原生读回也未完成。S8/S9已有在线P运行，仍须拓展其独立物理配置；不能把每类一条开发记录当作九类稳健性确认。

PVC首次新增在线运行17,508步时，分类为P但默认35s路段超时，合法里程计目标误差约11.47cm（前向7.01cm、横向9.07cm），无物理保护错误。修正既有50s路段预算传递后，第二条PVC开发运行完成16,532步，分类正确并通过路段、脱离和3m目标；第三条完整通过为17,264步，后续129条权重版本PVC完整通过为16,600步。旧失败完整保留。当前网状代理和滑轨完整在线P通过分别为{online['scenes']['S8']['P_full_task_success']}及{online['scenes']['S9']['P_full_task_success']}条。它们都是开发配置结果，不是独立confirmation。

**视频**

以下{len(vid['videos'])}段1920×1080、多视角视频均来自较早checkpoint cc198e4d37a8d318的真实在线运行；回放当时保存的机器人和动态布料，并读取当时保存概率；10Hz源采样保持真实速度、不补帧。RGB-D小窗显示其实际曝光时间，近场/受控场景可能只有较早的最后有效帧。S7 PVC视频为一次FEEDBACK_LEG_TIME_BUDGET失败，不能作为完整通行成功示范；其后续成功运行已列入在线表，但尚未为这些成功运行新渲染视频。全部九段已复核SHA256、时长、1080p尺寸和实际解码帧数；见VIDEO_FILE_RECHECK_20261208.json。旧视频及旧字幕版本保留。字幕校准状态以绑定协议和真实POLICY为准，原runtime的旧UN-CALIBRATED字面状态已版本化修正，不改原始trace。

{video_links}

**后台、下一步与完成条件**

```
{service.strip()}
```

当前进程：{json.dumps(actual_processes,ensure_ascii=False)}。真实物理worker={qp.get('worker_pid')}，task={qp.get('current_job')}，队列状态={qp.get('status')}。如后台处于渲染，不能把renderer计为物理worker；Heartbeat路径为{D/'HEARTBEAT.json'}。完整任务状态及余队列位于{out/'CHECKPOINT.json'}、{out/'QUEUE_STATE.json'}和版本化round注册文件。快照时间之后的运行以实时文件为准。

已登记的局部熔断证据如下；这些分支不应在没有实质修复时重复重试，其他合法分支继续。文件是各分支最近保存的熔断记录，精确当前状态仍由对应执行修订的任务账本决定。

|分支|原因|
|---|---|
{branch_rows}

已实现后续队列按九场景Train/Validation/Calibration滚动扩充，每累计约24条新增Train/Validation再训练R2-M五初始化并重校准，不逐episode训练、不设固定32次调用限制。保留单Kit、资源/超时保护和按分支有限熔断。当前Train+Validation为{current_tv}，当前权重用其中{n_train+n_val}条，距120尚差{max(0,120-current_tv)}，距400尚差{max(0,400-current_tv)}。下一次五初始化训练条件为Train+Validation达到{next_refit_count}条，还差{max(0,next_refit_count-current_tv)}条；当前Calibration批次执行不增加这个计数，不能声称它已触发新训练。未知/失败不填充计数。Test/Confirmation保持关闭，尚无最终模型冻结或Experiment B启动。

当前共有{len(list((out/'rounds').glob('*.json')))}个不可变滚动注册批次，每批次63个配置，跨Train、Validation、Calibration且覆盖九场景；注册不等同物理运行。队列登记当前批次为{queue_state.get('round')}，实际任务及物理步心跳见[ACTUAL_SNAPSHOT.json](ACTUAL_SNAPSHOT.json)。其中包含受控和RGB-D初始化，匹配外层不代表机器人初态逐位相同，需分层统计；最终独立运行统一要求RGB-D接近。

A导入审核、缓存修订及真实队列已恢复；B九场景都有开发在线记录，但独立家族和回位可靠性仍不足；C已完成{len(all_results)}批五初始化R2-M训练，当前监督{len(es)}条、最新训练cohort{n_train+n_val}条，规模化目标未达；D九场景各有延迟RGB-D DR探测记录，完整视觉/物理随机化矩阵未完成；E当前Calibration库有{len(cal)}条，但部署规则实际使用{len(policy_cal)}条，风险未认证；F已有真实P、早期B、误拒和执行回位失败证据；G未见Test/Confirmation未开展；H结构、输入、历史及停止接口已审计；I已有{len(vid['videos'])}段真实R2-M在线视频和机制曲线（视频绑定旧checkpoint，不冒充最新权重）。Experiment A不宣称RESEARCH_COMPLETE。当前不需要人工签名或JSON审批，剩余为真实数据、物理覆盖、执行可靠性及独立测试工作。

续跑命令（自动避免重复协调器，保留原账本）：

```bash
cd /home/ivy/curtein/round4070-g-5090
bash scripts/round4070_g/resume_sim5090_r2m_final.sh
systemctl --user status sim5090-r2m-final.service --no-pager
journalctl --user -u sim5090-r2m-final.service -n 30 --no-pager
```

仅保存本地scoped commit，不push。原始大文件留在outputs，不纳入Git。
'''
    (report/'R2M_FINAL_ACTUAL_RESULTS_ZH.md').write_text(text)
    print(json.dumps(dict(report=str(report/'R2M_FINAL_ACTUAL_RESULTS_ZH.md'),episodes=len(es),online=len(online['rows']),videos=len(vid['videos']),research_complete=False)))


if __name__=='__main__':main()
