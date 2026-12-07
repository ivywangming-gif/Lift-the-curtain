"""Timestamped actual development report; unfinished work stays unfinished."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/round4070_g')]
from run_sim5090_expa_r5 import D,R,BASE,read,write,catalog,done,queue,sha,cohort


def main():
    out=D/'r2m_final_v1';report=R/'R2M_FINAL_DEVELOPMENT';report.mkdir(parents=True,exist_ok=True)
    c=cohort();es=c['episodes'];prepared=read(out/'LATEST_COHORT.json')['episodes']
    unknown=sum(e.get('label',-1)<0 for e in read(D/'REFERENCE_EVIDENCE.json')['references'])
    from sim5090_expa_registry import validate_partitions
    partition_check=validate_partitions(catalog(),read)
    assert len(es)==len({e['episode_id'] for e in es})
    assert len(es)==len({e['history']['observations_sha256'] for e in es})
    training=read(out/'LATEST_MODEL.json');fits=read(Path(training['training_dir'])/'results.json')['selected']
    trained=read(Path(training['training_dir'])/'frozen_training_manifest.json')['cohort']['episodes']
    n_train=sum(e['split']=='train' for e in trained);n_val=sum(e['split']=='validation' for e in trained)
    current_tv=sum(e['split'] in ('train','validation') for e in es)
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
    video_links='\n'.join(f'- [{v["scene"]} 新R2-M实际闭环]({v["path"]})：{v["duration_s"]:.1f}s，{v["frames"]}帧，SHA256 {v["sha256"]}。' for v in vid['videos'])
    current=dict(utc=queue.now(),research_complete=False,service=service,processes=actual_processes,
        physics_worker_pid=qp.get('worker_pid'),physics_task=qp.get('current_job'),queue_status=qp.get('status'),
        heartbeat=read(D/'HEARTBEAT.json'),execution_checkpoint=read(out/'CHECKPOINT.json'),
        supervision=len(es),splits=per_split,partition_check=partition_check,online=online,
        prepared_revised_input_episodes=prepared,
        model=training,completed_fits=5,only_R2M_trained=True,video_index=vid,
        raw_trials_modified=False,test_confirmation_opened=False,final_algorithm_frozen=False)
    growth=out/'rounds/001.json'
    if growth.exists():current['registered_growth']=dict(path=str(growth),sha256=sha(growth),
        configurations=len(read(growth)['configurations']),registration_is_not_completion=True)
    write(report/'ACTUAL_SNAPSHOT.json',current)
    text=f'''R2-M FINAL DEVELOPMENT 实际结果与续跑记录

记录时间：{current['utc']}。Experiment A尚未完成；本次已恢复真实执行、完成重审和新版训练，并取得新的在线P通过及主动B完整回位证据。原FALCON、56场景、旧模型、失败缓存和原始200Hz记录均保留；没有PPO或新方法训练。

**导入、缓存及局部熔断**

systemd原入口仅加入scripts目录，缺仓库根路径；另有5条审计需要pxr的Isaac原生动态库环境。新入口以实际FALCON解释器和queue.runtime_environment()重新exec，真实后台验证lift_curtain与pxr。新缓存键包含原始输入、审计源码及解释器/动态库路径，分别记录软件错误、文件不完整、物理无效及有效审核。旧错误缓存按原始字节SHA256备份，没有删除或将错误改写为B。

38条重审结果：38条均具备完整原始记录和合法因果历史，恢复30P/8B，无物理重跑。逐条记录见[REAUDIT_38_ACTUAL.json](REAUDIT_38_ACTUAL.json)。当前总计{len(es)}条有效监督；另{unknown}条未知/无效参考仍保留在原证据库，不能计入P/B。新版派生输入已就绪{prepared}条，其余由滚动队列在下一轮自动导出；当前有效参考增量不伪装为已参与权重训练。

|划分|有效|P|B|物理family|
|---|---:|---:|---:|---:|
'''+ '\n'.join(f'|{s}|{v["episodes"]}|{v["P"]}|{v["B"]}|{v["families"]}|' for s,v in per_split.items())+f'''

共{sum(v['families'] for v in per_split.values())}个已登记物理family，family定义按既有协议。实际物理及匹配外层指纹审计未发现跨split；episode ID与新版观测文件SHA256无重复。匹配无墙/有墙外层不能跨split。新Test/Confirmation尚未开启。

|场景ID|Train|Validation|Calibration|
|---|---:|---:|---:|
{scene_rows}

局部熔断改为scene+初始化模式+方法+执行修订分别累计连续重复故障；TCN旧故障不再熔断REFERENCE或R2-M。S4/S5受控起点的OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN仍隔离，未取消保护；它不是已经解释清楚的精确穿透。本轮RGB-D分支已取得实际成功回位。S7历史仍有无可见平面、侧墙裕量和路段超时，保留原始证据，继续使用已有50s路段修订，未宣布PVC已修复。

**输入及实际网络**

保留R2-M的195,457参数结构：共享左右臂GRU109→64，Body-Action GRU153→64，L/R/Body拼接192→128ReLU，2头因果StageMemory，128→1sigmoid障碍级p_trav。49维条件为当前已知动作计划、阶段及保留任务指令。名义90s记忆窗口受实际127帧/6.3s协议上限约束。不含响应预测头、辅助响应损失或R3。图见[NETWORK_STRUCTURE.png](NETWORK_STRUCTURE.png)。241个通道及单位/顺序见[完整审计](NETWORK_INPUT_AND_STREAM_AUDIT_ZH.md)和同名JSON。

新输入版本R2M_PROPRIO_SENSOR_ASSUMPTIONS_V1将effort明确定义为clip(Kp*(q_cmd-q)-Kd*qdot,±limits)命令代理，加声明估计误差。不能将其称为真实外部力或已标定的G1 tau_est。PhysX实际力矩原始数据仍保留。q、q_cmd成对取相同传感器时刻，FK由编码器重算，身体位移只来自脚部/IMU里程计。RGB-D、真实根位置、布料节点、隐藏墙及停止原因不进入分类。硬件DDS映射、估计力矩标定和同步尚未在真机验证。

已真实施加：固定编码器偏置±0.001rad、AR噪声0.0003rad；速度AR0.004rad/s；代理增益0.98–1.02、偏置±0.05Nm、AR0.03Nm；IMU偏置/AR0.001rad/s；重力AR0.0003；相关时间常数0.1s；本体延迟0–10ms，50ms过期拒绝。全部是仿真假设，不是硬件标定。原始记录不改写，派生输入单独保存并与模型绑定。230/241通道实际改变；相同真实历史经在线适配器复算与导出逐位一致。

五初始化均通过Train-only归一化重算、流式/离线一致、未来扰动、episode重置及有效前缀padding检查。最大流式logit误差2.87e-6量级，未来前缀误差0；六条真正在线运行逐一复算200Hz→241通道，与保存的在线输入逐位相同；同一checkpoint离线因果概率与实际在线概率最大误差1.20e-7，详见ACTUAL_ONLINE_REPLAY_PARITY.json。实际Kit内模型p95约0.66–0.73ms，此值不包含全部特征生成和物理控制耗时。异常、缺失、过期和时间跳步按技术错误停止，不能产生未经验证的PASS。

**实际训练与校准**

当前部署checkpoint仅{n_train}条Train参与梯度和归一化，{n_val}条Validation用于BCE评价及早停。新审核数据可以先增加而不立刻重训；后台恢复会复用已冻结权重及其校准，约24条Train/Validation实质增长后再训练五初始化。训练是既有架构/优化器：AdamW lr0.001、weight_decay0.01、clip5、最多60epoch、patience8，合法固定0.5s因果前缀及末有效帧BCE。每episode先平均，不把前缀当独立物理样本；当前P/B仍不平衡，需要继续扩充独立B家族。

|seed|选定epoch|Validation BCE|实际优化步|checkpoint SHA前16位|
|---|---:|---:|---:|---|
{epoch_rows}

共{sum(f['actual_optimizer_updates'] for f in fits)}次真实优化更新。学习曲线见[ACTUAL_TRAINING_CURVES.png](ACTUAL_TRAINING_CURVES.png)。当前固定部署seed50900，未根据在线测试更换seed。训练目录：{training['training_dir']}。训练cohort文件SHA256：{training['cohort_sha256']}。

Calibration真实使用23条17P/6B，阈值搜索已运行。当前规则为ADVANCE/HOLD下p_trav≤0.20连续3次20Hz满足，最早0.5s；只提前B，无提前P；完整有效探索后的终局PASS阈值0.5。观察到FP0/6B、FN0/17P，但样本少且阈值在该集合选择，不提供5%风险保证。每次权重更新后重新校准。终局提交不被后续概率覆盖，立即取消推进并连续撤回；几何B真值与回位是否成功分开记录。

**新R2-M真实在线结果**

以下均为新checkpoint真实接入PhysX的独立运行，参考标签来自相应独立参考episode；包括Validation开发配置和新的Train随机化配对，均未打开最终Test/Confirmation。每条split保存在实际快照中，不能作为最终未见确认。

|场景|正式判断|判断用时s|判断至测得停止ms|实际结果|物理步|
|---|---|---:|---:|---|---:|
{online_rows}

当前完整任务成功{sum(r['task_success'] for r in online['rows'])}/{len(online['rows'])}；P通过{online['overall']['P_full_task_success']}/{online['overall']['P']}，B回位{online['overall']['B_full_return_success']}/{online['overall']['B']}；FP{online['overall']['FP']}，FN{online['overall']['FN']}，主动B{online['overall']['active_correct_B']}，budget fallback {online['overall']['B_budget_fallback']}，独立物理保护{online['overall']['independent_protection']}。分母小且配置相关，不能据此宣布泛化或风险达标。逐项证据、Wilson95%区间和完整控制时刻见[实际快照](ACTUAL_SNAPSHOT.json)及{out/'ONLINE_ACTUAL_RESULTS.json'}。

本次普通帘和重帘均有全身直接通过、完整脱离及帘后3m目标证据。裸墙和2/4/6cm墙均有主动B与完整回位。首批六条成功运行合计60,232个200Hz真实物理步；显存峰值约12,490MiB、RSS峰值7,960MiB，保护限制保持。S5停止延迟150ms明显高于其他B，已保留瞬态及回位记录，仍需新配置复验，不能凭一次成功宣布鲁棒。

真实前伸深度、速度、动作参考、tracking、PD命令代理、IMU和在线概率曲线保存在{out/'figures'}，*_mechanism_v2.png明确标出决策及决策后区间，不用未来响应解释先前决定。

**Domain Randomization实际范围及剩余工作**

既有原生物理随机化继续：宽度1.22–1.58m、普通面密度约220–290g/m²、重帘320–390g/m²、实际网格/厚度/弯拉刚度/阻尼/摩擦/褶皱/脚踝下摆；无墙与隐藏墙共享外层。PVC为原有条片代理，网状为参数化代理，滑轨保留真实自由度；不能将代理称为真实材料标定。

本轮新增机器人初始yaw/关节、0.99–1.01真实质量惯量、0/20ms控制延迟及相机小标定误差/局部深度缺失，已登记在新任务而不是修改旧任务。原生质量读回接口沿用已有实现。上述新增组合已在下述单一普通帘配置实际读回并运行；其余场景仍需物理验收，不能只凭配置宣称完成。

视觉发现并修复深度旁路：导航原来重新读取未扰动原生深度；新版本与DINO/SAM/停靠使用同一已扰动曝光。新增0/1真实历史曝光的RGB-D延迟，保留原曝光时刻、匹配encoder自体排除，并使用合法IMU/足里程计将旧相机投影到当前机体；不延迟物理步、不使用真实根位姿补偿。10个已保存真实帧检查通过，见[CAMERA_TRANSPORT_REPLAY_CHECK.json](CAMERA_TRANSPORT_REPLAY_CHECK.json)。实际延迟、缺失及标定误差必须以新任务的r2m_final_dr_execution.json和RGB-D证据为准。

新增组合已真正执行1次Native普通帘参考：10,644物理步、45个真实RGB-D帧，实际读回机器人质量、20ms PD目标延迟及旧曝光导航输入均有证据。实际帧龄包括0、0.2s及一次1.0s间隔，超过0.2s的旧曝光明确拒绝。但停靠后航向对齐反复起停，25s对齐预算结束时合法yaw误差约4.85°，触发CORE_PRECONTACT_ALIGNMENT_TASK_TIMEOUT；没有进入有效探测，没有物理保护错误。这不是P/B监督或随机化闭环成功，未重复同一失败任务，且自动跳过依赖它的新在线配对，继续PVC独立分支。原始轨迹进一步定位到转身步态肩部摆动造成四次假就绪：即时肩部误差约0.78–2.63°，对应停稳肩部参考的身体方向实际仍差3.47–6.31°；已登记独立V2修订，转身使用最近停稳的肩部偏角、停稳后检查实际方向，并停止等待期积分累积，未放宽验收或运动上限。修订已通过下述V2真实参考复验。见ALIGNMENT_FAILURE_MECHANISM.json。详见[DR_NATIVE_ACTUAL.json](DR_NATIVE_ACTUAL.json)。该首轮故障已进入修复复验，不计入成功分母。

后续V2真实复验已完成：17,292物理步、154个机载RGB-D帧，航向对齐成功，停稳实际合法yaw误差约3.18°，沿用既有就绪容差而未放宽；完整探测、收手、全身通过、脱离和帘后3m目标均通过，且无物理/技术错误。独立审核新增1条P参考，原失败仍保留。原生质量读回、控制延迟、曝光帧龄及保护状态见[DR_NATIVE_REPAIRED_ACTUAL.json](DR_NATIVE_REPAIRED_ACTUAL.json)。单配置通过仍不足以宣称九场景鲁棒DR完成。

相同注册物理配置的新R2-M在线配对已完成16,220物理步，但出现真实误拒：合法有界探索结束1.815s时p_trav=0.2956，按冻结终局0.5阈值提交BUDGET_FALLBACK_BLOCKED，并在40ms后测得停止、完整撤回；无物理或技术保护错误。该次初始指端仍在名义布面前21.6/22.2cm，探索结束时仍在前14.2/17.2cm；独立参考相应为17.3/17.7cm及11.5/13.8cm。两次都被已有motor-response HOLD有限结束，未证明获得充分近场接触信息。因此，这是系统误拒与有效探测覆盖不足的开发失败，不能仅归因于网络。参考的后续完整通行只证明P真值，不证明探测阶段已有可区分信息。

不能把安全回位算作正确分类或P任务成功，也不能用独立参考的通过视频替代本次失败。该配置尚未参与当前权重训练；保留该开发错误，继续扩大多配置数据，不针对该条调阈值。参考与在线受Native非确定性影响，实际初态及探测历史不逐位相同；报告已保存两次实际状态，不能把它们当成完全相同物理轨迹。详见[DR_ONLINE_FALSE_REJECT_ACTUAL.json](DR_ONLINE_FALSE_REJECT_ACTUAL.json)。

尚未完成全部九场景的随机化RGB-D闭环、完整视觉外观/延迟覆盖、PVC条片独立属性与全部原生读回，因此D条件为部分完成。九场景都有当前有效参考/监督覆盖；新版R2-M的S7已经运行但未完成全任务，S8/S9仍待运行。不得将六场景开发成功替代九场景独立测试。

PVC新增真实运行17,508物理步：分类为P且与独立参考一致，探测后完整收手，后续3m目标的反馈路段超时。终止时合法里程计目标误差约11.47cm（前向7.01cm、横向9.07cm），没有物理保护错误。旧参考选择分支保留了35s默认路段，没有继承已有50s PVC路段修订；已修复新R2-M任务的修订传递，保留旧失败，不把分类正确冒充通过。新50s任务仍需实际验收。详见PVC_ONLINE_EXECUTION_FAILURE.json。

**视频**

以下1920×1080、多视角视频仅回放本轮真正在线R2-M运行保存的机器人和动态布料，并读取当时保存概率；10Hz源采样保持真实速度、不补帧。RGB-D小窗显示其实际曝光时间，近场/受控场景可能只有较早的最后有效帧。旧视频及旧字幕版本保留。字幕校准状态以绑定协议和真实POLICY为准，原runtime的旧UN-CALIBRATED字面状态已版本化修正，不改原始trace。

{video_links}

**后台、下一步与完成条件**

```
{service.strip()}
```

当前进程：{json.dumps(actual_processes,ensure_ascii=False)}。真实物理worker={qp.get('worker_pid')}，task={qp.get('current_job')}，队列状态={qp.get('status')}。如后台处于渲染，不能把renderer计为物理worker；Heartbeat路径为{D/'HEARTBEAT.json'}。完整任务状态及余队列位于{out/'CHECKPOINT.json'}、{out/'QUEUE_STATE.json'}和版本化round注册文件。快照时间之后的运行以实时文件为准。

已实现后续队列：优先新延迟RGB-D普通帘Native参考/在线配对；继续其余代表场景；按九场景Train/Validation/Calibration滚动扩充，每累计约24条新增Train/Validation再训练R2-M五初始化并重校准，不逐episode训练、不设固定32次调用限制。保留单Kit、资源/超时保护和按分支有限熔断。当前Train+Validation为{current_tv}，当前权重用其中{n_train+n_val}条，距120尚差{max(0,120-current_tv)}，距400尚差{max(0,400-current_tv)}；未知/失败不填充计数。Test/Confirmation保持关闭，尚无最终模型冻结或Experiment B启动。

下一增长轮已有63个未执行配置的不可变注册：{growth}，Train 27 / Validation 18 / Calibration 18，覆盖全部九类，未开启Test/Confirmation。注册数量不计作完成数量。当前包含受控和RGB-D两种初始化，匹配外层不代表机器人初态逐位相同，需分层统计；最终独立运行统一要求RGB-D接近。

A导入审核与真实执行已恢复；B九场景新版在线待补；C完成81条开发数据的五初始化，规模化目标未达；D新随机化链路已有单配置物理验收，九类覆盖未完成；E小样本独立校准已完成；F真实P和提前B闭环已取得；G未见测试确认未开展；H结构、输入、历史及停止接口已审计；I已有关键视频/曲线，其他场景待补。Experiment A不宣称RESEARCH_COMPLETE。当前不需要人工签名或JSON审批，剩余是明确技术与实验工作。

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
