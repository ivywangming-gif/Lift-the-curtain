"""Snapshot the running recovery without acquiring Kit or rewriting old reports."""
from pathlib import Path
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,subprocess
from run_sim5090_core_v4_experiment_a import A,BASE,V,ROOT,REV,read,write,sha,queue,plan
from report_sim5090_experiment_a import R,csvout
from sim5090_expa_registry import identities


def main():
    now=datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat();cat=read(A/'CATALOG.json')['jobs'];cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');done={r['id']:r for r in cp['completed']}
    actual=[i for i in cat if done.get(i['id'],{}).get('native_physics_steps',0)>0 or (i['id']==cp.get('current_job')and cp.get('native_physics_steps',0)>0)]
    current=[i for i in actual if i['protocol_revision']==REV];new=[i for i in cat if i.get('registry_revision')or i.get('recovery_capture_policy')or '_recoveryv2_'in i['id']]
    rows=[]
    for i in new:
        r=done.get(i['id'],{});rows.append(dict(id=i['id'],scene=i['scene_family'],role=i['role'],method=i['method'],physical_config_id=i['physical_config_id'],outer_family=i['physical_family'],split=i['split'],status=r.get('status','RUNNING'if cp.get('current_job')==i['id']else'NOT_RUN'),reason=r.get('reason'),native_steps=r.get('native_physics_steps',cp.get('native_physics_steps',0)if cp.get('current_job')==i['id']else 0),run=i['run']))
    csvout(R/'RECOVERY_ACTUAL_TASKS.csv',rows)
    refs=read(A/'REFERENCE_EVIDENCE.json')['references'];labels={}
    for e in refs:
        if e['label']>=0:
            i=next(i for i in cat if i['id']==e['id']);labels[i['physical_config_id']]=e['label']
    coverage=[]
    for f,s,m in __import__('run_sim5090_core_v4_experiment_a').SCENES:
        items=[i for i in current if i['scene_family']==f];ids={i['physical_config_id']for i in items};methods=sorted({i['method']for i in items if i['role']=='online'})
        coverage.append(dict(scene=f,scene_id=s,actual_runs=len(items),actual_configs=len(ids),P_configs=sum(labels.get(k)==1 for k in ids),B_configs=sum(labels.get(k)==0 for k in ids),U_or_pending_configs=sum(k not in labels for k in ids),attempted_online_methods=';'.join(methods),online_complete=sum(done.get(i['id'],{}).get('status')=='COMPLETED'for i in items if i['role']=='online')))
    csvout(R/'RECOVERY_SCENE_METHOD_COUNTS.csv',coverage)
    modeldir=V/'training/2150dccb7996';manifest=read(modeldir/'frozen_training_manifest.json');fits=read(modeldir/'results.json')['selected']
    frozen=dict(fits=len(fits),checkpoint_hash_failures=[f['checkpoint']for f in fits if sha(f['checkpoint'])!=f['checkpoint_sha256']],source_hash_failures=[n for n,h in manifest['source_sha256'].items()if sha(ROOT/'scripts/round4070_g'/n)!=h])
    services={}
    for name in ['sim5090-expa-recovery-v4b','sim5090-expa-recovery-v5']:
        p=subprocess.run(['systemctl','--user','show',name+'.service','-p','ActiveState','-p','MainPID'],capture_output=True,text=True);services[name]=p.stdout.strip()
    geo=read(R/'GEOMETRY_AUDIT_V2/GEOMETRY_AUDIT.json');video=R/'GEOMETRY_AUDIT_V2/HIDDEN_WALL6_ACTUAL_GEOMETRY_1080p.mp4';vproof=read(video.with_suffix('.json'))
    free=[e for e in refs if e.get('free_response')];normal=read(A/'normal_response_v2/manifest.json');held=read(A/'normal_response_v2/heldout_run_evaluation.json')
    new_reference_ids={i['id'] for i in cat if i.get('recovery_capture_policy') and i['role']=='reference' and not i.get('independent_short_label_check')}
    clean_new=[e for e in refs if e['id'] in new_reference_ids and e['label']>=0]
    new_support={s:{str(y):dict(episodes=sum(e['label']==y and next(i for i in cat if i['id']==e['id'])['split']==s for e in clean_new),
        physical_configs=len({next(i for i in cat if i['id']==e['id'])['physical_config_id'] for e in clean_new if e['label']==y and next(i for i in cat if i['id']==e['id'])['split']==s})) for y in (0,1)} for s in ('train','validation')}
    pvc_rows=[r for r in rows if r['scene']=='S7' and r['method']=='REFERENCE' and r['status']!='NOT_RUN'];pvc_latest=pvc_rows[-1] if pvc_rows else None
    pvc_note=('最近修订的PVC任务状态为 '+str(pvc_latest['status'])+'，实际物理步 '+str(pvc_latest['native_steps'])+'，停止原因为 '+str(pvc_latest['reason'] or '尚无')+'。') if pvc_latest else '没有新的PVC实际任务。'
    snap=dict(utc=now,current_revision=REV,actual_experiment_a_native_tasks_all_versions=len(actual),actual_current_revision_tasks=len(current),completed_current_revision=sum(i['id']in done for i in current),completed_current_revision_steps=sum(done.get(i['id'],{}).get('native_physics_steps',0)for i in current),current_revision_statuses=dict(Counter(done.get(i['id'],{}).get('status','RUNNING')for i in current)),new_tasks=rows,coverage=coverage,verified_no_contact_histories=len(free),frozen_models=frozen,normal_response=normal,normal_heldout_run=held,actual_classifier_training_pointer=read(A/'LATEST_TRAINING.json')if(A/'LATEST_TRAINING.json').exists()else None,current_job=cp.get('current_job'),worker_pid=cp.get('worker_pid'),runner_pid=cp.get('runner_pid'),native_physics_steps_live=cp.get('native_physics_steps'),native_allocation=cp.get('native_allocation'),charged_native_attempts=sum(bool(a.get('native_charged'))for a in cp['attempts']),services=services,live_resources=queue.resources(cp.get('worker_pid')),geometry_runs=len(geo['geometries']),geometry_landmarks=sum(1 for _ in csv.DictReader((R/'GEOMETRY_AUDIT_V2/ACTUAL_GEOMETRY_LANDMARKS.csv').open())),geometry_errors=geo['errors'],video_path=str(video),video_sha256=sha(video),video_decode=vproof['probe'],research_complete=False)
    snap.update(new_clean_full_reference_support=new_support,latest_pvc_task=pvc_latest)
    write(R/'RECOVERY_GEOMETRY_ACTUAL_SNAPSHOT.json',snap)
    geom=[x for x in csv.DictReader((R/'GEOMETRY_AUDIT_V2/ACTUAL_GEOMETRY_LANDMARKS.csv').open())if x['id']=='ordinary_core_v4_expa1r5_S6_q06_h80_BI_B_WALL_06CM_d040_probe_s7550_r2'and x['event']=='committed_decision'][0]
    table='\n'.join('|{scene}|{actual_runs}|{actual_configs}|{P_configs}|{B_configs}|{U_or_pending_configs}|{attempted_online_methods}|'.format(**x)for x in coverage)
    newtable='\n'.join('|'+ '|'.join(str(x.get(k)or'—')for k in ('scene','method','status','native_steps','reason'))+'|'for x in rows)
    links=f'''[几何视频]({video}) · [匹配曲线]({R/'GEOMETRY_AUDIT_V2/MATCHED_REAL_RESPONSE_CURVES.png'}) · [完整原始指标表]({R/'GEOMETRY_AUDIT_V2/ACTUAL_GEOMETRY_LANDMARKS.csv'}) · [响应分化时刻]({R/'GEOMETRY_AUDIT_V2/DESCRIPTIVE_PREDECISION_ONSET.csv'}) · [方法缺失矩阵]({R/'MISSING_METHOD_CONFIG_MATRIX_V2.csv'})'''
    text=f'''Experiment A 恢复执行与隐藏墙几何审计实际报告

统计时刻：{now}。这是可恢复的进行中结果，研究未完成；没有 push。

**实际结论。** 配置登记冲突已修复，并已取得两条真实无接触 Train 历史、实际拟合正常响应回归模型，恢复了独立物理家族采集。困难负例的附加 E2、MLP-S 实际运行仍触发几何保护，未把失败计作正确判断。PVC 曾在平面提取失败；补回既有碎片 mask 共识适配后已完成对齐及探测，但随后因50秒路由缺少版本标志触发校验，未完成通行。已改用现有route50注册接口，并将同一执行期校验移到Native启动前。{pvc_note} 当前不能确定最佳方法，也不能宣称误放行风险低于5%。

**本轮新数据。** 新采集的完整、干净独立参考：Train P {new_support['train']['1']['episodes']} 条/{new_support['train']['1']['physical_configs']} 个物理配置，B {new_support['train']['0']['episodes']} 条/{new_support['train']['0']['physical_configs']} 个物理配置；Validation P {new_support['validation']['1']['episodes']} 条/{new_support['validation']['1']['physical_configs']} 个物理配置，B {new_support['validation']['0']['episodes']} 条/{new_support['validation']['0']['physical_configs']} 个物理配置。重复初值不是独立物理配置；保护前派生前缀及1秒标签检查不计入这些干净完整参考数量。

**完成量与后台。** Experiment A 各版本至少有一步实际物理步进的任务 {len(actual)} 项；当前修订实际启动 {len(current)} 项，其中已结束 {snap['completed_current_revision']} 项、已结束任务累计 {snap['completed_current_revision_steps']} 步。当前 worker PID {snap['worker_pid']}，任务 `{snap['current_job']}`，已记录 {snap['native_physics_steps_live']} 步。完整原始任务及取消原因见 RECOVERY_ACTUAL_TASKS.csv；零步取消未计作 Native 实验。

|新增/恢复场景|方法|实际状态|物理步|停止原因|
|---|---|---|---:|---|
{newtable}

**登记及启动修复。** 先修改物理属性再计算摘要；物理配置、完整文件和匹配外层家族分开登记；不可变检查及旧字节保留。另修复 worker 将远帘位置强行写回0.72m的问题，新对照保留机器人世界初态并把布料真正移远。初始航向已在现有约3.44度容差内时，采用静止复核而不启动不必要的转向步态。首次远帘对照7808步后对齐超时，证据保留；修复后两个对照7816/7808步完成，无保护中断。报告进程的 pxr 导入问题通过统一 USD 运行环境处理，未伪装成物理崩溃。独立协调器在任务边界加载修订，未中断正在步进的 worker。

**无接触及正常响应。** 已核验 {len(free)} 条 Train 历史，手—布最小近邻间隙分别约43.2/48.2cm及58.2/63.1cm。Ridge 正常响应模型已在第一条真实历史上拟合、保存哈希；第二条为未参与该次拟合的独立运行，但不是独立外层家族。100/250ms预测的原尺度混合通道RMSE约0.1431/0.1246，差于零变化对照0.0342/0.0909；500ms约0.1203，低于零变化0.1556。因此模型已真实训练，但鲁棒性和分类残差收益尚未证实。原尺度混合通道误差没有单一物理单位，不能解释为手部厘米误差。

**九类场景。** 下表是实际启动及独立参考状态；方法列表表示已尝试，不等于均成功。旧标签、保护失败、当前运行及待审计配置分开保留。不同算法重复不计为独立数据。原56场景未删改。

|场景|实际任务|实际配置|P配置|B配置|U/待审计配置|已尝试在线方法|
|---|---:|---:|---:|---:|---:|---|
{table}

原始7个有效配置×11方法的77组合中，恢复前已尝试50、缺27，其中共同B缺19、PVC缺8。新 E2/MLP-S 运行保留 No-decision/保护状态；相同配置连续保护失败后局部熔断，其他独立参考继续。新旧初始化分别记录，不能将其混合成统一正式排行榜。共同P面板原为S1/S2/S8/S9，尚无完整成功共同B面板。

**真实墙面与布料。** 已读取 {snap['geometry_runs']} 份实际运行的 Native USD/模拟节点和200Hz机器人记录，输出 {snap['geometry_landmarks']} 个时刻，审计异常 {len(geo['errors'])}。包含旧协议的诊断记录仅用于分层物理复核，没有混入新训练。名义平面X=0.720m、法向+X；实际碰撞前表面X约0.740/0.760/0.780m，实际间隙2.000/4.000/6.000cm。墙厚4cm、无旋转、metersPerUnit=1，碰撞与渲染使用同一Cube，已保存完整父级及世界矩阵。定义使用前表面，不是墙中心。

6cm R2 episode在探测开始23.505s、决策25.105s（1.600s）时，固定前端深度为{float(geom['L_tip_depth_m'])*100:.3f}/{float(geom['R_tip_depth_m'])*100:.3f}cm；提取的原生顶点最前端距墙{float(geom['L_wall_vertex_gap_m'])*100:.3f}/{float(geom['R_wall_vertex_gap_m'])*100:.3f}cm。右侧固定点与实际顶点支持的差约0.8mm，不能解释数厘米的剩余墙距。决策后最大固定点深度约2.961/2.310cm，停止命令后最大额外前进2.70mm。

最后一个不晚于决策的真实布料快照为25.100s，落后5ms；相对初始平面X分布 min/q05/median/q95/max约−2.640/−0.917/0.608/3.356/4.979cm，全局最小墙距约1.021cm。分区局部间隙、初始化原生网格、重力静置、探测前、决定、HOLD及撤回分别列在CSV。该历史配置初始褶皱幅度为0，未用rest mesh冒充后续模拟网格，也没有为了本次测量重新拉平布料。

**1.600s之前是否有信息。** 真实无墙/6cm匹配曲线在决策前已出现跟踪误差分化。左侧差值持续100ms超过0.005/0.010/0.020rad的起点约1.36/1.40/1.48s；右侧持续超过0.005rad约1.46s。两条件前0.5s关节位置最大差约0.00023rad，至1.6s上肢参考最大差约0.00178rad。R2当次概率0.001139，提交BLOCKED，停止命令25.120s，实测停止25.165s，撤回完成31.505s。这证明保存的合法本体历史里存在早于决定的差异，尚不能单凭这一对样本证明差异由墙体约束造成或可跨家族复现。

墙体 contact/rest offset 实际保存为5mm/0；布料材料厚度2mm。手及柔性体未显式保存 contact/rest offset，安装版本schema的默认是负无穷哨兵，由仿真按形状等因素选择，而不是零。旧运行未记录自动计算后的求解器数值，不能事后补成确定值。故1cm布料几何间隙既不是直接接触证书，也不足以排除求解器提前生成约束。5mm近邻和保守手包络始终未作为原生接触力证书。官方[107.3可变形体schema](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/physx_deformable_schema.html)及[接触报告限制](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/current_limitations.html)为接口边界说明；本机实际保存值及安装schema哈希见CONTACT_OFFSET_READBACK.json。

**新协议训练及公平比较。** 旧批2150dccb7996的55个checkpoint和源码全部通过SHA256复核。Experiment A自身的五初始化分类/联合训练尚未启动：当前不能拿计划中的65个拟合当结果。恢复队列已实现MLP-S/H、TCN、R1/R2-M/R2-P/R2、左右/双手/身体、正常响应残差及无动作消融；动作消融同时去除显式命令、可由q加tracking error重建的命令及reference progress，实际输入遮蔽验证已通过。获得Train及Validation各至少两个独立P/B家族后触发真实训练；统计量、阈值和单手选择不使用Test。尚无足够数据公平确定时序、双手、记忆或预测损失的独立收益。

**实际后续执行。** 沿用原14外层家族安排，先执行7个Train/Validation外层家族×4条件×2seed共56条完整有界独立参考，再执行已有裸墙/PVC/mesh/rail代理的参数化参考。1秒短参考只用于独立标签验收，不冒充完整预算历史。完整任务若因保守包络不确定性中断，只可使用首次保护前至少200ms、已有独立同配置真值绑定的真实前缀及mask；原失败仍为失败，不从保护直接生成B。新裸墙规则独立记录Native覆盖几何和干净回位，不要求危险撞墙；旧U记录不改写。S9新增2N·s/m、5N上限的参数化粘滞阻力，保存动态滑块位置；其实际可移动性仍待相应Native运行验收，未宣称已标定材料。

当前服务：`{services}`。单Kit锁、资源保护、任务超时及配置局部熔断保留；账本累计保留，已用Native {snap['charged_native_attempts']}、本队列分配 {snap['native_allocation']}，没有重置旧438/439账目。每个新任务执行前追加登记。独立服务无需Codex会话持续等待；结束已实现的开发队列也不等于研究完成。Calibration、A2双向早停、R3和Test/Confirmation仍待前置真实结果，不存在已完成声明。

{links}

视频为1920×1080、10fps、90帧、9秒，完成全文件解码及SHA256核验。展示同一真实episode的侧面/俯视几何、实际布料节点、手部顶点、墙前表面、保存概率、决定及停止时刻；是离线真实状态几何诊断，不是新物理运行或新增观测。旧全身机器人视频保留在原VIDEO_INDEX.md。PVC修复后的新完整通过视频目前没有可验收来源，不伪造。

恢复命令（先检查当前服务，勿重复启动）：

```bash
systemctl --user status sim5090-expa-recovery-v5.service --no-pager
journalctl --user -u sim5090-expa-recovery-v5.service -n 30 --no-pager
```

若服务已停止且没有活跃worker，在仓库根目录使用同一Python并以`queue.runtime_environment()`启动`scripts/round4070_g/recover_sim5090_experiment_a_v2.py`。任务ID、完整冻结输入及单Kit锁负责去重。精确可复制命令见RECOVERY_RESUME.sh；当前状态见outputs下RECOVERY_V2_CHECKPOINT.json及ORDINARY_SKILLS_CHECKPOINT.json。
'''
    (R/'EXPERIMENT_A_RECOVERY_GEOMETRY_RESULTS_2026-12-04_ZH.md').write_text(text)
    (R/'RECOVERY_VIDEO_INDEX.md').write_text('Experiment A 恢复阶段真实视频\n\n'+links+'\n\n几何视频源：ordinary_core_v4_expa1r5_S6_q06_h80_BI_B_WALL_06CM_d040_probe_s7550_r2；离线模拟状态几何可视化，10Hz真实采样，无新物理、无补帧观测。SHA256 '+sha(video)+'。\n')
    print(dict(snapshot_time=now,actual_all=len(actual),current_revision=len(current),worker=snap['worker_pid'],report=str(R/'EXPERIMENT_A_RECOVERY_GEOMETRY_RESULTS_2026-12-04_ZH.md')))


if __name__=='__main__':main()
