"""Current recovery evidence, without opening held-out sensor histories."""
from pathlib import Path
from collections import Counter
from run_sim5090_core_research import ROOT,BASE,OUT,REP,queue
from run_sim5090_v1 import read,write

def report():
    from analyze_sim5090_core_matched import recovery_analysis
    recovery_analysis()
    cohort=read(OUT/'cohort_v1.json');audit=read(OUT/'run_audit_v1.json')['jobs']
    eligible=[e for e in cohort['episodes']if e.get('formal_eligible')]
    splits={}
    for split in ('train','validation','calibration','test'):
        rows=[e for e in eligible if e['split']==split]
        splits[split]=dict(P=sum(1 in e['labels'].values()for e in rows),B=sum(set(e['labels'].values())=={0}for e in rows),episodes=len(rows),families=len({e['matched_family']for e in rows}),physical_configs=len({e['group']for e in rows}),P_families=len({e['matched_family']for e in rows if 1 in e['labels'].values()}))
    video_index=REP/'RECOVERY_VIDEO_INDEX.json';vids=read(video_index)['videos']if video_index.exists()else[]
    state=read(OUT/'RECOVERY_V2_CHECKPOINT.json')
    native=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
    training=read(OUT/'training_status.json')if(OUT/'training_status.json').exists()else{}
    evaluation=read(OUT/'evaluation_status.json')if(OUT/'evaluation_status.json').exists()else dict(status='NOT_RUN')
    dev=read(OUT/'model_development_recovery_v2/result.json')if(OUT/'model_development_recovery_v2/result.json').exists()else{}
    response=read(OUT/'response_recovery_early_v2/result.json')if(OUT/'response_recovery_early_v2/result.json').exists()else{}
    bounded=read(REP/'BOUNDED_CLOTH_CONTINUATION_V2.json')if(REP/'BOUNDED_CLOTH_CONTINUATION_V2.json').exists()else{}
    gates=read(REP/'GATE_AUDIT_V2.json');rules=read(REP/'E1_E2_EXECUTION_STATUS.json')
    newrows=[r for r in audit if r['id'].startswith('ordinary_core_recovery_v2_')and r['status']not in('NOT_RUN','CANCELLED_BEFORE_NATIVE')]
    fixed_ids=('BI_C_LEFT_BOTTOM_CORNER','BI_C_RIGHT_BOTTOM_CORNER','BI_C_THREE_MISSING_BOTTOM_LEFT','BI_C_THREE_MISSING_BOTTOM_RIGHT','BI_C_FOUR_CORNERS','BI_F_TOP_RAIL')
    fixed_histories={sid:sum(r['scene_id']==sid and bool(r.get('history'))for r in newrows)for sid in fixed_ids}
    snapshot=dict(utc=queue.now(),recovery_state=state,native_current={k:native.get(k)for k in('status','current_job','worker_pid','heartbeat_utc')},formal_splits=splits,formal_training=training,formal_evaluation=evaluation,response_training=response,development_training=dev,bounded_continuation=bounded,new_physics=[{k:r.get(k)for k in('id','scene_id','split','role','status','technical_reason','label','passage_proof')}for r in newrows],video_paths=[v['path']for v in vids],research_complete=False)
    write(REP/'RECOVERY_ACTUAL_SNAPSHOT_V2.json',snapshot)
    lines=['# Core V1 正例恢复及门禁修订：实际结果',f'更新时间：{snapshot["utc"]}。研究尚未完成；此文件仅汇总已落盘证据。','',
        '1. **当前GPU任务**：恢复入口状态 `'+state['status']+'`；Native任务 `'+str(native.get('current_job'))+'`，worker PID `'+str(native.get('worker_pid'))+'`。渲染和物理串行使用单Kit锁；训练开发采用CPU单线程。',
        '2. **手速门禁来源**：世界X绝对速度0.20 m/s、碰撞表面速度模长0.50 m/s都是项目附加软件门禁，不是G1官方端点速度上限。旧Core站立分支覆盖了已有诊断策略。新协议 `CORE_EVIDENCE_GATES_V2` 只把这些量改为原始诊断，保留Native关节位置/速度/力矩、非有限状态、跌倒/姿态、碰撞穿透等停止机制。',
        '3. **4 cm失败原因**：draw005 seed7362在32.160 s的extend阶段，右手表面速度模长0.517788 m/s超过0.50；该次左右|vx|为0.156372/0.077619 m/s，没有触发X阈值。相对冻结falcon_contract上限的最大关节速度比0.02437、施加力矩比0.27794；实际执行器缩放另存于native_motor_limit_readback.json。另一个seed7363则是右手X速度0.202618超过0.20，不能混为同一种事件。详细线/角速度分解、参考、tracking、负载和200 Hz邻近窗口见GATE_AUDIT_V2.json。',
        '   修订后的配对4cm试验运行6877步，在34.385 s撤回阶段由保留的几何保护停止：right_rubber_hand与布料face691的保守外包络内重叠证据5.387 mm。不能排除超5mm穿透，因此保留技术无效/U；不能因旧手速不再截断就把它标B。',
        '4. **布料保护与脱离**：旧数据存在仍近身与已远离身体两类速度触发，不能统一解释成缠绕。draw002左参考触发时other-body近邻约0.994 m、draw003右seed7363约0.501 m，且已记录全身越面；近邻距离本身不等于完成PointGoal或独立认证脱离。旧技术失败不回写为P。',
        '5. **布料门禁修订**：新协议把单独节点速度>5 m/s改为诊断，attachment漂移>20 mm、邻边伸长比>3仍硬停止，真实布料/机器人穿透仍检查。NVIDIA deformable-surface schema的maxVelocity是可配置量（默认inf），并未把5 m/s规定为通用数值有效性界线；这不是对任意高速状态安全性的保证。',
        '   官方来源：[PhysxDeformableSurfaceAPI](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_deformable_surface_a_p_i.html)。',
        '   短续跑实际结果：`'+str(bounded)+'`。诊断尾段有界2秒，不生成监督标签。',
        '   后续完整有效P参考中，draw003右侧实际节点速度峰值7.201 m/s、最大邻边拉伸1.115、attachment漂移0.132 mm；draw002左侧峰值6.473 m/s、拉伸1.152、漂移0.121 mm。两者均完成物理有效的全身通过与脱离，旧5m/s单项终止会再次截断。该证据支持取消这一个无依据硬停止，不能推广为任意高速布料都有效。',
        '6. **独立P恢复**：见下方实际split及新任务明细；只接受完成、全身通过、目标到达、脱离和物理有效性共同成立的参考。不把无墙探测直接标P。',
        '   真实材料/几何对照见CORE_MATERIAL_ACTUAL_COMPARISON_V2.json：同一216.547 g/m²、1.494 m宽配置旧版被速度门禁截断，新版通过；288.879 g/m²、1.294 m宽左侧参考及350 g/m²、1.28 m宽重帘参考亦已通过。均保留约3.50 cm下摆高度、原FALCON及碰撞。原生材质density/thickness/friction/damping已回读；mass=0为自动质量模式，不把名义面积×面密度冒充已直接量测的求解器总质量。未开展重量优化。',
        '7. **固定拓扑**：新任务复用原56场景中的左右底角、三角镜像、四角及滑轨Builder。本轮已实际落盘的合法历史数量（可以包含技术停止前的截断历史，不能据此认证场景有效）：`'+str(fixed_histories)+'`。零表示尚无实际反馈，不能把注册任务说成已验证。原56场景保留。','',
        '8. **正式监督数据（episode口径）**：P表示至少一个已独立证实侧通行；B表示双侧均有有效阻挡证据，UNKNOWN不算B。',
        '| Split | P | B | Episode | 物理配置 | 家族 | P家族 |','|---|---:|---:|---:|---:|---:|---:|']
    for s,c in splits.items():lines.append(f'| {s} | {c["P"]} | {c["B"]} | {c["episodes"]} | {c["physical_configs"]} | {c["families"]} | {c["P_families"]} |')
    lines+=['','家族不跨split移动；Confirmation不用于门禁调试或训练选择。Core Test按冻结协议留作评价，不用于门禁调试或阈值选择。当前恢复结果仍属开发研究，不宣称最终确认。','',
        '9. **E1/E2口径**：原TP4/TN7/FP10/FN0来自全部21条Train参考，包含4条混合起步pilot；正式Train仅17条（P2/B15），排除这4条pilot。两者不是同一个分母。原报告没有改阈值；现在分别输出 `train_reference_check` 和 `formal_train_reference_check` 以及实际episode ID。当前完整结果见E1_E2_EXECUTION_STATUS.json。',
        '   旧workflow还会因docking布尔量不适用于Core正常步态接近，把干净完整参考记为TASK_INCOMPLETE。v91仅修正后续Core执行状态口径：要求真实完整回位，以及参考角色的passage；独立数据审核仍单独认证P/B/U。旧checkpoint状态不回写。',
        '10. **真实训练**：响应预测 `'+response.get('status','NOT_RUN')+'`，'+str(response.get('actual_physical_histories',0))+'条合法Train历史、'+str(response.get('actual_response_training_updates',0))+'次真实更新，loss曲线及checkpoint SHA已保存。三轮Train-only开发训练已完成 '+str(len(dev.get('results',[])))+' 个结构/消融，各自独立checkpoint；含R1、R2-M、R2-P/R2结构、MLP-S/H和TCN。R2-P/R2的响应损失训练在独立响应实验中完成，不能把分类梯度检查称为完整联合训练。它们都是开发验证，不构成跨场景排名。正式五初始化状态：`'+str(training.get('status'))+'`。R3仍需真实提前停止分支及独立校准，尚未宣称实现在线控制。','',
        '   五初始化拟合完成与独立评价完成是两回事。当前正式评价状态：`'+str(evaluation.get('status'))+'`；早期拟合冻结版本缺少Cal/Test正例时，评价器会等待，不把后来新样本静默换进旧manifest。后续完整恢复批次形成新冻结版本再拟合/评价。当前不宣布最终优胜方法。','',
        '11. **真实视频**：全部为原episode同步机器人+布料状态，1920×1080、实际10 Hz，未补帧，无停止后的虚构运动。屏幕标注NO TRAVERSABILITY MODEL / OFFLINE STATE REPLAY。']
    for v in vids:lines.append(f'- [{Path(v["path"]).name}]({v["path"]})：{v["frames"]}帧，{v["duration_s"]}秒，解码VERIFIED、黑帧{v["black_frames"]}；源 `{Path(v["source"]).name}`。')
    lines+=['','12. **后台与续跑**：旧负例滚动服务暂停。恢复服务按配对诊断→独立P→匹配固定/墙条件→训练→P优先新物理家族滚动执行；相同未修复技术失败有限熔断，不退回6 cm负例无限采集。保留原预算账本并仅追加实际任务额度，原始失败不删除。','',
        '本轮新增实际结果（物理状态与独立参考标签分开）：','| Task | 场景 | Split | 角色 | 物理状态 | 参考标签 | 具体技术原因 |','|---|---|---|---|---|---|---|']
    for r in newrows:
        cells=[str(r.get(k,'')).replace('|','/')for k in('id','scene_id','split','role','status')]
        cells += ['P'if r.get('label')==1 else'B'if r.get('label')==0 else'U',str(r.get('technical_reason','')).replace('|','/')]
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','新参考P的独立物理证据：']
    for r in newrows:
        if r.get('passage_proof'):lines.append('- `'+r['id']+'`：`'+str(r['passage_proof'])+'`。')
    lines+=['','![200Hz布料短续跑实测](BOUNDED_CLOTH_CONTINUATION_V2.png)']
    for prefix in ('RECOVERY_MATCHED_WALL','RECOVERY_MATCHED_TOPOLOGY'):
        if(REP/(prefix+'_RESPONSE_ANALYSIS.json')).exists():lines+=['',f'![真实匹配历史共同时间窗]({prefix}_COMMON_TIME.png)',f'仅解释性比较，完整时间窗/参考进度/命令分歧统计：{prefix}_RESPONSE_ANALYSIS.json；不填补技术终止后的历史，不据此声称统计可分。']
    lines+=['','恢复命令（先检查服务，避免双worker）：','```bash','systemctl --user status sim5090-core-recovery.service','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_core_recovery.py --run','```','保留冻结FALCON、旧模型、全部原始trial。暂不push。']
    (REP/'CORE_RECOVERY_V2_RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
    (REP/'RECOVERY_VIDEO_INDEX.md').write_text('# Core V1 实际中间过程视频\n\n'+'\n'.join(f'- [{Path(v["path"]).name}]({v["path"]}) — {v["duration_s"]} s；源 `{Path(v["source"]).name}`；同步离线状态回放。'for v in vids)+'\n')
    return snapshot

if __name__=='__main__':report()
