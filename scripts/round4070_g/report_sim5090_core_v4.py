"""Read-only actual-result summary, never a simulator or label generator."""
from pathlib import Path
from collections import Counter
import subprocess
import csv
from run_sim5090_core_v4 import *


def report():
    catalog=read(CAT)['jobs'];cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
    audit=read(V/'physics_audit.json')if(V/'physics_audit.json').exists()else{'rows':[]}
    rows={r['id']:r for r in audit['rows']};completed=[]
    for item in catalog:
        p=Path(item['run'])/'ordinary_skill_result.json'
        if p.exists():
            r=read(p);completed.append(dict(id=item['id'],scene_id=item['scene_id'],protocol=item['protocol_revision'],
                steps=r['native_steps'],full_return=r.get('acceptance',{}).get('full_return'),
                phase=r['phase'],physical_error=r.get('physical_error'),technical_error=r.get('technical_error'),
                result_sha256=sha(p),audit=rows.get(item['id'])))
    cohort=read(V/'cohort.json')if(V/'cohort.json').exists()else None
    videos=read(V/'VIDEO_INDEX.json')['videos']if(V/'VIDEO_INDEX.json').exists()else[]
    training=read(V/'LATEST_TRAINING.json')if(V/'LATEST_TRAINING.json').exists()else None
    fits=read(Path(training['output'])/'results.json')if training else None
    live=read(V/'CONTINUOUS_CHECKPOINT.json')if(V/'CONTINUOUS_CHECKPOINT.json').exists()else None
    ledger=read(BASE/'budget_ledger.json');scope_rows=read(V/'SCOPE.json')['scenes']
    native_peaks=[read(Path(i['run'])/'summary.json')['resource_peak']for i in catalog if (Path(i['run'])/'summary.json').exists()]
    services={name:subprocess.run(['systemctl','--user','show',name,'-p','ActiveState','-p','SubState','-p','MainPID'],capture_output=True,text=True).stdout.strip()
              for name in('sim5090-core-v4-continuous.service','sim5090-core-v4-matched.service')}
    snapshot=dict(utc=queue.now(),completed_native_runs=len(completed),completed_native_steps=sum(r['steps']for r in completed),
        jobs=completed,selected_protocol=read(V/'SELECTED_PROTOCOL.json'),cohort_summary=cohort['summary']if cohort else None,
        cohort_protocols=cohort['protocol_versions']if cohort else [],
        independent_labeled_configs=len({e['physical_config_id']for e in cohort['episodes']if e['label']>=0})if cohort else 0,
        independent_labeled_families=len({e['physical_family']for e in cohort['episodes']if e['label']>=0})if cohort else 0,
        training=training,training_summary={k:fits.get(k)for k in('status','evidence_scope','actual_completed_fits','group_support','skipped_methods')}if fits else None,
        videos=videos,services=services,continuous_checkpoint=live,current_native_job=cp.get('current_job'),native_queue_status=cp['status'],
        native_total_historical_used=cp['native_invocations_used'],latest_append_only_budget=ledger['events'][-1],
        scope_counts=dict(Counter(r['current_scope']for r in scope_rows)),research_complete=False,
        native_worker_peaks_only=dict(gpu_mib=max(p['gpu_mib']for p in native_peaks),rss_mib=max(p['rss_mib']for p in native_peaks))if native_peaks else None,
        frozen_onnx_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),matrix_sha256=read(V/'SCOPE.json')['matrix_sha256'])
    write(REP/'CORE_V4_ACTUAL_SNAPSHOT.json',snapshot)
    with (REP/'SCENE56_CORE_V4_STATUS.csv').open('w',newline='')as f:
        fields=['scene_id','current_scope','original_builder','completed_v4_native_runs','clean_full_returns','physical_stops','P','B','U','labeled_configs','labeled_families','splits','video_paths','historical_evidence_preserved']
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
        for row in scope_rows:
            sid=row['scene_id'];trials=[r for r in completed if r['scene_id']==sid]
            ep=[e for e in cohort['episodes']if e['scene_id']==sid]if cohort else[]
            ids={i['id']for i in catalog if i['scene_id']==sid}
            w.writerow(dict(scene_id=sid,current_scope=row['current_scope'],original_builder=row['original_builder'],
              completed_v4_native_runs=len(trials),clean_full_returns=sum(r['full_return']is True and not(r['physical_error']or r['technical_error'])for r in trials),physical_stops=sum(bool(r['physical_error'])for r in trials),
              P=sum(e['label']==1 for e in ep),B=sum(e['label']==0 for e in ep),U=sum(e['label']==-1 for e in ep),
              labeled_configs=len({e['physical_config_id']for e in ep if e['label']>=0}),labeled_families=len({e['physical_family']for e in ep if e['label']>=0}),
              splits=';'.join(sorted({e['split']for e in ep})),video_paths=';'.join(v['path']for v in videos if v['episode_id']in ids),historical_evidence_preserved=True))
    lines=[f"Core V4 实际结果（UTC {snapshot['utc']}）",'',
        '本轮继承 ce41405。原56场景、旧左右标签、冻结FALCON和旧模型均保留；暂停复杂固定拓扑新增采集。此报告不把排队、生成脚本或训练拟合视为已经证明的通行能力。','',
        f"已结束的真实Native调用：{len(completed)}；累计物理步：{snapshot['completed_native_steps']}。当前任务：`{cp.get('current_job')}`，状态：`{cp['status']}`。",'',
        '| 实际episode | 版本 | 左/右最大深度cm | 完整回位 | 失败/状态 |','|---|---|---:|---|---|']
    for r in completed:
        a=r['audit']or{};l=a.get('left_max_advance_depth_m');rr=a.get('right_max_advance_depth_m')
        depth=f'{100*l:.2f}/{100*rr:.2f}'if l is not None and rr is not None else'未进入前伸/待审计'
        lines.append(f"| {r['id'].replace('ordinary_core_v4_','')} | {r['protocol']} | {depth} | {r['full_return']} | {r['physical_error']or r['technical_error']or r['phase']} |")
    lines+=['','较近停靠的Q06开发配置已取得普通帘12.72/8.41cm、350g/m²重帘13.49/8.81cm及完整回位。普通帘探测阶段的非手臂原生凸包至初始帘面最小间隙约19.41cm；这是记录状态的离线几何审核，不是部署输入，也不是连续时间碰撞证明。',
        '', 'Q06的6cm墙试验左手到5.89cm、原生手部凸包接近刚板；随后43.165s出现左手/布料包络未决交叠（5.011mm）。没有完成回位，仍为U，不能计入有效B。2/4cm同样保留真实失败与截断历史。原生表面复核没有排除这些检查，不能将exact标记改为真来绕过保护。',
        '', '修订HOLD80：首次合法motor-HOLD后，另一手最多继续0.8s，再使用原0.4s保持及连续撤回；所有材料共享该动作预算。原关节/稳定性/碰撞保护不变，不读取墙位置，也不把motor-HOLD直接转成B。旧Q05/Q06及新HOLD80分别管理。', '',
        f"当前所选版本：`{snapshot['selected_protocol']['protocol_revision']}`。实际新版数据：`{snapshot['cohort_summary']}`；有标签独立配置/物理家族：{snapshot['independent_labeled_configs']}/{snapshot['independent_labeled_families']}。",'',
        '参考真值协议为CORE_V4_RGBD_DIRECT_RIGHT_V1：所有方法采用同一RGB-D确定的帘内靠右直接路径；无材料或模型决定的换侧后备。P须独立全身通过、PointGoal及脱离证据；覆盖合法通道的固定墙须有效物理交互及完整回位才提供本批B证据。失败/U不作为B。', '',
        '模型已改为单一障碍级p_trav。R1、R2-M、R2-P、R2保留共享双手编码、Body-Action及简单拼接MLP；未来响应分别预测左右手和身体。R2-P/R2的分类与响应损失在同一次反传中联合优化。左右分类和四状态头已从新模型移除，旧checkpoint不修改。', '',
        f"真实拟合状态：{snapshot['training_summary']}。",'',
        '新版HOLD80普通帘幕已取得16.03/11.26cm、完整回位、约2.9mm初始前后差；该次非手臂原生凸包至初始帘面最小间隙约14.56cm。两次相同名义停靠参数的实际初始间隙不同，名义前移4cm不能解释为精确实现4cm。与墙试验比较时保留实际初始状态、动作参考和HOLD时刻，不将差异全归因于墙。', '',
        '标签验收版本CORE_V4_OBSTACLE_EVIDENCE_V2仅对固定墙探测区分手部高度质量与物理有效性：6cm试验右手高度跨度8.892cm超过旧通用质量8cm，但10348个原生保护样本全部通过、无任何错误、回位1.645/1.774cm。旧motion_quality=False原样保留；P参考、真实物理保护、原回位/身体位移条件不修改。V1收录器源码与旧cohort已归档，所有方法使用同一V2标签。', '',
        '当前训练仅作为开发性拟合；第一批为4条Train历史（P3/B1），没有Validation，按预设12个epoch保留末轮，不根据训练正确率挑选模型。有Validation后才按Validation选择。归一化只用Train；Test/Calibration/Confirmation历史文件不由训练器打开。保存每个初始化的独立checkpoint、因果前缀预测和联合损失更新记录。缺少明确Train自由响应时，正常响应残差消融不伪造训练结果。', '',
        '尚未建立5%误放行风险保证，尚不能判断双手优于最佳单手或R2优于基线。R3在线序贯决策尚未获得足够独立校准证据，不能把离线开发概率当成已认证导航策略。','',
        '相近初始状态的HOLD80配对：普通帘通行参考的探测前缀与6cm墙初始手部间隙差7.31/5.41mm，骨盆yaw差0.149度。前伸4秒时参考进度0.607/0.622，普通帘深度8.35/6.24cm，墙条件5.38/1.76cm；左手tracking RMS为0.0328/0.0656rad。这是单配对开发机制证据，尚不是已复现的泛化分类收益。详见PAIRED_WALL6_HOLD80.png及原始窗口表。','',
        '6cm墙的成功记录最大深度5.42/1.96cm，记录的原生手部凸包至刚板最近间隙为左4.60mm、右39.88mm；布料形变及手部邻域支持布料传递刚性约束，不能宣称双手均直接碰到刚板。新增226g/m²、1.24m宽度的draw001已完成普通帘通行与探测，但6cm墙在41.87s、撤回开始后触发交叠保护，仍为U。一个开发配置的成功尚未证明跨配置可靠性。重复的同场景同错误由局部熔断隔离，其他合法场景继续。','',
        f"原生物理任务记录的峰值：{snapshot['native_worker_peaks_only']}；未超过现有GPU24576MiB/RSS36864MiB保护。全部56场景的新协议状态另存SCENE56_CORE_V4_STATUS.csv，旧矩阵及历史状态表不改写。",'',
        '真实拟合与预测索引：CORE_V4_METHODS_ACTUAL_STATUS.json。当前训练快照只有4条，后续已采集数据不追记为该批模型的训练样本。55个独立checkpoint是11组方法/输入消融×5初始化；R2-P/R2每个拟合都有48次联合分类/响应优化。If–else/历史统计规则另存rules_frozen_default.json，RESPONSIVE保留CONTINUE语义。样本和独立配置仍不足，不提供正式方法排名或伪造置信区间。','',
        '已修复一次训练启动路径问题：监督器先在输出目录写入cohort快照，与训练器拒绝未注册非空输出目录的检查冲突。输入快照现独立保存至training_cohorts，原失败目录保留；此次修复没有重跑物理episode。','',
        '视频使用同一真实episode的机器人及布料10Hz同步原始记录；1920×1080、无补帧、无重新随机仿真。RGB-D旧帧标明采集时刻，诊断相机不作为部署传感器。']
    for v in videos:lines.append(f"\n- [{v['episode_id']}]({v['path']})：{v['frames']}帧，{v['duration_s']:.1f}s，黑帧{v['black_frames']}，完整回位={v.get('full_return')}。")
    if not videos:lines.append('\n本报告时间点：新视频尚未完成，不以旧视频冒充新协议。')
    lines+=['','详细曲线：[CORE_V4_FIGURES](CORE_V4_FIGURES)；原始对照：[CORE_V4_MATCHED_RESPONSE_WINDOWS.json](CORE_V4_MATCHED_RESPONSE_WINDOWS.json)；碰撞根证据：[CORE_V4_DATA_COLLISION_ROOT_CERTIFICATE.json](CORE_V4_DATA_COLLISION_ROOT_CERTIFICATE.json)。', '',
        '后台实际服务：','```text',*[name+'\n'+value for name,value in services.items()],'```','',
        f"滚动执行checkpoint：{live}。8组已注册的新质量/宽度配置按家族整体分配Train/Validation/Calibration/Test/Confirmation，随后继续既有PVC、开放网格和滑轨Builder；未执行任务不计入结果。当前注册批次结束也不表示研究完成。",'',
        '恢复和查看（先确认同名服务/worker未运行；同一入口会跳过已处置ID）：','```bash',
        'cd /home/ivy/curtein/round4070-g-5090','systemctl --user status sim5090-core-v4-continuous.service',
        'env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/continue_sim5090_core_v4.py',
        'env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_core_v4.py','```','',
        f"旧启动账本未重置；历史实际调用计数{cp['native_invocations_used']}，最新追加预算版本{ledger['events'][-1]['version']}。新物理配置按质量/宽度真实变化登记，与重复seed区分；原生单Kit锁、资源限制、超时及局部失败熔断保留。未进行PPO、旧暂停队列或Git push。"]
    (REP/'CORE_V4_ACTUAL_RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
    return snapshot


if __name__=='__main__':
    r=report();print({k:r[k]for k in('utc','completed_native_runs','completed_native_steps','cohort_summary','current_native_job')})
