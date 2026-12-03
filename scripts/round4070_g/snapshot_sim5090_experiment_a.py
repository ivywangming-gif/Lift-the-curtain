"""Timestamped actual evidence snapshot, without starting Kit or fitting models."""
from collections import Counter
from pathlib import Path
import argparse,json,subprocess
from run_sim5090_core_v4_experiment_a import A,BASE,ROOT,REV,queue,read,write,sha
from report_sim5090_experiment_a import report,R
from run_sim5090_core_v4_online import training_identity


def main(service='sim5090-experiment-a-roll-r5-localfix.service'):
    rows=report();cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
    actual=[r for r in rows if r['comparison_eligible']and r['actual_native_launched']]
    complete=[r for r in actual if r['status']!='RUNNING']
    refs=read(A/'REFERENCE_EVIDENCE.json')['references']
    cat={i['id']:i for i in read(A/'CATALOG.json')['jobs']}
    valid=[r for r in refs if cat[r['id']]['protocol_revision']==REV and r['label']>=0]
    support={label:len({cat[r['id']]['physical_config_id']for r in valid if r['label']==code})for label,code in [('P',1),('B',0)]}
    _,manifest_path,results_path,manifest,fits=training_identity()
    code=[p for p in(ROOT/'scripts/round4070_g').glob('*experiment_a*.py')]
    code +=[ROOT/'scripts/round4070_g'/s for s in ('sim5090_core_probe.py','sim5090_core_v4_dataset.py','sim5090_core_v4_online.py','run_sim5090_core_v4_online.py','render_sim5090_falcon_skills.py','sim5090_passage_video_overlay.py','sim5090_standing_probe.py','sim5090_expa_robust_plane.py','audit_sim5090_expa_face_proximity.py')]
    stamp=queue.now()
    status=subprocess.check_output(['systemctl','--user','show',service,'--property=ActiveState,SubState,MainPID'],text=True)
    videos=read(R/'VIDEO_INDEX.json')if(R/'VIDEO_INDEX.json').exists()else dict(videos=[])
    snapshot=dict(schema='EXPERIMENT_A_ACTUAL_STAGE_SNAPSHOT_V1',utc=stamp,protocol=REV,
        base_plan_sha256=sha(A/'PLAN.json'),current_revision_record_sha256=sha(A/'EXECUTION_REVISION_R5.json'),
        current_protocol_native_launched=len(actual),current_protocol_finished=len(complete),
        current_protocol_physics_stepping_runs=sum(r.get('native_steps',0)>0 for r in actual),
        current_protocol_online_decisions=sum(bool(r.get('decision'))for r in complete if r['role']=='online'),
        independent_reference_support=support,queue={k:cp.get(k)for k in('status','current_job','worker_pid','native_physics_steps','native_invocations_used','runner_pid')},
        service=dict(name=service,actual_show=status),resources=queue.resources(),
        source_sha256={str(p.relative_to(ROOT)):sha(p)for p in sorted(set(code))},
        aggregates_sha256={s:sha(R/s)for s in('ONLINE_TRIALS.csv','SCENE_COVERAGE.csv','METHOD_METRICS.csv')},
        frozen_development_models=dict(manifest=str(manifest_path),manifest_sha256=sha(manifest_path),
            results_sha256=sha(results_path),fits=len(fits['selected']),training_performed_for_experiment_a=False,
            protocol_transfer_only=True),videos=videos['videos'],budget_ledger_snapshot_sha256=sha(BASE/'budget_ledger.json'),
        A2_early_pass_calibrated=False,R3_value_online_ready=False,formal_ranking_supported=False,
        test_confirmation_used_for_selection=False,research_complete=False)
    snapshots=R/'snapshots';snapshots.mkdir(exist_ok=True)
    frozen=snapshots/('stage_'+stamp.replace(':','').replace('+','_')+'.json');write(frozen,snapshot)
    write(R/'LATEST_STAGE_SNAPSHOT.json',dict(path=str(frozen),sha256=sha(frozen),utc=stamp))
    lines=['# Experiment A 实际阶段报告', '',f'快照时间：{stamp}。协议：`{REV}`。这是开发阶段状态，Experiment A 尚未完成。', '',
        f'当前新版已启动 {len(actual)} 条 Native 物理任务，其中 {len(complete)} 条已结束；有物理步记录 {snapshot["current_protocol_physics_stepping_runs"]} 条。旧版初始化/视觉/程序故障另行保留，未合并为新版成功。',
        f'独立有效参考：P={support["P"]} 个物理配置，B={support["B"]} 个物理配置。不同方法、不同初始化及匹配墙距不冒充独立外层家族。', '',
        '|场景|方法|独立标签|实际决定|探测起算决定时间(s)|执行状态|', '|---|---|---|---|---:|---|']
    for r in complete:
        if r['role']!='online':continue
        dt=r.get('decision_time_s');dt=''if dt is None else f'{dt:.3f}'
        lines.append(f'|{r["scene_family"]}|{r["method"]}|{r["label"]}|{r.get("decision")or"无终局决定"}|{dt}|{r.get("execution_status")or r["status"]}|')
    lines += ['', '普通帘及重帘的 P 参考要求：原帘宽内全身通过、实际脱离布料、目标到达；在线 P 的动作由算法输出驱动。B 参考要求独立通道覆盖、有效物理交互、无技术/保护失败及有效回位；不能从模型 BLOCKED 输出反推 B。', '',
        '初始裸墙参考的实际回位误差约 7.5/4.7cm，身体 XY 范围约 12.3/17.6cm，未通过原验收。初始 2/4/6cm 全预算参考触发 OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN，原记录保留 U，没有删除保护或用模型输出替代真值。后续独立参考如成立，只绑定相同物理配置，不改写原始失败状态。', '',
        'PVC 和网状初始参考已实际启动，但近场 RGB-D 平面拟合失败。缺少平面属于该场景的前置条件失败，尚未启动的相同依赖任务保留 ID 并记为 CANCELLED_BEFORE_NATIVE；不计为 Native 实验，不再阻止其他材料。零物理步、导入和资源故障仍保留全局熔断。', '',
        '针对负例参考，追加统一模型无关的 1s 前伸上界接触验证，保留原 HOLD、完整撤回和所有物理保护；同时包含无墙对照和裸墙/2/4/6cm。短参考历史不混入共同全预算训练队列，正式在线方法仍克隆原完整预算。是否获得 B 由独立几何、真实交互和有效回位审核决定，不由任务名称或已训练模型决定。', '',
        '独立参考审计新增 EXPA_CLOTH_FACE_PROXIMITY_V1：原粗网格节点近手判据会漏掉三角面内的近邻点。新版使用同一物理步的真实三角面可行点到原生手部局部 AABB 的欧氏距离，仍为原 5mm 上限；安静基线、至少1cm形变、原始回位和通道覆盖检查全部保留。4/6cm 的有界独立参考通过；原节点版 U 证据已经归档。它是保守手部包络的布料交互代理，不能宣称原生接触回调或直接手墙接触，也不能单独证明6cm墙约束已可观测。两个墙距仍属于同一个外层物理家族。', '',
        'PVC/网状背景与地面混入掩码的问题采用独立版本的机载深度共识拟合修正，只使用 RGB-D 和合法 FK；六个保存帧的原拟合0/6、新拟合6/6只是离线先验检查。新 Native 任务以 rgbd_consensus_v1 单独登记，是否有效以原始物理结果为准。S9 原生 USD 有动态0.2kg滑块、Y轴±0.3m行程及真实布料连接，但未显式设置非零摩擦或驱动阻尼；目前只覆盖惯性滑轨代理，尚不能代表经阻力标定的真实滑轨。', '',
        '新网状独立参考已实际完成全身通过、脱离及目标到达，建立 P。PVC 独立参考已越过条片并向目标前进，但35s通行路段预算耗尽时合法里程计距目标仍约0.49m，因此保持U。另一次PVC在线运行在接触前对齐超时，没有终局判断。两种失败分开保存，不将参考动作完成或局部通过冒充完整P。仅针对前者登记一个新ID，将通行路段上界由35s改为50s；原任务默认35s、探测预算、速度和全部保护保持不变。它不修复对齐超时，也不会重复该失败在线任务。', '',
        '初始化共同问题已通过新受控起点、真实局部 RGB-D 平面及合法里程计对齐修复。旧缺失宽度的视频格式错误已修复；失败渲染和首个编码片段保留。控制器、FALCON 和运动保护上限没有为获得成功而放宽。', '',
        '共同历史已实际读取冻结模型逐前缀评价；使用原 Train 归一化。可加入独立B标签成立且完整撤回的在线历史，但明确标注其长度由当时R2停止策略决定：所有模型共享同一真实截断前缀，不补造全预算历史，不进入新训练cohort。模型跨协议迁移结果只作开发诊断。若 P/B、独立 Train/Validation 家族不足，不启动该协议的正式排名；没有以新训练次数代替机制证据。R2-P/R2 原保存训练有联合分类与动作响应损失，当前没有把离线前缀评价说成重新训练。', '',
        '滚动依赖：完成九家族初始面板；独立有界参考验证；精确匹配配置上的完整方法面板；Train 无接触响应对照及独立外层物理家族。有 P 参考时先比较错误拒绝及实际 P 执行，B 缺失不阻止这一独立任务；只有独立 Train/Validation 双类支持满足条件才启动五初始化探索性联合训练。Calibration、双向早停、R3 价值训练及共同独立 Test/Confirmation 尚未完成，不宣称风险保证或最佳方法。', '',
        '视频（真实同一步机器人及布料状态重渲染，无新物理、无补帧，保存的在线因果预测；事后标签仅在结果卡显示）：']
    for v in videos['videos']:lines.append(f'- [{Path(v["path"]).name}]({v["path"]})；SHA256 `{v["sha256"]}`。')
    lines += ['', '视频索引：[VIDEO_INDEX.md](VIDEO_INDEX.md)。真实逐任务表：[ONLINE_TRIALS.csv](ONLINE_TRIALS.csv)。九场景：[SCENE_COVERAGE.csv](SCENE_COVERAGE.csv)。原56场景状态：[SCENE56_EXPERIMENT_A_STATUS.csv](SCENE56_EXPERIMENT_A_STATUS.csv)。曲线：[FIGURES/](FIGURES/)。', '',
        f'当前实际服务 `{service}`：', '```text',status.strip(),'```',f'当前 worker 任务：`{cp.get("current_job")}`；已记录物理步：{cp.get("native_physics_steps")}。', '',
        '查询与续跑（仍在运行时不重复启动）：', '```bash',f'systemctl --user status {service}',f'journalctl --user -u {service} -n 60 --no-pager',
        '# 服务已结束且共同技术故障已处置时，以下入口跳过所有已处置任务；不重写旧试验',
        'cd /home/ivy/curtein/round4070-g-5090',
        'systemd-run --user --collect --unit=sim5090-experiment-a-next --property=WorkingDirectory=/home/ivy/curtein/round4070-g-5090 /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/supervise_sim5090_experiment_a.py','```', '',
        f'本次快照源哈希与资源证据：[快照]({frozen.relative_to(R)})。原始 trial、模型、暂停证据及账本保留。本地 scoped commit，不 push。']
    (R/'EXPERIMENT_A_STAGE_RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(R/'EXPERIMENT_A_STAGE_RESULTS_ZH.md'),snapshot=str(frozen),support=support,queue=cp['status'],current_job=cp.get('current_job'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--service',default='sim5090-experiment-a-roll-r5-localfix.service')
    main(parser.parse_args().service)
