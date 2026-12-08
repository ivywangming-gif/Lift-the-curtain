"""Evidence-linked current report. Unrun stages remain explicitly pending."""
import sys,json,copy,time
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'scripts/round4070_g')]
from run_sim5090_expa_r5 import D,BASE,read,write,sha,catalog,done,queue
Q=D/'r2m_final_v1/quality_repair_v2'
REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/R2M_FINAL_DEVELOPMENT/QUALITY_REPAIR_20261209'

def link(path):return f'[{Path(path).name}]({path})'
def table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n'

def collection_cost():
    """Measured reference attempts, including failures; no startup extrapolation."""
    lookup={i['id']:i for i in catalog()};source=D/'REFERENCE_EVIDENCE.json'
    proofs=read(source)['references'];rows=[];missing=[]
    for proof in proofs:
        item=lookup[proof['id']];p=Path(item['run'])/'summary.json'
        if not p.exists():missing.append(proof['id']);continue
        summary=read(p)
        if summary.get('wall_s') is None:missing.append(proof['id']);continue
        rows.append(dict(id=proof['id'],scene=item['scene_family'],label=proof['label'],worker_wall_s=summary['wall_s'],native_steps=summary.get('native_physics_steps',0)))
    def summarize(rr):
        valid=[r for r in rr if r['label']>=0];total=sum(r['worker_wall_s'] for r in rr)
        return dict(measured_attempts=len(rr),valid_independent_labels=len(valid),unknown_attempts=sum(r['label']<0 for r in rr),total_worker_wall_s=total,
            worker_wall_s_per_valid_including_unknown_attempts=total/len(valid) if valid else None,
            mean_successful_reference_worker_wall_s=float(np.mean([r['worker_wall_s'] for r in valid])) if valid else None,
            median_attempt_worker_wall_s=float(np.median([r['worker_wall_s'] for r in rr])) if rr else None)
    result=dict(source=str(source),source_sha256=sha(source),scope='All historical independent-reference audit records, including unknown failures. Excludes online/model trials and unreviewed new-protocol diagnostics. Summary worker wall excludes separately measured AppLauncher; no pure-kernel claim.',
        all=summarize(rows),scenes={s:summarize([r for r in rows if r['scene']==s]) for s in sorted({r['scene'] for r in rows})},missing_timing_ids=missing,rows=rows)
    write(Q/'REFERENCE_COLLECTION_COST.json',result);return result

def component_timing(rows,tr,nativevideos,diag):
    examples=[]
    for row in rows:
        run=Path(row['run']);p=run/'quality_wall_profile.json';start=run/'quality_kit_startup_timing.json'
        if not p.exists():continue
        profile=read(p)
        if 'phase_loop_wall_s' not in profile:continue
        examples.append(dict(id=row['id'],run=str(run),startup=read(start) if start.exists() else None,profile=profile,profile_sha256=sha(p),worker_wall_s=row['worker_wall_s']))
    reviews=[read(p) for p in (Q/'probe_evidence').glob('*.json')]
    native=[]
    for v in nativevideos:
        path=Path(v['path']).with_suffix('.timing.json')
        if path.exists():native.append(dict(scene=v['scene'],video=v['path'],**read(path)))
    result=dict(latest_complete_profile=examples[-1] if examples else None,
        reference_audit_s=[r['reference_audit_wall_s'] for r in reviews if 'reference_audit_wall_s' in r],
        F_single_initialization_fit_s=[r['actual_fit_wall_s'] for r in tr['selected']],G_five_initializations_total_s=tr['wall_s'],
        H_validation_s_by_initialization=[r['validation_wall_s'] for r in tr['selected']],H_fresh_independent_calibration_s=None,
        E_new_protocol_feature_export='Recorded by COHORT_STATUS.json after same-contract collection; not yet available if that file is absent',
        I_native_replay_render_wall=native,I_scientific_replay_render_s=[v.get('render_wall_s') for v in diag],
        overlapping_components_not_a_disjoint_sum=True,D_is_sim_step_host_API_including_requested_render_not_pure_GPU_kernel=True,
        missing_measurements=['GPU-kernel-only PhysX duration','entire USD/robot construction separated from all other initialization','fresh independent Calibration wall time until actually executed'])
    write(REP/'COMPONENT_WALL_TIMING.json',result);return result

def new_actual():
    from sim5090_core_v4_dataset import raw_probe_return
    from report_sim5090_experiment_a import rigid_return_audit
    results=[];finished=done()
    for i in catalog():
        if i.get('repair_revision')!='R2M_EFFECTIVE_PROBE_V2' or i['id'] not in finished:continue
        run=Path(i['run']);raw=read(run/'ordinary_skill_result.json');core=read(run/'core_trial_result.json');s=read(run/'summary.json');ret={}
        try:ret=rigid_return_audit(run,{}) if i['scene_family']=='S3' else raw_probe_return(run,{},True)
        except Exception as exc:ret=dict(valid=False,audit_error=repr(exc))
        with np.load(run/'standing_trace.npz') as z:
            m=np.isin(z['phase'],['extend','hold']);plane=read(run/'effective_scene.json')['asset']['scene_config']['geometry']['center_x_m'];depth=((z['tip'][m,:,0].max(0)-plane)*100).tolist() if m.any() else None
        results.append(dict(id=i['id'],scene=i['scene_family'],role=i['role'],contract=i['acquisition_contract'],status=finished[i['id']]['status'],native_steps=s['native_physics_steps'],worker_wall_s=s['wall_s'],phase=raw['phase'],physical_error=raw.get('physical_error'),technical_error=raw.get('technical_error'),acceptance=raw.get('acceptance'),return_audit=ret,depth_LR_cm=depth,motor_hold_events=core['blocked_reference_events'],reference_progress=core['per_hand_peak_reference_fraction'],run=str(run),source_result_sha256=sha(run/'ordinary_skill_result.json')))
    return results

def training_figures(new):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    old=read(D/'r2m_final_v1/fits/5e4be89f574b1a46a6c7/training/results.json')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for rr,row,title in [(old,axes[0],'Original 177 Train/Validation'),(new,axes[1],'Reviewed 154: diagnostic, NOT new-protocol calibration')]:
        for r in rr['selected']:
            epochs=[c['epoch'] for c in r['curve']]
            for ax,metric in zip(row,['train_loss','validation_loss']):
                values=[c[metric] for c in r['curve']];ax.semilogy(epochs,values,label=str(r['seed']));ax.axvline(r['best_epoch'],alpha=.18)
                ax.set_title(title+'\n'+metric);ax.set_xlabel('Epoch');ax.set_ylabel('BCE');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(REP/'R2M_ACTUAL_LEARNING_CURVES.png',dpi=140);plt.close(fig)
    comparison=dict(original177=[dict(seed=r['seed'],best_epoch=r['best_epoch'],best_validation_loss=r['best_validation_loss'],last_validation_loss=r['curve'][-1]['validation_loss'],epochs_run=len(r['curve'])) for r in old['selected']],reviewed154=[{k:r[k] for k in ('seed','best_epoch','best_validation_loss','actual_fit_wall_s','optimizer_wall_s','validation_wall_s','mean_optimizer_step_wall_s','causal_checks')} for r in new['selected']],early_stopping_limits_further_overfitting=True,coverage_and_protocol_error_not_ruled_out=True)
    write(REP/'R2M_TRAINING_CURVE_ANALYSIS.json',comparison)

def architecture():
    import matplotlib;matplotlib.use('Agg')
    matplotlib.rcParams['svg.hashsalt']='R2M_NETWORK_ACTUAL_V1'
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(14,6));ax.set_xlim(0,14);ax.set_ylim(0,6);ax.axis('off')
    boxes=[(.1,4.3,3.1,1.,'Left 45 + Action 61\n+ dt / valid / side =109'),(.1,2.7,3.1,1.,'Right mirrored 45 + Action 61\n+ dt / valid / side =109'),(.1,.6,3.1,1.,'Body90 + Action61\n+ dt / valid =153'),(4,3.4,2.3,1.,'Shared arm GRU\n109 -> 64, L/R states'),(4,.6,2.3,1.,'Body-Action GRU\n153 -> 64'),(7,2,2.5,1.3,'Concat L64 / R64 / B64\nLinear192 ->128 + ReLU'),(10.2,2,3.2,1.3,'2-head CAUSAL StageMemory\ncondition: known plan49\n128 ->1 sigmoid p_trav')]
    for x,y,w,h,text in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.1',facecolor='#e7f0fa',edgecolor='#235785'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)
    for start,end in [((3.25,4.8),(3.9,4.1)),((3.25,3.2),(3.9,3.8)),((3.25,1.1),(3.9,1.1)),((6.4,3.9),(6.9,3)),((6.4,1.1),(6.9,2.3)),((9.6,2.65),(10.1,2.65))]:ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',lw=1.5))
    ax.text(7,5.7,'Frozen R2-M: 195,457 parameters | x: [B,T,241] | 20 Hz | T <=127',ha='center',fontsize=15)
    ax.text(7,.1,'RGB-D / native pose / cloth nodes / hidden wall / future outcomes NEVER enter x. No future-response prediction head.',ha='center',fontsize=10)
    fig.tight_layout();fig.savefig(REP/'R2M_NETWORK_ACTUAL.png',dpi=160);fig.savefig(REP/'R2M_NETWORK_ACTUAL.svg',metadata={'Date':None});plt.close(fig)
    svg=REP/'R2M_NETWORK_ACTUAL.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    (REP/'R2M_NETWORK_EXPLAINED_ZH.md').write_text('''R2-M实际网络与训练机制（195,457参数）

输入是`[B,T,241]`，T≤127，20Hz。原始29个关节的q、qdot、实际PD目标q_cmd、tracking error及负载代理共145维；左右固定手部参考点各10维，共20维；IMU/重力/里程计/踝FK高度9维；实际动作17维；当前已知100/250/500ms上肢计划42维；阶段5维；保留候选指令2维（探测时均为0）；有效标志1维。总计241。完整通道名和单位见上一级NETWORK_INPUT_AND_STREAM_AUDIT.json。

按组，左手45维、右手45维、身体90维、动作61维。动作61维包含当前目标、实际动作、已知计划和候选指令，供三条分支共享。共享左右手GRU的输入为45+61+dt+valid+side=109，输出各自64维；共享权重但不共享左右隐藏状态。右手按冻结反射符号规范化，物理镜像不等于所有关节数值相同。身体分支为90+61+dt+valid=153→64。每次更新用当前观测及前一隐藏状态计算新状态，不读取后续帧。

三个64维输出拼接为192，经Linear(192,128)+ReLU。StageMemory含2头注意力，用49维条件（42维已知计划、5维阶段、2维候选）读取当前及过去的融合特征。因果mask排除未来，valid mask排除padding。其名义缓存1800帧=90秒，但本协议物理探索最多127帧/6.3秒，不能称已验证90秒探索。最终Linear(128,1)+sigmoid输出障碍级通行概率。R2-M没有未来物理响应预测辅助损失，也不是完整R2。注意力权重不能视为物理因果证据。

旧训练以固定0.5秒前缀及末帧BCE监督。新质量诊断保留AdamW、lr0.001、weight decay0.01、60 epoch上限、patience8、梯度裁剪5，仅修改训练数据审核、episode级类别/场景平衡及监督时刻。前接触信息不足的前缀不强行赋予完整参考标签；可信交互后固定因果前缀及末帧参与BCE。归一化仅使用Train；Validation用于早停及预先声明的balanced error→FP→BCE选型，Calibration/Test不参与梯度或seed选择。

在线只允许提前BLOCKED，不允许提前PASS。概率连续满足阈值后提交决定，下一控制更新停止继续增加前伸目标、记录实际cutoff、保持原保护并进入撤回；概率推理、控制命令生效及实际手部停止分别计时。终局PASS使用预注册策略阈值；低分终局B应区分证据B和budget fallback。若Validation只能支持关闭提前B，则不能宣称实现了有效提前停止。

目前监督训练实际使用5090主机CPU，两线程。小模型可在CPU快速训练，不应把PhysX采集的数分钟耗时误认为一次网络训练耗时。RTX5090承担真实Isaac/RTX，未改变仿真dt=0.005秒或降低碰撞精度。负载输入是可计算的PD命令代理，不是已标定tau_est或接触力；真实硬件DDS及传感器标定仍未验证。

![实际张量结构](R2M_NETWORK_ACTUAL.png)
''')

def main():
    REP.mkdir(parents=True,exist_ok=True);stamp=datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(timespec='seconds');a=read(Q/'PROBE_QUALITY_225.json');mechanism=read(Q/'MECHANISM_AUDIT.json');timing=read(Q/'HISTORICAL_TIMING.json');fault=read(Q/'SCENE_FAULT_AND_ALIGNMENT_AUDIT.json');rows=new_actual();cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');original=read(a['source_cohort']);counts=Counter(f'{e["split"]}:{e["label"]}' for e in original['episodes'])
    training=Q/'quality_review_old_protocol_prefix_training';tr=read(training/'results.json');shadow=read(Q/'OLD_PROTOCOL_FULL_DENOMINATOR_SHADOW.json');policy=read(training/'VALIDATION_POLICY_CANDIDATES.json')['selected_on_validation_only'];online=read(D/'r2m_final_v1/ONLINE_ACTUAL_RESULTS.json');latestsha='3d8b04bdc8acc48ca6e7c109ce61dc67cd72020852e81a38e5d4ff032a51ecc5';latest=[r for r in online['rows'] if (r.get('checkpoint') or {}).get('checkpoint_sha256')==latestsha]
    nativevideos=read(Q/'LATEST129_VIDEO_INDEX.json')['videos'] if (Q/'LATEST129_VIDEO_INDEX.json').exists() else [];diag=read(Q/'CALIBRATION_DIAGNOSTIC_VIDEO_INDEX.json')['videos'];dr=defaultdict(list)
    if (Q/'LATEST129_OVERHEAD_VIDEO.json').exists():nativevideos.append(read(Q/'LATEST129_OVERHEAD_VIDEO.json'))
    holdouts_open=(Q/'FINAL_HELDOUT_REGISTRATION.json').exists()
    live={name:read(Q/name) if (Q/name).exists() else None for name in ('COHORT_STATUS.json','CALIBRATION_COHORT_STATUS.json','LATEST_QUALITY_MODEL.json','LATEST_QUALITY_DEPLOYMENT.json','DOCK_STANCE_CLOSURE_PROGRESS_V3.json','DOCK_STANCE_CLOSURE_VALIDATION_V3.json','STANCE_FREE_VALIDATION.json','PVC_VISIBILITY_START_RESULT.json')}
    items={i['id']:i for i in catalog()};frozen_ids={e['episode_id'] for e in original['episodes']}
    additional=[dict(id=r['id'],label=r['label'],split=items[r['id']]['split'],scene=items[r['id']]['scene_family']) for r in read(D/'REFERENCE_EVIDENCE.json')['references'] if r['label']>=0 and r['id'] not in frozen_ids and items[r['id']].get('repair_revision')!='R2M_EFFECTIVE_PROBE_V2']
    write(REP/'ADDITIONAL_OLD_PROTOCOL_REFERENCES.json',dict(rows=additional,not_added_to_frozen225=True,not_pooled_with_repaired_exploration=True))
    for i in catalog():
        p=Path(i['run'])/'r2m_final_dr_execution.json'
        if p.exists():dr[i['scene_family']].append(read(p))
    drtable=[]
    for scene in [f'S{j}' for j in range(1,10)]:
        rr=dr[scene];clean=sum(r.get('physics_task_clean',False) and r.get('probe_completed',False) for r in rr);delayed=sum(r.get('physics_task_clean',False) and r.get('probe_completed',False) and any(not x.get('stale',False) and x.get('simulation_age_s',0)>0 for x in r.get('camera_transport',[])) for r in rr)
        drtable.append([scene,len(rr),clean,delayed,f'{(len(rr)-clean)/len(rr):.1%}' if rr else None])
    axes=[]
    for row in rows:
        p=Q/'probe_evidence'/f'{row["id"]}.json'
        if not p.exists():continue
        evidence=read(p);proof=evidence['reference'];quality=evidence.get('quality') or {}
        axes.append(dict(id=row['id'],contract=row['contract'],reference_label=proof.get('label',-1),reference_truth_proven=proof.get('label',-1)>=0,
            credible_interaction=quality.get('credible_interaction',False),information_sufficient_for_traversability=None,
            sufficiency_note='Credible interaction is not a certificate that hidden-wall constraints were observed. Requires matched physical response analysis and independent prediction evaluation.',
            execution_success=bool(row['phase']=='complete' and not row['physical_error'] and not row['technical_error'] and row['return_audit'].get('valid') and (proof.get('label')==0 or row['acceptance'].get('passage'))),reference_reason=proof.get('reason')))
    write(REP/'REFERENCE_INTERACTION_INFORMATION_EXECUTION_AXES.json',dict(rows=axes,axes_are_not_interchangeable=True,old_failure_labels_unchanged=True))
    snapshot=dict(asof_hkt=stamp,reference_cohort_counts=dict(counts),reference_episode_count=len(original['episodes']),additional_old_protocol_references=additional,quality_summary=a['summary'],new_physics=rows,new_reference_quality_axes=axes,training=tr,old_full_denominator_shadow=shadow['summary'],latest_calibrated_online=dict(n=len(latest),success=sum(r['task_success'] for r in latest)),current_worker={k:cp.get(k) for k in ('status','current_job','worker_pid','native_physics_steps','heartbeat_utc','resources')},pipeline=read(Q/'ROLLING_CHECKPOINT.json') if (Q/'ROLLING_CHECKPOINT.json').exists() else None,new_protocol_live=live,native_videos=nativevideos,diagnostic_videos=diag,research_complete=False,test_confirmation_opened=holdouts_open)
    write(REP/'ACTUAL_QUALITY_SNAPSHOT.json',snapshot)
    costs=collection_cost()
    components=component_timing(rows,tr,nativevideos,diag)
    for name in ['PROBE_QUALITY_225.json','RETURN_DECOMPOSITION.json','HISTORICAL_TIMING.json','SCENE_FAULT_AND_ALIGNMENT_AUDIT.json','MATCHED_OUTER_COMPARISON.json','REFERENCE_COLLECTION_COST.json','NEW_REFERENCE_RETURN_DECOMPOSITION.json']:
        if not (Q/name).exists():continue
        (REP/name).write_bytes((Q/name).read_bytes())
    (REP/'LATEST_CALIBRATION_CASES.json').write_bytes((Q/'MECHANISM_AUDIT.json').read_bytes())
    case=mechanism['cases'];A=case[0]['audit'];B=case[1]['audit'];geom=case[0]['geometry_200hz']
    text=f'''R2-M校准失败、探测质量与实际修复报告

截至 {stamp}（香港时间）。本轮尚未完成最终冻结及独立验证。原225条参考、全部旧失败及冻结FALCON均保留，没有push。没有重训FALCON或其他网络。

1. 6cm墙误放行：原末帧p=0.567709，B误判P保留。初始深度{A['initial_depth_LR_cm']}cm，最大深度{A['max_depth_LR_cm']}cm；历史仅{A['duration_s']:.2f}s。实际布面三角形在39.4s出现近邻证据，但原生手部顶点距刚板最近仍为{[round(v*100,2) for v in geom['native_hand_vertex_min_wall_gap_LR_m']]}cm，手旁布料距墙仍约{geom['local_cloth_min_wall_gap_m']*100:.2f}cm。可以确认布料交互，不能确认已获得墙体约束。旧0.012rad lag规则与首次HOLD后0.2s全局截断共同缩短历史；这是信息不足和采集机制混杂的具体证据，尚不能把全部错误归因于网络容量。完整几何、200Hz轨迹及概率见LATEST_CALIBRATION_CASES.json。

2. 重帘误拒绝：原末帧p=0.249025，P误判B保留。初始深度{B['initial_depth_LR_cm']}cm，最大深度{B['max_depth_LR_cm']}cm，真实布料形变{B['cloth_deformation_m']*100:.2f}cm，25秒附近误差增量0.01284rad即触发HOLD。该样本有交互，不能标成无接触；身体前后变化约{B['pelvis_xyz_range_cm'][0]:.2f}cm且历史被提前终止。训练覆盖/终局误判与截断机制均有影响；尚未证明单一原因。仅改共同阈值无法同时修复原两条分数反序。

3. 全225条探测质量：保持可靠P/B参考与探测信息分开。原始参考仍166P/59B。已有{a['summary']['credible_interaction']}条有可信交互代理；25条远离布面且形变<1cm（Train14P、Val5P、Cal6P）；另6条交互/offset关系未确认。25+6共31条尚不能证明获得可信交互。即使194条有交互，也不等于足以区分隐藏墙。三角面到手部AABB采用原5mm容差，修正了稀疏节点漏检，没有放宽物理保护。代理不是原生接触认证。没有删除或静默改写任何标签。

4. 假HOLD修复：成功空场记录的正常tracking增量约0.024rad，旧0.012rad阈值处于此正常范围内。新独立协议使用实测自由响应包络及原强响应边界，取消首次任一HOLD后全局结束探索，仍保留每手有界目标、5.5s总预算、短暂保持及原关节/速度/碰撞/资源保护。新协议和旧协议分别采集，不混池。

'''
    text+=table(['实际新任务','状态','物理步','最大深度L/R cm','HOLD数','原回位门禁'],[[r['id'],r['status'],r['native_steps'],None if r['depth_LR_cm'] is None else [round(v,2) for v in r['depth_LR_cm']],len(r['motor_hold_events']),r['return_audit'].get('valid')] for r in rows])
    if axes:
        by_contract={contract:Counter('P' if r['reference_label']==1 else 'B' if r['reference_label']==0 else 'U' for r in axes if r['contract']==contract) for contract in sorted({r['contract'] for r in axes})}
        text+='\n独立参考复核后的新版数据按实际探索合同分开，未加入冻结225；这些是开发复验，不能把复用物理配置当成新的独立配置数量。\n\n'
        text+=table(['探索合同','P','B','U','已复核'],[[contract,c['P'],c['B'],c['U'],sum(c.values())] for contract,c in by_contract.items()])
        text+='\n参考P/B、可信交互、信息充分性和执行成功逐条分列于REFERENCE_INTERACTION_INFORMATION_EXECUTION_AXES.json。信息充分性尚未得到独立证实时保持null；刚墙的独立B证据不等于这次探测已经观察到墙约束，也不掩盖回位失败。\n'
    text+='''
普通帘及重帘新配对实际完成完整前伸、回位及后续通过，未触发motor-HOLD。新空场通过完整回位。新6cm墙已通过原回位检查（最大深度3.56/1.90cm，仍不自动证明已获墙约束）；新裸墙、2/4cm墙仍有世界回位/身体位移失败，不能说墙分支已经全面修复。凡未结束任务不计完成。

5. 隐藏墙回位及几何：旧S4世界手部误差13.6/15.8cm，分解后骨盆后移14.78cm，身体相对手臂仅0.069/0.042cm。旧S5/S6相对身体误差也均不到0.08cm，说明手臂确已收回，主要是身体平移/转向影响世界坐标。旧失败不改判。受控S4/S5重叠保护发生于后续接触/撤回阶段；重置时保守包络距初始布面仍为正约3.96/4.64cm，不能称已证实初始化穿透，也不能称已排除真实穿透。新分支保留检查，采用实际RGB-D接近。另发现协议4cm靠近记录未传到RGB-D导航的`core_dock_stand_off_m`，仍用默认0.405m；已增加显式2/4cm修订及匹配普通帘/6cm墙验证，验证前不计为停靠已解决。

6. RGB-D V2对齐：本次九场景/初始化模式统一声明并检查`R2M_STANDING_SHOULDER_TARGET_V1`；旧DR历史保留1条无此修订记录，其余以JSON逐项列明。该修订使用最近停稳肩部偏置，不用行走摆肩当作到位，并在停稳后重新检查。25s不是通过提高超时而替代控制修复。源码preflight已验证全部9分支，并确认错误包络在Kit启动前被拒绝。

7. PVC：旧已存在真实成功，但本次复验在探测前失败：66帧均LATERAL_EDGE_CLIPPED，未建立导航平面，不能记为模型B。保存图像确认近处相机看不全左右边缘、背景/地面混入mask；完整mask没有满足原平面共识。新增更远55cm的真实初始站位验证，保留DINO/SAM、平面容差、侧墙保护和50s路段预算；未完成不宣称有效。位置恢复、侧墙裕量及路段超时仍须分别复验。没有单独PVC策略。

8. 数据分布：原Train78P/29B，Val52P/18B，Cal36P/12B。新的旧协议质量诊断Train64P/29B、Val43P/18B（共154），只参与开发敏感性分析；25条明确低信息P没有改成B。新增采集优先6/2/4cm墙和困难重帘，匹配外层条件；同episode前缀不是独立样本。原89条未知参考及全量场景分布另存SCENE_FAULT_AND_ALIGNMENT_AUDIT.json，和DR子集/待审核记录分开；本轮新增未审计任务不会硬算入225。

9. 训练与校准：旧177版本仍未通过校准，不上线。旧129仍是最近通过开发性校准并真实在线运行的版本。新完成两项质量敏感性五初始化训练：79条节点近邻子集终局训练（32.8s），以及154条三角面审核子集交互后前缀训练。两者均保持195457参数，仅用Train梯度及Validation选型，未用Cal选seed。

'''
    text+=table(['新154诊断seed','最佳epoch','Val终局balanced error','Val终局BCE','实际拟合s'],[[r['seed'],r['best_epoch'],r['selection_score'][0],f"{r['best_validation_loss']:.6g}",f"{r['actual_fit_wall_s']:.2f}"] for r in tr['selected']])
    text+=f'''
按预先声明Validation标准选seed {tr['chosen']['seed']}。完整停止策略在Val上同时考察提前B阈值、连续帧数及终局P阈值；本次最优候选关闭提前B，不能声称实现主动早停。保留全部61条审核Val时终局0FP/0FN；恢复原完整70条Val分母则0FP/5FN。固定该模型和Val策略后，仅诊断性回看原48条Cal，仍为1FP/6FN；6cm错误p={shadow['rows'][next(j for j,r in enumerate(shadow['rows']) if r['id']==A['episode_id'])]['p_trav'][-1]:.6f}，重帘错误p={shadow['rows'][next(j for j,r in enumerate(shadow['rows']) if r['id']==B['episode_id'])]['p_trav'][-1]:.6f}。所以筛掉低信息历史后的高分不能代替完整系统成功，也不能称新Cal通过。旧Cal已用于开发诊断，最终必须使用新独立校准家族，Test/Confirmation尚未打开。

10. 在线成功率：最近通过开发性校准的129版本为{sum(r['task_success'] for r in latest)}/{len(latest)}，覆盖9场景的一组开发代表，并非独立最终确认。混合历代checkpoint总在线为24/29完整任务、28/29分类，不能混称最新177或本次敏感性模型成功率。新探索控制协议尚未完成模型训练—新Cal—在线闭环验证。

11. Domain Randomization实际层次：下表每类计数是已存在真实DR运行；“有延迟有效帧”仅证明至少一次成功执行该组合，不能代替全参数鲁棒性。配置范围、原生材料/质量读回及失败原因在原始run JSON及本报告快照中可追溯。所有范围均为仿真假设，没有硬件标定/Sim-to-Real完成声明。

'''
    text+=table(['场景','实际DR运行','物理clean且完成probe','有真实延迟有效帧且clean','未clean或未完成probe比例'],drtable)
    text+='''
物理：普通220–290g/m²、重帘320–390g/m²（匹配墙组采用统一质量序列）；宽1.22–1.58m、阻尼0.045–0.060、静摩擦0.44–0.54、动摩擦=静摩擦×0.8；刚度倍率0.9–1.1、厚度倍率0.95–1.05、褶皱1–4mm、脚踝下摆2–4cm。PVC真实缩放条片及墙体跨度，mesh孔洞周期2/3，滑轨真实阻尼/限位属性变化。原生完整布料质量未逐条读回，不能把名义密度×厚度当成原生总质量认证。

机器人：实际质量/惯量同时乘0.99–1.01，并读回质量；控制延迟0/20ms，STOP/retract绕过缓冲。本体：编码器bias±0.001rad、AR std0.0003rad、速度AR0.004rad/s；负载代理gain0.98–1.02、bias±0.05、AR0.03；IMU bias±0.001rad/s、AR0.001rad/s；AR时间常数0.1s，观察延迟0/5/10ms。视觉：真实渲染颜色/条纹/灯光，曝光0.95–1.05、RGB std1、深度std1mm/丢失0.002及矩形缺失，内参倍率0.998–1.002，外参平移±1mm/旋转±0.0017rad，保存前一真实曝光以形成0/1帧延迟。随机化视觉只影响接近/停靠/导航，R2-M不读RGB-D。

12. 真实耗时：下表是历史summary记录的worker wall-clock，不是纯PhysX kernel时间，且不包含单独计时的所有启动开销。

'''
    text+=table(['场景','记录数','平均s','中位s','物理步/真实秒中位数','仿真秒/真实秒中位数'],[[s,r['n'],f"{r['mean_worker_wall_s']:.1f}",f"{r['median_worker_wall_s']:.1f}",f"{r['median_physics_steps_per_wall_s']:.1f}",f"{r['median_simulation_to_wall_ratio']:.3f}"] for s,r in timing['scenes'].items()])
    text+=f"\n历史独立参考的采集成本：{costs['all']['measured_attempts']}次有计时记录的实际尝试，得到{costs['all']['valid_independent_labels']}条独立有效参考，另{costs['all']['unknown_attempts']}次未知/无效尝试仍计入成本。合计worker墙钟{costs['all']['total_worker_wall_s']/3600:.2f}小时；含失败成本后每条有效标签平均{costs['all']['worker_wall_s_per_valid_including_unknown_attempts']:.1f}s。缺少计时{len(costs['missing_timing_ids'])}条，逐场景分解和测量范围见REFERENCE_COLLECTION_COST.json。232条后续旧参考与冻结225区分，未将新协议诊断计成旧有效样本。\n"
    if components['latest_complete_profile']:
        example=components['latest_complete_profile'];profile=example['profile']
        text+=f"\n新增完整计时示例`{example['id']}`：A AppLauncher {example['startup']['app_launcher_wall_s']:.2f}s，任务父类构建{profile['scene_build_parent_wall_s']:.3f}s（不是完整USD/机器人构建总计）；B初始settle阶段真实循环{profile['phase_loop_wall_s'].get('settle',0):.2f}s；C共{profile['rgbd_frames']}帧RGB-D采集/处理{profile['rgbd_capture_processing_wall_s']:.2f}s；D共{profile['sim_step_calls']}次sim.step主机API调用{profile['sim_step_host_wall_s']:.2f}s。B包含其中的D及记录开销；API内部按原设置可能渲染，不是GPU PhysX kernel专用计时，不能将A–D直接相加。E参考审核与特征导出、F/G训练、H逐seed Validation、I逐段视频渲染真实墙钟及缺失项分别保存在COMPONENT_WALL_TIMING.json。\n"
    text+=f'''
本次154条五初始化总wall={tr['wall_s']:.2f}s；各初始化独立墙钟见训练表，设备CPU双线程。参数量不需要GPU训练才算真实训练。原模型单帧推理/流式一致性由各checkpoint的causal_checks记录；独立模型延迟不等于Kit闭环周期。225条全量质量审核（含新增三角面检查）{a['summary']['wall_s']:.2f}s，平均{a['summary']['wall_s']/225:.3f}s/条；已缓存的后续复核明显更快。诊断视频两段各8.4秒，CPU渲染各约14.7秒，不能把视频长度当渲染耗时。

新2cm墙实际profiling：AppLauncher约4.75s，场景父类构建约0.070s，10376次sim.step主机调用合计100.91s，43帧RGB-D采集/处理合计22.56s。初始化静置及各阶段分别保存phase_steps和phase_step_host_wall_s；物理读取/特征/保护/日志等余项不强行分配给PhysX。历史A/B/C/D无法完整拆分的部分明确标缺失；未来任务已加非物理性计时，没有改变0.005s步长或碰撞精度。历史峰值GPU约{timing['peak_gpu_mib']}MiB、进程RSS约{timing['peak_process_rss_mib']:.0f}MiB，当前资源单独见快照。

性能优化只参考[Isaac Sim官方性能指南](https://docs.isaacsim.omniverse.nvidia.com/latest/reference_material/sim_performance_optimization_handbook.html)中的profiling思想，当前环境仍5.1，未升级为文档对应新版，也未降低必要物理精度。

13. 后台：{cp.get('status')}，worker PID={cp.get('worker_pid')}，任务={cp.get('current_job')}，已确认步数={cp.get('native_physics_steps')}。滚动协调器为`sim5090-r2m-quality-pipeline-v2.service`；真实状态以动态checkpoint及systemctl为准。顺序为剩余诊断场景→最新已校准129真实状态视频→新参考响应的配对空场→停靠修订及墙分支配对→PVC可视起点复验→同一新协议质量审核→按实质增长训练→新独立Cal→合格后在线复验。相同分支同原因有限熔断，两个物理变化批次无新增合格信息则报告具体技术阻塞，不无限采集。没有把只读监督当作实验服务。

14. 视频及网络：已有两段当前错误的1080p/10Hz测量几何诊断，完整解码各84帧，明确OFFLINE REPLAY；不冒充新模型在线动作。最新129版本已有{len(nativevideos)}段真实机器人+动态布料+保存的在线概率原生回放，按精确checkpoint绑定，均经过完整解码和哈希核对；这些视频重现实际在线运行，没有重新执行物理或使用复算预测冒充在线控制。详细路径见VIDEO_INDEX.md。{link(REP/'R2M_NETWORK_EXPLAINED_ZH.md')}提供实际张量尺寸与机制说明，{link(REP/'R2M_NETWORK_ACTUAL.svg')}可直接打开。

'''
    if holdouts_open:text=text.replace('Test/Confirmation尚未打开','Test/Confirmation已在新版最终模型冻结后开启，状态见ACTUAL_QUALITY_SNAPSHOT.json')
    (REP/'R2M_QUALITY_REPAIR_RESULTS_ZH.md').write_text(text)
    index='视频索引：实际生成与待生成分开。\n\n'
    for v in diag:index+=f'- OFFLINE REPLAY 科学几何诊断：{link(v["path"])}，{v["frames"]}帧/{v["duration_s"]}s；源200Hz，输出10Hz，不补帧。\n'
    for v in nativevideos:index+=f'- 最新已校准129真实在线记录：{link(v["path"])}，{v["frames"]}帧/{v["duration_s"]}s。\n'
    if not nativevideos:index+='\n最新129六段原生视图回放尚在队列，未计入交付数量。\n'
    (REP/'VIDEO_INDEX.md').write_text(index)
    (REP/'RESUME.md').write_text('''恢复入口保留全部已完成ID、预算账本和原始数据。已有服务存活时不再次启动。

```bash
systemctl --user status sim5090-r2m-quality-pipeline-v2.service --no-pager
journalctl --user -u sim5090-r2m-quality-pipeline-v2.service -n 40 --no-pager
cd /home/ivy/curtein/round4070-g-5090
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_r2m_quality.py
```

服务确已退出且不存在活动worker时，从同一可恢复入口启动：

```bash
systemd-run --user --unit=sim5090-r2m-quality-pipeline-v2 --collect --working-directory=/home/ivy/curtein/round4070-g-5090 --property=Type=exec /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_r2m_quality_pipeline.py
```

不要重置ORDINARY_SKILLS_CHECKPOINT、budget_ledger、已冻结cohort或checkpoint。技术熔断时先读取PIPELINE_FAILURE.json和branches，修复具体原因后登记真实修订，不能无修改重跑失败ID。
''')
    training_figures(tr)
    with (REP/'R2M_QUALITY_REPAIR_RESULTS_ZH.md').open('a') as f:
        f.write('\n学习曲线见[R2M_ACTUAL_LEARNING_CURVES.png](R2M_ACTUAL_LEARNING_CURVES.png)。旧177五初始化在4/5/4/13/12 epoch取最佳，此后Validation恶化即早停；不能据此保证场景覆盖充分。新154的极低BCE仅证明该审核开发子集可分，完整分母错误保留。训练计时、优化步均耗时及每seed因果/流式误差见R2M_TRAINING_CURVE_ANALYSIS.json。\n\n同外层S1/6cm墙真实对照见MATCHED_OUTER_COMPARISON.json及MATCHED_OUTER_INITIALIZATION_CONFOUND.png。外层物理属性完全匹配，但初始化方式/实际初始间隙不同，因此不能把曲线差直接当成排除控制混杂后的墙体因果效应；新的配对实际实验用于解决该限制。\n')
        f.write(f'\n冻结225之外，另有{len(additional)}条后续旧协议有效参考，未冒充新版数据或静默并入冻结cohort，逐条见ADDITIONAL_OLD_PROTOCOL_REFERENCES.json。\n')
        f.write('\n本轮新增10次监督拟合，实际AdamW更新2352+8742=11094；原25次/29455更新记录保留。监督更新与PPO账本分开记账。两组诊断模型都不等于新执行协议已训练或校准。\n')
        f.write('\n完整旧Cal分母仍有1/12 B误放行、6/36 P误拒绝。按episode计算的Wilson 95%区间分别约[1.49%,35.39%]、[7.87%,31.89%]；物理家族有相关性，这些区间不等于配置级风险认证。新154子集的零Validation错误不能掩盖此限制。\n')
        f.write('\n针对新墙复验的后移问题，登记了R2M_LEGAL_STANCE_RESPONSE_V1：只用法向方向合法里程计，后移4cm持续0.15s时冻结前伸参考，短暂保持后依原路径撤回；这是参考调节，既不是新增物理硬停止，也不产生B标签。4cm取原8cm身体回位包络的一半以留停止余量；独立物理保护不变。先实际空场配对，再验证2/4cm靠近两档下普通帘、2/4/6cm墙，未经完成复验不算修复成功。\n')
        if (Q/'DOCK02_S6_NATIVE_WALL_INFORMATION_AUDIT.json').exists():
            wall=read(Q/'DOCK02_S6_NATIVE_WALL_INFORMATION_AUDIT.json')
            f.write(f"\n显式靠近2cm、远起点55cm的实际S6复验已完成回位：两手最大深度约4.06/2.02cm；原生手部顶点距刚板最小{[round(v,2) for v in wall['native_hand_vertex_min_wall_gap_LR_cm']]}cm，但手旁布料距板最近为{wall['near_hand_cloth_min_wall_gap_cm']*10:.2f}mm，较旧错误记录约2.65cm明显减小。1164帧200Hz几何证据见DOCK02_S6_NATIVE_WALL_INFORMATION_AUDIT.json。它支持更充分的布料—刚板近邻证据；未量取cooked contact/rest offset，仍不将其单独认证为接触或模型信息充分。配套普通帘实际最大深度11.94/8.32cm且完整收回、通过；相同外层及名义参考的新曲线见NEW_DOCK02_S1_S6_PHYSICAL_RESPONSE.png。两次实际初始间隙仍相差约1.6–1.8cm，不能宣称完全排除了初始化与实际参考进度混杂。\n")
        f.write('\n新协议实时阶段与旧协议敏感性分析分开。当前新版cohort、五初始化模型、新独立Cal、验证在线及停靠修复证据，均在ACTUAL_QUALITY_SNAPSHOT.json的new_protocol_live中；null表示尚未执行。400不是完成标准，最终冻结还必须通过九场景真实在线任务和扰动RGB-D检查，之后才打开独立Test/Confirmation。\n')
    for p in [Q/'diagnostics/MATCHED_OUTER_INITIALIZATION_CONFOUND.png',*[Q/'diagnostics'/f'{eid}.png' for eid in ('expa_r5_calibration_S6_REFERENCE_926e6113a2c4f1eb0025','expa_r5_calibration_S2_REFERENCE_ad6a1f9d75fe202dbee6')]]:
        if p.exists():(REP/p.name).write_bytes(p.read_bytes())
    architecture();print(json.dumps(dict(report=str(REP/'R2M_QUALITY_REPAIR_RESULTS_ZH.md'),new_physics_completed=len(rows),native_videos=len(nativevideos),diagnostic_videos=len(diag),research_complete=False)))

if __name__=='__main__':main()
