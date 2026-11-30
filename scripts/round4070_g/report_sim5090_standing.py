"""Refresh actual standing experiment evidence; never launches physics/training."""
from datetime import datetime,timezone
from pathlib import Path
import csv
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from analyze_sim5090_standing import analyze,OUT

REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def report():
    state=read(OUT/'PROGRESS_CHECKPOINT.json');ledger=read(OUT/'budget_ledger.json')
    results=[];rows=[];hash_errors=[]
    for run in sorted((OUT/'queue').glob('standing_v*')):
        if not (run/'summary.json').exists() or not (run/'standing_trace.npz').exists():continue
        metrics=analyze(run);cfg=read(run/'run_config.json');s=read(run/'summary.json');result=read(run/'standing_result.json')
        visual=read(run/'standing_rgbd_result.json') if (run/'standing_rgbd_result.json').exists() else None
        error=result.get('physical_error') or (visual or {}).get('error')
        if '_E3_' in run.name and not (metrics.get('docking') or {}).get('light_touch_or_30mm_gap_demonstrated'):
            error=error or 'NEAR_HAND_DOCKING_NOT_DEMONSTRATED'
        complete=not error and (('complete' in np.load(run/'standing_trace.npz')['phase']) if cfg['standing_test'] in ('contact','dock') else s['native_physics_steps']>= (7600 if cfg['standing_test']=='reach' else 4800))
        measured='PHYSICAL_PROTECTION_STOP' if result.get('physical_error') else 'TECHNICAL_INCOMPLETE' if error or not complete else 'MOTION_PROGRAM_COMPLETE_NOT_STAGE_CERTIFICATION'
        raw=read(run/'proprio_200hz/index.json');raw_hashes=[]
        for c in raw['chunks']:
            actual=sha(c['path']);raw_hashes.append(dict(path=c['path'],sha256=actual))
            if actual!=c['sha256']:hash_errors.append(c['path'])
        entry=dict(id=run.name,actual_status=measured,physical_error=result.get('physical_error'),reason=error,configuration_sha256=sha(run/'run_config.json'),
            effective_scene_sha256=sha(run/'effective_scene.json'),native_usd_sha256=sha(run/'scene.usd'),
            metrics=metrics,summary_sha256=sha(run/'summary.json'),raw_chunks=raw_hashes,raw_index_sha256=sha(run/'proprio_200hz/index.json'),
            standing_result_sha256=sha(run/'standing_result.json'),isolated_contact=bool(cfg.get('standing_protocol') and read(cfg['standing_protocol']).get('isolated_stationary_contact')),
            resource_peak=s['resource_peak'])
        if (run/'cloth_states.npz').exists():
            z=np.load(run/'cloth_states.npz');trace=np.load(run/'standing_trace.npz');base=z['positions'][np.argmin(abs(z['time']-13))];active=z['time']>=14
            entry['cloth']=dict(source_sha256=sha(run/'cloth_states.npz'),samples=len(z['time']),recorded_hz=10,
                max_node_displacement_after_14_from_13_m=float(np.max(np.linalg.norm(z['positions'][active]-base,axis=-1))) if active.any() else None,
                warning='Node motion alone is not causal contact or passage evidence; inspect actual nearby hand/cloth states and guards.')
        results.append(entry)
        effective=read(run/'effective_scene.json');scene=(effective.get('asset') or {}).get('scene_id',cfg.get('foundation_contact'))
        geometry=((effective.get('asset') or {}).get('scene_config') or {}).get('geometry',{}).get('kind','empty')
        progress=metrics.get('probe_tip_world_progress_each_m',[None,None]);row=dict(id=run.name,test=cfg['standing_test'],scene=scene,contact_condition=cfg.get('foundation_contact'),geometry_kind=geometry,
            actual_status=measured,reason=error,native_steps=metrics['actual_steps'],height_command_m=cfg['height'],pelvis_actual_m=metrics['final_pelvis_mean_m'],
            knee_left_rad=metrics['knee_angle_mean_rad'][0],knee_right_rad=metrics['knee_angle_mean_rad'][1],tip_left_progress_m=progress[0],tip_right_progress_m=progress[1],
            pelvis_probe_dx_m=metrics.get('probe_pelvis_x_displacement_m'),pelvis_probe_dz_m=metrics.get('probe_pelvis_height_change_m'),
            visual_frames=(metrics.get('docking') or {}).get('frames',0),visual_error=(metrics.get('docking') or {}).get('error'),
            gpu_peak_mib=s['resource_peak']['gpu_mib'],rss_peak_mib=s['resource_peak']['rss_mib'])
        rows.append(row)
    initial=read(OUT/'continuation_v19_initial_state.json');dirty=initial['dirty_scene_sha256']
    dirty_errors=[p for p,h in dirty.items() if sha(ROOT/p)!=h]
    payload=dict(schema='SIM5090_STANDING_ACTUAL_EVIDENCE_V1',utc=datetime.now(timezone.utc).isoformat(),
        experiment_count=len(results),actual_physics_steps=sum(e['metrics']['actual_steps'] for e in results),
        raw_hash_errors=hash_errors,preexisting_scene_changes_unchanged=not dirty_errors,changed_protected_scene_paths=dirty_errors,
        original_actor_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),
        research_complete=False,stage1_complete=False,stage2_opening_training_started=False,new_PPO_updates=0,
        budget_latest=ledger['events'][-1],queue_status=state['status'],current_job=state.get('current_job'),remaining_jobs=state.get('remaining_jobs'),
        runs=results)
    write(REPORT/'STANDING_ACTUAL_RESULTS.json',payload)
    with (REPORT/'STANDING_ACTUAL_RUNS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for name,label in [('standing_v38_E1_height075','.75 command'),('standing_v38_E1_height077','.77 command'),('standing_v40_E1_height080_map','.80 mapping diagnostic')]:
        z=np.load(OUT/'queue'/name/'standing_trace.npz');axs[0,0].plot(z['time_s'],z['root'][:,2],label=label)
    axs[0,0].set(xlabel='Actual simulation time (s)',ylabel='Actual pelvis height (m)');axs[0,0].legend()
    z=np.load(OUT/'queue/standing_v43_E2_reserve_reach077/standing_trace.npz');t=z['time_s'];a=np.argmin(abs(t-14))
    for h,s in enumerate(['Left','Right']):axs[0,1].plot(t,100*(z['tip'][:,h,0]-z['tip'][a,h,0]),label=s+' fixed native point')
    axs[0,1].set(xlabel='Time (s)',ylabel='World-X progress from14s (cm)');axs[0,1].legend()
    axs[1,0].plot(t,100*(z['root'][:,0]-z['root'][a,0]),label='Pelvis X')
    axs[1,0].plot(t,100*(z['root'][:,2]-z['root'][a,2]),label='Pelvis Z')
    axs[1,0].set(xlabel='Time (s)',ylabel='Pelvis displacement (cm)');axs[1,0].legend()
    for h,s in enumerate(['Left','Right']):axs[1,1].plot(t,z['palm'][:,h,2],label=s+' actual palm Z')
    axs[1,1].set(xlabel='Time (s)',ylabel='World height (m)');axs[1,1].legend()
    for ax in axs.flat:ax.grid(alpha=.3)
    fig.suptitle('Original FALCON: actual command response and standing reach; no PPO')
    fig.savefig(REPORT/'STANDING_ACTUAL_TRAJECTORIES.png',dpi=160);plt.close(fig)
    contact_names=['standing_v53_E4_normal_response_stop','standing_v53_E4_rigid_response_stop','standing_v54_E4_left_fixed_response_stop']
    if all((OUT/'queue'/n/'summary.json').exists() for n in contact_names):
        from analyze_sim5090_foundation import load_raw
        from lift_curtain.control.falcon_contract import OFFICIAL_TO_ISAACLAB
        fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
        for col,(name,title) in enumerate(zip(contact_names,['Ordinary curtain','Fixed board','Left-fixed curtain'])):
            run=OUT/'queue'/name;z=np.load(run/'standing_trace.npz');raw=load_raw(run);t=z['time_s'];m=t>=13;order=np.array(OFFICIAL_TO_ISAACLAB)
            error=np.sqrt(np.mean(((raw['q_cmd'][:,0,order]-raw['q'][:,0,order])[:,15:].reshape(-1,2,7))**2,axis=-1))
            for h,label in enumerate(['Left','Right']):
                axes[0,col].plot(t[m],100*(z['tip'][m,h,0]-.72),label=label)
                axes[1,col].plot(t[m],error[m,h],label=label)
            for ax in axes[:,col]:
                ax.axvline(14,color='gray',ls=':');ax.grid(alpha=.3);ax.legend()
                if read(run/'standing_result.json')['physical_error']:ax.axvline(t[-1],color='red',ls='--',label='Protection stop')
            axes[0,col].axhline(0,color='black',lw=1);axes[0,col].set(title=title,ylabel='Fixed tip vs nominal plane (cm)')
            axes[1,col].set(xlabel='Actual time (s)',ylabel='Command/encoder RMS error (rad)')
        fig.suptitle('Actual standing contact diagnostics; motor response is not a traversability label')
        fig.savefig(REPORT/'STANDING_CONTACT_DIAGNOSTICS.png',dpi=160);plt.close(fig)
    export_context(payload,ledger)
    print(dict(actual_experiments=len(results),physical_steps=payload['actual_physics_steps'],queue=payload['queue_status'],raw_hash_errors=hash_errors,protected_scene_hash_errors=dirty_errors))
    return payload

def export_context(payload,ledger):
    manifests=sorted(OUT.glob('skill_queue_v*.json'),key=lambda p:int(p.stem.split('_v')[-1]))
    latest=read(manifests[-1])
    context=dict(base_commit='4c810b9',latest_manifest=str(manifests[-1]),latest_manifest_sha256=sha(manifests[-1]),
        actual_queue_checkpoint=str(OUT/'PROGRESS_CHECKPOINT.json'),jobs=[j for j in latest['jobs'] if j['id'].startswith('standing_')],
        protocols={p.name:dict(sha256=sha(p),configuration=read(p)) for p in OUT.glob('standing_protocol_v*.json')},
        budget_ledger_original_and_increments=ledger,
        source_snapshots=[dict(path=str(p),sha256=sha(p),source_snapshot=read(p)['source_snapshot'],sources=read(p)['sources'],reason=read(p).get('reason')) for p in manifests if int(p.stem.split('_v')[-1])>=38])
    write(REPORT/'STANDING_EXECUTION_CONFIGS.json',context)
    entries={x['id']:x for x in payload['runs']};v=payload['runs'];base=entries['standing_v43_E2_reserve_reach077']['metrics'];perturb=entries['standing_v43_E2_reserve_asym3N']['metrics']
    video_status=read(OUT/'standing_video_checkpoint.json') if (OUT/'standing_video_checkpoint.json').exists() else dict(status='NOT_STARTED')
    video_verified=video_status.get('status')=='VERIFIED'
    lines=['# 新版站立式双手探测与 RGB-D 实测结果','',
        f'实际快照：{payload["utc"]}；延续本地提交4c810b9。当前累计 **{len(v)}次新真实物理运行、{payload["actual_physics_steps"]:,}个200Hz物理步**。新增PPO更新0；原FALCON/ONNX未改，checkpoint192仍隔离。',
        '**阶段尚未认证完成**。程序完成、物理保护停止、视觉/流程未完成分别记录；不把停稳、进程正常退出或空场位移当成完整停靠/接触技能成功。正式监督采集、Stage2开帘PPO及R1–R3/M0–M6扩展未恢复。','',
        '## 实际高度与站立前伸','',
        '|绝对高度命令|末5秒实测骨盆|左右膝角均值(rad)|','|---|---|---|']
    for name in ['standing_v38_E1_height075','standing_v38_E1_height077','standing_v40_E1_height080_map']:
        m=entries[name]['metrics'];lines.append(f'|{m["command_height_target_m"]:.2f}m|{m["final_pelvis_mean_m"]:.5f}m|{m["knee_angle_mean_rad"][0]:.4f}/{m["knee_angle_mean_rad"][1]:.4f}|')
    lines.extend(['',
        '官方commands[:,8]为绝对高度；本机观测映射经源码与实际命令核对。0.77命令从0.75按0.005m/s缓升，确实减小屈膝，但**尚未实现实际骨盆0.77m**。0.80只作一次映射诊断，实际仍约0.755m；没有继续增高或训练。当前可用候选是0.77命令下约0.749m的实测站立，不能将其改称0.77m实测。标准reset使用有哈希来源的真实站立记录，此后没有抬根节点、锁骨盆或重写物理状态。','',
        f'V3弯肘初姿的固定手部前端点前进 **{100*base["probe_tip_world_progress_each_m"][0]:.2f}/{100*base["probe_tip_world_progress_each_m"][1]:.2f}cm**，掌心前进{100*base["probe_palm_world_progress_each_m"][0]:.2f}/{100*base["probe_palm_world_progress_each_m"][1]:.2f}cm；骨盆后移{abs(100*base["probe_pelvis_x_displacement_m"]):.2f}cm、高度变化{1000*base["probe_pelvis_height_change_m"]:+.2f}mm。末端前伸没有被身体后坐抵消，但不能宣称完全没有后移。前臂最终实际几何仰角约{base["probe_final_forearm_elevation_deg"][0]:.2f}/{base["probe_final_forearm_elevation_deg"][1]:.2f}度，接近水平。',
        f'左3N、右0.5N持续2秒扰动时，固定前端点进展{100*perturb["probe_tip_world_progress_each_m"][0]:.2f}/{100*perturb["probe_tip_world_progress_each_m"][1]:.2f}cm，均完成撤回、无保护失败。只是单次小扰动验证，不是广泛鲁棒性证明。',
        '手部参考是已校验原生碰撞凸几何中的**固定顶点**，不逐帧换成AABB最前端；实际手指无独立驱动。掌心速度包含角速度贡献，与旧link原点速度分开。新增手部所有凸顶点的v+omega×r近场速度保护，原0.20m/s世界X、0.50m/s范数以及关节/力矩/5mm保护均未放宽。',
        '空场10Hz实际碰撞包络审计中，两手分别领先非手部包络的最小值约7.34/1.85cm、领先膝盖约21.70/16.25cm；这不是连续时间零接触证明。完整200Hz原始关节/根状态及实际Native保护另存。[真实曲线](STANDING_ACTUAL_TRAJECTORIES.png)。','',
        '## RGB-D停靠及接触复验','',
        '控制只使用实际机载RGB-D、编码器FK、IMU/足部里程计和电机反馈。真实根位姿、布料节点、障碍平面和碰撞库用于初始化审计、物理保护和事后评价，不传给视觉距离估计或学习模型。相机为本机理想仿真标定，不能外推为硬件视觉精度。','',
        '已定位DINO偶发将前臂当作帘幕：在线先以稀疏编码器FK/深度排除机器人占主导的候选框，选中SAM后仍进行全分辨率自体像素排除。保留原始SAM、过滤后mask、被删像素数、候选框、RGB/depth/K/外参及时间戳。旧真实坏帧复算恢复3张，另一张仍不可靠，未填造遮挡处。',
        '完整左右边缘在近场可能不可见；正面停靠因此改为从当前真实RGB-D点拟合局部可见平面，保留最少1500有效像素、平面残差P95≤25mm及方向检查，不推断隐蔽边缘、开口或通行性。0.30秒过期/最新视觉失败即停止身体前进。冷启动与失效帧计入统计。',
        '修复了无效新帧复用旧目标、阶段计时、里程计传播及流程超时误报。身体完全停稳后，站立式探测使用有界上肢参考和本体反馈，腿命令保持0；近场遮挡不授权身体继续前进。孤立E4从有来源的站立状态初始化，**不是RGB-D停靠成功证据**。',
        '刚板初次在17.075秒触发旧手速保护；真实窗口显示跟踪误差先升高，随后出现瞬态运动。修复受阻侧参考每周期重写的问题；新控制采用相对稳定基线RMS误差增加0.03rad持续0.10秒后停止，0.20秒保持后连续撤回。该阈值仅是技能控制保护，不修改E1，不产生BLOCKED监督标签。',
        '旧刹车模型在约30cm间隙就制动，实测最大手前端继续闭合5.54cm、骨盆制动位移3.64cm。最后复验使用6.5cm实测有界刹车模型、当前速度/图像延迟及局部传播裕量；接近航向由当前可见平面法向估计。此前多个STOP已按每次指令—对应停稳重新配对，不再把首次STOP配到最后一次停稳。','',
        '末次E3三次实际制动原因均为VISUAL_UNRELIABLE_STOP，最后一次暖态图像耗时约0.326秒，未能验证新的预测制动模型。当前间隙已用里程计传播到当前时刻，代码仍额外加完整speed×墙钟帧龄；独立源码审计确认存在重复补偿风险，同步仿真推理期间也没有对应物理位移。该源级问题已定位，但本轮没有把删去该项冒充已经实测通过的修复，更不能据此宣称解决无效视觉帧。','',
        '|真实运行|状态|物理步|原因|','|---|---|---:|---|'])
    for entry in v:
        if '_E3_' in entry['id'] or '_E4_' in entry['id']:
            lines.append(f'|{entry["id"]}|{entry["actual_status"]}|{entry["metrics"]["actual_steps"]}|{entry["reason"] or "—"}|')
    lines.extend(['',
        '完整逐运行高度、膝角、固定tip/掌心位移、骨盆轨迹、视觉FPS/延迟、逐次STOP距离及资源峰值见[结果JSON](STANDING_ACTUAL_RESULTS.json)和[逐任务CSV](STANDING_ACTUAL_RUNS.csv)。普通帘幕的节点动态及原生穿透门禁与机器人状态同步保存；仅节点运动不足以单独证明通行，本阶段不评全身开帘通过。',
        '普通帘幕、刚板及左固定条件的实际固定前端深度和关节响应对照见[接触诊断曲线](STANDING_CONTACT_DIAGNOSTICS.png)。刚板几何有真实厚度，名义平面并非其前表面；负名义深度不等于无接触。',
        '本次没有执行隐藏墙新增物理队列：可靠近场停靠、两侧受阻安全撤回及重复稳定性仍须先闭合。单个失败保留原始样本并隔离；不转成BLOCKED，不降低验收标准。','',
        '## 视频、预算与保护状态','',
        f'视频服务真实状态：**{video_status["status"]}**；当前已验证代表视频数{4 if video_verified else 3}/8。'+('新增代表视频索引为[STANDING_VIDEO_INDEX.json](STANDING_VIDEO_INDEX.json)，' if video_verified else '尚不能将待渲染版本计作成果；')+f'本机当前输出路径为`{video_status.get("output","outputs/round4070_comprehensive_traversability/sim5090_skills_v1/videos/04_standing_rgbd_reach_multiview_v2.mp4")}`。1920×1080，平滑侧面全身主画面、斜前方及手部近景辅助；标注实际episode、阶段、命令/实测高度和NO TRAVERSABILITY MODEL。采用同物理时刻机器人及布料节点10Hz回放，暂停PhysX，不补帧。停靠失败部分以明确标识的不同episode诊断片段呈现，不伪造成端到端成功。代表视频04因辅助镜头被帘幕遮挡进行一次相机QA修订，首版和两次渲染日志均保留；两次Native渲染分别计入启动账本，未增加物理试验或重复计算代表视频。',
        f'当前实测GPU峰{max(e["resource_peak"]["gpu_mib"] for e in v)}MiB、进程RSS峰{max(e["resource_peak"]["rss_mib"] for e in v):.1f}MiB；保持24GiB/36GiB、可用RAM≥4GiB/磁盘≥80GiB、单Kit、每任务1800秒及GDB原生栈捕获。历史SIGSEGV根因未明，本轮未出现不代表已修复。',
        f'累计预算上限{ledger["events"][-1]["new_total_native_invocations"]}次Native调用（含渲染）；PPO仍1418/1472，54次未使用。旧108次启动账本保留，逐次有目的增量不重置，新增训练更新0。实际服务状态：`{payload["queue_status"]}`，剩余任务：`{payload["remaining_jobs"]}`。队列结束不是研究完成。',
        f'全部新raw分块SHA验证错误数{len(payload["raw_hash_errors"])}；原56个dirty场景文件字节保持结果：{payload["preexisting_scene_changes_unchanged"]}。冻结ONNX SHA256：`{payload["original_actor_sha256"]}`。[执行清单、协议、来源快照哈希和增量账本](STANDING_EXECUTION_CONFIGS.json)。原trial、模型、56场景及R1–R3/M0–M6/A1–A13均保留，本地scoped提交，不push。','',
        '## 精确恢复与限制','',
        '读取真实状态，勿重复旧ID；原生物理中途不伪称可恢复：','',
        '```bash','cd /home/ivy/curtein/round4070-g-5090','systemctl --user status sim5090-falcon-skills.service sim5090-standing-video.service --no-pager',
        'PYTHONPATH=scripts/round4070_g:. /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_standing.py',
        'cat outputs/round4070_comprehensive_traversability/sim5090_skills_v1/standing_video_checkpoint.json','```','',
        '只有checkpoint尚有未启动的登记ID时才`systemctl --user start sim5090-falcon-skills.service`；已有中断目录会保留并要求恢复审计，不覆盖重跑。视觉停靠技术失败、物理速度保护、任务依赖未满足与预算/队列结束必须分开。当前不需要人工签名或新增通行判断网络，也没有足够证据据此宣布需要更多基础PPO；先基于实际失败窗口修复和复验。'])
    (REPORT/'STANDING_PROBE_RGBD_RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':report()
