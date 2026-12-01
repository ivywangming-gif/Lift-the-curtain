"""Actual nudge/width outcomes, independent release audit and four video index."""
import argparse,json,subprocess,sys,time,fcntl
from pathlib import Path
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read,write,sha,now
from audit_sim5090_nudge import audit
from audit_sim5090_nudge_pairs import compare,write_csv
REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
HERE=ROOT/'scripts/round4070_g'

def service(name):
    return subprocess.run(['systemctl','--user','is-active',name],capture_output=True,text=True).stdout.strip()

def report():
    rows=[];audit_pending=[];derived=OUT/'nudge_derived_audits';derived.mkdir(exist_ok=True)
    for run in sorted((OUT/'ordinary_skills_queue').glob('ordinary_v4*')):
        if not run.name.startswith(('ordinary_v40','ordinary_v41','ordinary_v42','ordinary_v43','ordinary_v44','ordinary_v45','ordinary_v46'))or not(run/'ordinary_skill_result.json').exists():continue
        required=['summary.json','standing_trace.npz','feedback_navigation.json','run_config.json']
        missing=[name for name in required if not(run/name).exists()]
        if missing:
            audit_pending.append(dict(episode=run.name,missing_raw_files=missing));continue
        r=audit(run);digest=sha(run/'ordinary_skill_result.json');path=derived/(run.name+'_'+digest[:12]+'_'+sha(HERE/'audit_sim5090_nudge_interaction.py')[:8]+'.json')
        if r['contact']=='normal' and r['physics_steps']>=100 and (run/'cloth_states.npz').exists():
            if not path.exists():
                log=path.with_suffix('.log')
                with log.open('w')as f:
                    subprocess.run([sys.executable,str(HERE/'audit_sim5090_nudge_interaction.py'),'--run',str(run),'--output',str(path)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=120)
            if path.exists():
                d=read(path);r['interaction_release_audit']=dict(path=str(path),sha256=sha(path),**{k:d.get(k)for k in ['actual_construction','nudge_cloth_displacement','pre_body_advance_nudge_contact_samples','proximity_duration_sampled_s','terminal_half_second_separated','terminal_half_second_all_body_past']})
                r['complete_passage_and_release']=bool(r['acceptance'].get('passage')and d['terminal_half_second_separated']and d['terminal_half_second_all_body_past'])
                moved=d.get('nudge_cloth_displacement')or{}
                r['actual_pre_body_nudge_interaction']=bool(r['nudge_enabled']and d['pre_body_advance_nudge_contact_samples']and moved.get('max_norm_m',0)>.005)
                r['complete_skill_with_release']=bool(r['complete_passage_and_release']and r['actual_pre_body_nudge_interaction']and (r['controlled_start']or r.get('active_visual_side_motion_verified',False)))
        r.setdefault('complete_skill_with_release',False);rows.append(r)
    cp=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json');vidrequest=read(OUT/'ordinary_nudge_video_request_16_19.json');videos=[]
    for spec in vidrequest['videos']:
        f=OUT/'videos'/spec['filename'];audited=f.with_name(f.stem+'_audited.mp4')
        if audited.with_suffix('.json').exists():f=audited
        e=f.with_suffix('.json');v=dict(spec,verified=False)
        if f.exists()and e.exists():
            d=read(e);v.update(verified=d.get('mp4_sha256')==sha(f),path=str(f),evidence=str(e),sha256=d.get('mp4_sha256'),frames=d.get('frames'),duration_s=d.get('duration_s'),resolution=[d.get('width'),d.get('height')],black_frames=d.get('black_frames'))
        videos.append(v)
    results=dict(schema='SIM5090_NUDGE_REAL_OUTCOMES_V44',utc=now(),trials=rows,physics_steps=sum(r['physics_steps']or 0 for r in rows),actual_runs=len(rows),all_body_crossing_runs=sum(r['all_body_crossed']for r in rows),program_passage_acceptance=sum(bool(r['acceptance'].get('passage'))for r in rows),complete_skill_with_release=sum(r['complete_skill_with_release']for r in rows),PPO_updates_this_stage=0,queue_status=cp['status'],current_job=cp.get('current_job'),remaining_jobs=cp.get('remaining_jobs'),rolling_service=service('sim5090-ordinary-rolling.service'),video_service=service('sim5090-nudge-videos.service'),videos=videos,research_complete=False,raw_trials_unmodified=True)
    ledger_path=OUT/'budget_ledger.json';ledger=read(ledger_path)
    results['budget_ledger']=dict(path=str(ledger_path),sha256=sha(ledger_path),latest_event=ledger['events'][-1],legacy_usage_reset=False)
    continuation=OUT/'NUDGE_PREPARED_CONTINUATION_STATE.json'
    results['prepared_followup_continuation']=read(continuation)if continuation.exists()else None
    results['original_onnx_sha256']=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx')
    provenance=read(REP/'ORDINARY_SKILLS_PROVENANCE.json')['preexisting_scene_files_sha256']
    results['original56_scene_hash_changes']=[name for name,digest in provenance.items()if sha(Path(name))!=digest]
    results['matched_direct_nudge_comparisons']=compare(rows)
    results['pending_raw_audits']=audit_pending
    write_csv(REP/'NUDGE_VS_DIRECT_ACTUAL_COMPARISON.csv',results['matched_direct_nudge_comparisons'])
    write(REP/'NUDGE_SKILL_ACTUAL_RESULTS.json',results)
    table=['| 真实episode | 宽度m | 物理秒 | 全身越过 | 程序验收 | 通行及脱离 | 完整轻拨技能 | 墙距下界cm | 停止原因 |','|---|---:|---:|---|---|---|---|---:|---|']
    for r in rows:
        gap=r['min_wall_gap_lower_m'];table.append('|'+ '|'.join([r['id'],str(r['width_m']),f"{r['elapsed_s']:.3f}",'是'if r['all_body_crossed']else'否','通过'if r['acceptance'].get('passage')else'未通过/不适用','通过'if r.get('complete_passage_and_release')else'未证实','通过'if r['complete_skill_with_release']else'未证实',f'{gap*100:.2f}'if gap is not None else'—',str(r.get('physical_error')or r.get('technical_error')or'程序完成')])+'|')
    pair_lines=['## 同条件实际直接通行对照','','以下每组仅1对，不构成统计优势。接触时长为5cm膨胀原生包络几何近邻时长，不是接触力回调。完整配置差异及初始状态数值差保存在JSON；不能仅因seed相同宣称PhysX确定性。','']
    for pair in results['matched_direct_nudge_comparisons']:
        a,b=pair['nudge'],pair['direct'];pair_lines.append(f"- `{pair['pair']}`：同物理几何={pair['scene_physics_and_geometry_equal']}，同初值文件={pair['same_initial_file_sha256']}；轻拨/直接末尾完整脱离={a['complete_passage_and_release']}/{b['complete_passage_and_release']}，几何近邻时长={a['proximity_duration_sampled_s']}/{b['proximity_duration_sampled_s']}s，倾斜峰值={a['max_tilt_rad']:.4f}/{b['max_tilt_rad']:.4f}。")
    video_lines=[]
    for v in videos:
        video_lines.append(f"- [{'已验证'if v['verified']else'尚未完成'}：{v['filename']}]({v.get('path',str(OUT/'videos'/v['filename']))}) — `{v['episode']}`"+(f"，{v.get('frames')}帧，{v.get('duration_s')}秒，1920×1080/10fps。"if v['verified']else'。'))
    index='\n'.join(['# 单手轻拨四条真实视频16–19',f"状态时间：{results['utc']}。保留旧12–15。真实同episode机器人与布料同步记录，10Hz保持10fps，不补帧，不拼接其他episode。视频显示NO TRAVERSABILITY MODEL及事后真实结果。",'']+video_lines+['','来源是保存USD、实际39部件状态、真实布料节点历史及机载RGB-D。相机为暂停Native Kit重新渲染，非新的随机物理试验；布料轨迹没有重建或生成。操作目标只在实际规划之后显示，全部是保存控制目标。'])
    index+='\n视频16/17/19均为全身越过但末尾布料未完全脱离的诊断记录；17还存在没有主动横移的限制。18明确显示布料速度保护失败。审计版视频底部有对应结果条，原始渲染文件和旧12–15保持不变。\n'
    (REP/'NUDGE_VIDEO_INDEX_16_19.md').write_text(index.rstrip()+'\n')
    answers='''1. **简单IK：** 左右空场均已实际执行前伸约8–10cm、镜像横拨约10–13cm并返回。实体帘幕已出现真实形变；当前必须分别审核手部运动、布料侧移、全身越过与最终脱离，不能用前者替代后者。
2. **PPO：** 本阶段实际新增0次更新。原FALCON已能执行任务空间参考，尚不能凭这些单初值试验证明必须PPO。先比较已登记的更充分但有界工作空间参考与帘后2.2m PointGoal；若仍持续缠绕/脱离失败，应针对真实接触技能训练，而不是追加空场手速pilot。
3. **镜像：** 左右空场及1.40m膝高帘均有真实运行，不是代码镜像检查。但V42左侧目标落在6.5cm到位容差内，实际没有横移命令，不能称为主动视觉靠左。已针对侧移收紧任务到位容差并新增实际命令/位移验收；未提高或删除物理保护。每侧单初值不构成可靠成功率。
4. **视觉宽度及站位：** 使用实际RGB-D、编码器FK、IMU及足部里程计；候选为视觉合法区间中部偏侧，不贴墙。V41将共面墙前板误当帘幕，已用同障碍中心/宽度/法向一致性与投影SAM提示修复。1.20/1.40/1.55m逐条结果见表，不能泛化为全部宽度均可靠。
5. **流畅性收益：** 目前不宣称轻拨优于直接通行。同初值无拨帘对照保留，真实接触近邻时长、倾斜、墙距、越过及脱离指标分别报告。V40的静止轻拨没有实际碰到布料，不作为开帘成功；V42右拨布料最大约3cm且主要沿前向，横向不足1cm，左侧最大约13cm主要沿前向。
6. **保护问题：** 原生关节/力矩/穿透/稳定/资源及布料阈值不变。长帘V42在52.285s的底部节点929真实速度5.05412m/s触发；邻边1.16462倍、顶部漂移0.07956mm未触发。连续5ms位置差分5.05444m/s支持该瞬态并非仅速度读数异常；不能由此独断物理回弹还是数值原因。此前三条近初始化失败均原样保留，新增预启动真实录制包络检查已能在无Kit阶段拒绝旧重叠初值；使用实际空场稳定状态的新初值单独复验。
7. **全身通行：** 见逐条表。全部部件最小X越过帘面10cm、原宽度内并持续0.5s只证明越过；技术保护失败或仍贴布不能算完成可靠技能。`complete_skill_with_release`另要求末0.5s全部越过且与5cm膨胀原生包络分离。还要求拨动阶段有实际布料响应和几何交互，不能把空挥后直接通行算成轻拨技能。5cm分离是保守几何脱离指标，不是假造Native contact callback。
8. **服务：** 以下状态来自真实checkpoint和systemd查询。空闲监督服务不计作物理训练。本阶段不恢复通行监督采集、不训练R1–R3/M0–M6、不更新ONNX。'''
    text='\n'.join(['# RGB-D单手轻拨与真实宽度：结果及限制',f"更新时间：{results['utc']}。本报告依据原始结果和独立离线审核生成，研究尚未整体完成。",f"本阶段真实运行{len(rows)}条、{results['physics_steps']}物理步；全身越过{results['all_body_crossing_runs']}条，程序通行验收{results['program_passage_acceptance']}条，保守完整脱离验收{results['complete_skill_with_release']}条。初值seed不冒充独立物理配置。",'',answers,'','## 真实逐条结果','']+table+['','## 数据与物理证据','','详表：`NUDGE_SKILL_ACTUAL_RESULTS.json`，含真实手端位移、倾斜、墙接触、200Hz节点保护峰值、触发节点及原始哈希、独立接触/脱离审核路径。全部原始trial保持不变。','材料密度250kg/m³、厚度2mm即500g/m²；宽度仅构建时改变真实网格、顶部固定跨度及可碰撞侧墙位置，总质量随面积变化；两侧与下摆自由，未运行时缩放rest shape。真实布料节点不进入控制器。','200Hz近邻诊断保存的是节点到原生碰撞局部AABB距离；离线10Hz三角面到5cm膨胀几何用于保守接触/脱离辅助，均不是精确接触力事件。布料保护用原生5ms速度而非10Hz差分。','','## 视频','']+video_lines+['','## 实际队列与恢复',f"物理状态：`{cp['status']}`；当前：`{cp.get('current_job')}`；剩余：`{cp.get('remaining_jobs')}`。",f"滚动物理服务：`{results['rolling_service']}`；四视频服务：`{results['video_service']}`。",'滚动恢复：`systemctl --user start sim5090-ordinary-rolling.service`。只继续已登记未处置ID，不重放旧任务。','视频恢复：`systemctl --user start sim5090-nudge-videos.service`。已验证视频按SHA跳过。','报告刷新：`OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:scripts/round4070_g /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_nudge.py`。','冻结原ONNX、旧56场景、原数据、失败证据与预算事件保留。所有预算追加登记，未重置旧账本。未push。'])
    (REP/'NUDGE_SKILL_RESULTS_ZH.md').write_text(text+'\n')
    with (REP/'NUDGE_SKILL_RESULTS_ZH.md').open('a')as f:f.write('\n'+'\n'.join(pair_lines)+'\n')
    with (REP/'NUDGE_SKILL_RESULTS_ZH.md').open('a')as f:
        f.write('\n## 实际轻拨证据的强弱\n\n通过完整轻拨程序和脱离审核，不等于已经形成足够横向开口；仍须看真实布料侧移及对照收益。\n')
        for r in rows:
            if r['complete_skill_with_release']:
                d=r['interaction_release_audit']['nudge_cloth_displacement'];f.write(f"- `{r['id']}`：拨动阶段最大节点侧向位移{100*max(abs(d['max_left_y_m']),abs(d['min_left_y_m'])):.2f}cm，前向{100*d['max_forward_x_m']:.2f}cm；不能以手端横移代替真实开口。\n")
        for r in rows:
            if r.get('cloth_trigger_separation_diagnostic'):
                d=r['cloth_trigger_separation_diagnostic'];f.write(f"- `{r['id']}`：速度触发前最后一次节点到身体AABB距离≤5cm发生于{d['last_node_aabb_gap_at_most_5cm_s']}s；触发时最近距离{d['trigger_min_node_body_aabb_gap_m']:.3f}m，末300ms最小{d['trailing_300ms_min_gap_m']:.3f}m。该近邻指标支持释放后自由布料运动解释，但不是原生接触回调，尚不足区分真实回弹与数值振荡。\n")
            if r.get('joint_speed_failure_audit'):
                d=r['joint_speed_failure_audit'];f.write(f"- `{r['id']}`：{d['time_s']:.3f}s，{d['joint']}原生{d['native_rad_s']:.4f}rad/s，合同限值{d['limit_rad_s']:.1f}rad/s；5ms位置差分{d['position_difference_rad_s']:.4f}rad/s。保留保护停止；两种读数不同不足以独断求解器错误或严重失稳。\n")
    print('NUDGE_ACTUAL_REPORT',results['utc'],len(rows),cp['status'],cp.get('current_job'),'videos',sum(v['verified']for v in videos),flush=True)
    return not cp.get('current_job')and not cp.get('remaining_jobs')and all(v['verified']for v in videos)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');a=ap.parse_args()
    while True:
        with (OUT/'nudge_report.lock').open('a+')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            complete=report()
        if not a.watch or complete:break
        time.sleep(45)
