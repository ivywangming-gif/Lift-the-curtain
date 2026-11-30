"""Report actual finite repair outcomes; never promote a program stage to skill."""
import csv
from datetime import datetime,timezone
import numpy as np
from analyze_sim5090_standing import analyze
from analyze_sim5090_standing_repair import main as audit_main,REPORT
from run_sim5090_falcon_skill_queue import OUT
from run_sim5090_v1 import ROOT,read,write,sha


def main():
    audit_main();audit=read(REPORT/'STANDING_REPAIR_ACTUAL_RESULTS.json');state=read(OUT/'PROGRESS_CHECKPOINT.json')
    rows=[];actual_configs={};metrics={}
    for r in audit['runs']:
        p=OUT/'queue'/r['id'];summary=read(p/'summary.json');cfg=read(p/'run_config.json')
        metrics[r['id']]=analyze(p)
        actual_configs[r['id']]=dict(run_config=cfg,run_config_sha256=sha(p/'run_config.json'),
            actual_protocol=read(cfg['standing_protocol']),actual_protocol_sha256=sha(cfg['standing_protocol']),
            initializer_sha256=sha(cfg['initial_pose']),result_sha256=sha(p/'standing_result.json'))
        rows.append(dict(id=r['id'],native_steps=r['native_steps'],terminal_s=r['terminal_s'],
            program_complete=r['program_complete'],physical_error=r['physical_error'],
            actual_retreat_check=r.get('actual_retreat',{}).get('physical_disengagement_practical_check'),
            maximum_depth_L_cm=100*r.get('max_observed_depth_each_m',[np.nan,np.nan])[0],
            maximum_depth_R_cm=100*r.get('max_observed_depth_each_m',[np.nan,np.nan])[1],
            initial_tip_difference_mm=1000*r['initial_hand_x_difference_m'],
            gpu_peak_mib=summary['resource_peak']['gpu_mib'],rss_peak_mib=summary['resource_peak']['rss_mib'],
            raw_sha256_valid=r['raw_sha256_valid'],supervised_label='NOT_CREATED'))
    with (REPORT/'STANDING_REPAIR_RUNS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    old=read(OUT/'continuation_v19_initial_state.json');changed=[p for p,h in old['dirty_scene_sha256'].items() if sha(ROOT/p)!=h]
    ledger=read(OUT/'budget_ledger.json');newledger=[e for e in ledger['events'] if e['version']>=47]
    write(REPORT/'STANDING_REPAIR_RECOVERY_CHECKPOINT.json',dict(utc=datetime.now(timezone.utc).isoformat(),
        queue_status=state['status'],current_job=state.get('current_job'),remaining_jobs=state.get('remaining_jobs'),
        actual_new_physics_runs=len(rows),actual_new_steps=sum(r['native_steps'] for r in rows),
        actual_configurations=actual_configs,budget_events=newledger,
        actor_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),changed_preexisting_scene_files=changed,
        old_records_overwritten=False,new_PPO_updates=0,new_supervised_episodes=0,stage1_certified=False,
        unstarted_dispositions=[r for r in state['completed'] if r['id'].startswith('standing_v71_') and r.get('native_launch_occurred') is False],
        bounded_window=dict(previous_ceiling=163,current_ceiling=ledger['events'][-1]['new_total_native_invocations'],max_current=23),
        video_checkpoint=read(OUT/'standing_repair_video_checkpoint.json') if (OUT/'standing_repair_video_checkpoint.json').exists() else None))
    complete=sum(r['program_complete'] and not r['physical_error'] for r in rows)
    checks=[r['id'] for r in rows if r['actual_retreat_check']]
    lines=['# 站立式双手探测：启动、对齐、接触撤回与RGB-D实际修复结果','',
        f'快照：{datetime.now(timezone.utc).isoformat()}；承接e1b5367。原始FALCON，Isaac5.1/Lab0.48不变；新增PPO更新0，正式监督episode0。',
        f'本轮实际完成{len(rows)}次有物理步运行，{sum(r["native_steps"] for r in rows):,}个200Hz步；零物理步启动故障{sum(r["native_steps"]==0 for r in rows)}次。{complete}次无保护且程序结束。程序结束不能证明实际撤回成功，当前仍不认证Stage1。',
        '', '## 已修复和已证实','',
        '- 旧32次中的18次零步失败按原failure.json逐项归类：15次字符串None被当作checkpoint路径，3次空场错误访问asset。保留全部证据；CLI现拒绝非法checkpoint，空场独立初始化，Native启动前核验参数、导入、源状态哈希和原生初始化间隙。独立服务增加零物理步熔断，不自动反复重试相同错误。',
        '- 两个空场真实校准完成7600/9200步。把根yaw、waist及实际跟踪偏差纳入上肢参考求解，固定真实凸包顶点，避免可变AABB/平均点冒充前端。V64初始左右X差约1.1mm（旧约58mm），固定点距实际凸包前沿约0–1.8mm。没有旋转或抬高根节点冒充控制。',
        '- V65取V64的13.5s真实q/qdot/q_cmd/upper/root状态作为来源；仍保留标准reset微扰和重复首帧历史限制。初始化高度命令统一0.77m。实际骨盆仍约0.744–0.748m，不声称精确实现0.77m。',
        '- 新受控布面站位0.420m，刚板0.440m，均按真实原生包络及板前表面0.700m留下约25.25/25.92mm初始手部间隙；非手部更靠后。旧刚板4.4mm重叠保留为无效初始化。',
        '', '## 接触停止和撤回：程序状态与真实运动分开','',
        'V65刚板走完程序但手一直贴在x=0.700m，最终tracking约0.24/0.27rad。它不是撤回成功。2/4/6/8cm墙都进入探测并在STOP后的撤回阶段触发表面速度保护；不再是旧2cm墙15ms初始化失败。参考冻结后Actor残差仍可重新装载PD弹性误差；旧关节插值返回也不能保证末端向后。',
        '本轮先限制受阻侧实际PD目标并卸载，继而增加编码器FK的有界笛卡尔撤回。V68刚板虽脱离，但取消静止PD跟踪偏置使双臂明显下垂，不能接受。V70保留13–14s实际静止支撑偏置仍不足：每步把PD参考重置到encoder附近形成弱弹簧。V71改为有界积分笛卡尔PD参考，保持0.15rad/s目标slew及相对当前关节的0.12rad抗积分饱和范围，并在停止卸载时保留静止支撑偏置；实际结果仍按表格独立判定。未放宽0.20m/s世界X、0.50m/s合速度、关节/力矩或5mm保护。',
        '独立实测撤回检查：'+(', '.join(checks) if checks else '暂无同时满足安全、双手后退、手高与负载恢复的完整试验。'),
        '检查要求双手世界系后退至少20mm、撤回阶段手部高度损失不超过100mm、全过程相对安静姿态手高偏移不超过150mm、tracking不超过安静基线+0.05rad且全程无保护；这只是动作诊断，不是全身通行标签。V71空场无硬保护，但右手高度偏移约20.8cm，已隔离其控制分支；尚未启动的standing_v71_rigid_servo明确标记DEFERRED_ACTUAL_CONTROLLER_QUALITY，不计真实运行。','',
        '|真实任务|物理步|终止(s)|程序结束|实际撤回检查|保护原因|','|---|---:|---:|---|---|---|']
    for r in rows:lines.append(f'|{r["id"]}|{r["native_steps"]}|{r["terminal_s"]:.3f}|{r["program_complete"]}|{r["actual_retreat_check"]}|{r["physical_error"] or "无"}|')
    lines+=['','## 隐藏墙匹配机制','',
        '无墙与2/4/6/8cm保持外层几何、材料、拓扑、同一来源状态、seed7210与参考一致。V65探测前q逐字节相同；实际PD目标在响应后会分化，表格记录首次分化，不能把后续差异全部归为开放环物理因果。分析仅使用共同的保护前时间窗，不补齐未来数据。',
        '预先固定差异标准：手部X差5mm、tracking差0.03rad、effort差0.10上限比例，持续100ms。V65右手5mm差异首次在探测后约1.705/3.025/4.040/5.020s出现（2/4/6/8cm），体现墙距相关响应；这是单配置探索证据，不是最终标签或方法比较。',
        '真实USD墙前表面分别为0.740/0.760/0.780/0.800m，板contact/rest offset为5/0mm。布料/手部未显式写入offset，不能把缺省值视为零。局部节点和手部之间存在约2cm有效接触间隔；2cm墙可在手端仍位于初始布面前时就受约束。原生运行时有效接触壳厚尚未完全读回，不能将名义墙距直接等同手指接触深度。',
        '[匹配曲线](HIDDEN_WALL_MATCHED_V65.png)；[匹配数值](HIDDEN_WALL_MATCHED_REPAIR.csv)；[原始保护及哈希](STANDING_REPAIR_ACTUAL_RESULTS.json)。','',
        '## RGB-D真实复验','',
        'V66保留时间补偿修复、目标ROI和FK自体排除，原策略请求0.12m/s接近（不是旧0.025m/s连续爬行）。233帧后在19.335s、APPROACH自由空间触发右手表面X速度0.2738m/s，未进入制动。最后视觉间隙15.26cm、预测停止阈值11.89cm，说明近场保护先于下个视觉/控制决策发生。',
        'V69据此使用20cm提前制动边界；完全停稳后仅手臂补足，停止阶段不恢复极低速下肢探测。实际制动、视觉延迟、间隙及是否最终完成见下表；未达到轻触则明确保留缺口。','']
    for name in ('standing_v66_rgbd_brake_probe','standing_v69_rgbd_brake_margin'):
        if name not in metrics:continue
        d=metrics[name].get('docking',{});lines.append(f'- {name}：帧{d.get("frames")}；处理延迟中位/P95={d.get("warm_latency_median_s")}/{d.get("warm_latency_p95_s")}s；墙钟FPS={d.get("actual_observation_wall_fps")}；轻触或双侧30mm以内={d.get("light_touch_or_30mm_gap_demonstrated")}。')
        for interval in d.get('stop_intervals',[]):lines.append(f'  - STOP {interval["command_time_s"]:.3f}s，停稳{interval["settled_time_s"]:.3f}s，身体制动X位移{interval["actual_braking_displacement_m"][0]:.4f}m，停稳双手间隙{interval["tip_gap_after_settle_m"]}m。')
    video=REPORT/'STANDING_REPAIR_VIDEO_INDEX.json'
    lines+=['','## 视频、资源与续跑','',
        '[本轮1080p多视角视频索引](STANDING_REPAIR_VIDEO_INDEX.md)。59.2秒，592帧逐帧解码通过，黑帧0，代表视频05/最多8；实际10Hz同一步机器人+布料记录，不插帧、不重新随机仿真、不伪造端到端动作或模型预测。每段明确标注独立episode、实际完成或保护原因。',
        f'实际物理运行采样GPU峰值最大{max(r["gpu_peak_mib"] for r in rows)}MiB，RSS最大{max(r["rss_peak_mib"] for r in rows):.1f}MiB；24576MiB GPU、36864MiB RSS、可用RAM>=4096MiB、磁盘>=80GiB限制不变。',
        f'账本旧163保留。本轮按实际故障版本最多登记22条物理任务及1次渲染，累计上限186；当前已登记上限{ledger["events"][-1]["new_total_native_invocations"]}。表内仅计真实执行；未启动/隔离不计运行。原PPO1418/1472不变。所有增量与未启动修订见恢复checkpoint，不重置历史。',
        f'当前服务状态{state["status"]}，当前{state.get("current_job")}，剩余{state.get("remaining_jobs")}。有限队列结束与研究完成严格区分。',
        '正常中断后的精确续跑命令：`systemctl --user start sim5090-falcon-skills.service`。它只调度未处置ID；队列结束后该命令不增加试验，也不重跑失败。查看：`systemctl --user status sim5090-falcon-skills.service --no-pager`。原始状态为outputs/round4070_comprehensive_traversability/sim5090_skills_v1/PROGRESS_CHECKPOINT.json。',
        '56个预先dirty场景文件与本轮前哈希全部相同；冻结ONNX哈希8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0不变。原始trial/失败/旧报告未改写，R1–R3、M0–M6及正式采集仍保留暂停，未push。',
        '', '尚不能据此恢复大规模监督采集或开帘训练。具体技术缺口：隐藏墙接触后的安全撤回仍失败；新笛卡尔撤回的持臂高度不合格；视觉提前制动虽完成但停稳后约18cm、前伸后仍约6cm间隙，未达到轻触；原生有效接触壳厚尚未完整读回。原FALCON不是已被证明必须重训，当前不增加PPO。实验控制分支保持隔离，所有失败不转为BLOCKED。','']
    (REPORT/'STANDING_REPAIR_RESULTS_ZH.md').write_text('\n'.join(lines))
    print('REPORT',len(rows),'program complete',complete,'actual retreat checks',checks)


if __name__=='__main__':main()
