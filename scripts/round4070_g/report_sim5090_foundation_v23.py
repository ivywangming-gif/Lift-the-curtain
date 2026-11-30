"""Dated factual report for the bounded foundation/RGB-D continuation."""
import subprocess
from audit_sim5090_foundation_v22 import audit,OUT,REPORT
from run_sim5090_v1 import read,write,sha,ROOT


def report():
    evidence=audit();state=read(OUT/'PROGRESS_CHECKPOINT.json')
    service=subprocess.run(['systemctl','--user','is-active','sim5090-falcon-skills.service'],capture_output=True,text=True).stdout.strip()
    current=OUT/'queue'/str(state.get('current_job'))
    updates=read(current/'training_updates.json') if (current/'training_updates.json').exists() else []
    manifest_path=max(OUT.glob('skill_queue_v*.json'),key=lambda p:int(p.stem.removeprefix('skill_queue_v')))
    manifest=read(manifest_path);completed={r['id'] for r in state['completed']}
    cap=evidence['ledger_last_event']['new_total_native_invocations']
    force_run=OUT/'queue/foundation_v22_joint_varied_force192'
    force_summary=read(force_run/'summary.json') if (force_run/'summary.json').exists() else {}
    failure_events=read(force_run/'joint_failure_events.json') if (force_run/'joint_failure_events.json').exists() else []
    pending=[j['id'] for j in manifest['jobs'] if j['id'] not in completed]
    contact_results=[]
    for p in sorted(OUT.glob('queue/foundation_v26*/foundation_contact_result.json')):
        r=read(p)
        contact_results.append(dict(job=p.parent.name,path=str(p),sha256=sha(p),
            kind=r['foundation_contact'],capabilities_passed=r['capabilities_passed'],
            checks=r['checks'],physical_error=r.get('physical_error'),
            failure_sample=r.get('failure_sample'),physical_response=r.get('physical_response'),
            native_failures=r.get('native_failures'),stop_reason=r.get('stop_reason')))
    regression_path=OUT/'queue/foundation_v22_joint192_mass097/summary.json'
    regression=read(regression_path) if regression_path.exists() else {}
    actual=dict(snapshot_utc=evidence['snapshot_utc'],service=service,queue_status=state['status'],current_job=state.get('current_job'),
        current_last_completed_iteration=updates[-1]['update'] if updates else None,
        actual_new_iterations=evidence['actual_total_training_iterations']-1226,
        current_training_protected_terminations=updates[-1]['failures'] if updates else None,
        actual_total_iterations=evidence['actual_total_training_iterations'],
        actual_native_and_render_attempts=evidence['native_attempts']+evidence['render_attempts'],
        joint_force_training_terminations=force_summary.get('failures'),joint_failure_events=failure_events,
        pending_job_ids_including_live=pending,manifest_path=str(manifest_path),manifest_sha256=sha(manifest_path),
        completed_new_native_jobs=[r['id'] for r in state['completed'] if r['id'].startswith(('foundation_v2','rgbd_v2')) and r.get('summary')],
        deferred_new_jobs=[dict(id=r['id'],status=r['status'],reason=r.get('reason')) for r in state['completed'] if r['id'].startswith(('foundation_v2','rgbd_v2')) and r['status'].startswith('DEFERRED')],
        heldout_regression_summary=dict(path=str(regression_path),sha256=sha(regression_path),
            status=regression.get('status'),failures=regression.get('failures'),
            actual_episode_results=regression.get('actual_episode_results')),
        original_contact_results=contact_results,
        source_snapshot=manifest['source_snapshot'],
        historical_dirty_scene_hash_changes=evidence['protected_dirty_scene_hash_changes'],
        stage1_certified=evidence['stage1_certified'],stage2_certified=False)
    actual['remaining_native_launches']=cap-actual['actual_native_and_render_attempts']
    actual['remaining_training_updates']=evidence['ledger_last_event']['new_total_training_updates']-actual['actual_total_iterations']
    write(REPORT/'STAGE1_RGBD_LIVE_SNAPSHOT.json',actual)
    write(REPORT/'REGISTERED_EXECUTION_V26.json',dict(schema='SIM5090_SCOPED_EXECUTION_EVIDENCE_V26',
        manifest_path=str(manifest_path),manifest_sha256=sha(manifest_path),
        source_snapshot=manifest['source_snapshot'],sources=manifest['sources'],
        actual_queue_runner_sha256=sha(ROOT/'scripts/round4070_g/run_sim5090_falcon_skill_queue.py'),
        jobs=[j for j in manifest['jobs'] if j['id'].startswith(('foundation_v2','rgbd_v2'))],
        budget_events=read(OUT/'budget_ledger.json')['events'][-2:],
        criteria_v1_sha256=sha(OUT/'foundation_acceptance_v1.json'),criteria_v2_sha256=sha(OUT/'foundation_acceptance_v2.json'),
        reference_bank_v2_sha256=sha(OUT/'foundation_reference_bank_v2.json'),
        old_ledger_not_reset=True,no_traversability_model=True))
    table=[]
    for name,label in [('foundation_v21_original_oldrefs_paired','原FALCON＋旧参考'),
                       ('foundation_v21_original_widerefs_paired','原FALCON＋新参考'),
                       ('foundation_v21_upper112_widerefs_paired','旧upper112＋新参考'),
                       ('foundation_v22_joint_pilot8_eval','新联合8，独立评价'),
                       ('foundation_v22_joint_motion64_eval','新联合64，独立评价'),
                       ('foundation_v22_joint_varied_force192_eval','新联合192，随机目标＋扰动评价'),
                       ('foundation_v23_original_motion_paired','配对原FALCON，无外力运动'),
                       ('foundation_v23_original_varied_force_paired','配对原FALCON，随机目标＋扰动'),
                       ('foundation_v22_original_mass097','未见质量0.97，原FALCON'),
                       ('foundation_v22_original_mass103','未见质量1.03，原FALCON'),
                       ('foundation_v22_joint192_mass103','未见质量1.03，新联合192')]:
        p=OUT/'queue'/name/'foundation_metrics.json'
        if not p.exists():continue
        rows=read(p)['rows']
        def span(key,scale=1):
            v=[r[key]*scale for r in rows];return f'{min(v):.2f}–{max(v):.2f}'
        table.append(f'| {label} | {span("palm_gap_mean_m",100)} | {span("hand_position_rmse_m",100)} | {span("pelvis_mean_m",100)} | {span("hand_unwanted_speed_rms_mps")} | {sum(r["foundation_gate"] for r in rows)}/6 |')
    contact_lines=[]
    for r in contact_results:
        sample=r.get('failure_sample') or {}
        vx=[round(v[0],6) for v in sample.get('hand_velocity_mps',[])]
        contact_lines.append(f'- `{r["job"]}`：capabilities_passed={r["capabilities_passed"]}；实际错误`{r["physical_error"]}`；检查{sum(r["checks"].values())}/{len(r["checks"])}；终止物理步{sample.get("completed_physics_step")}，左右手link世界X速度{vx}m/s。')
    live_note=('当前原生任务仍运行；以实时checkpoint为准。' if state.get('current_job') else
        '本轮有限队列已收尾，服务当前未运行；全部登记ID均已完成或据实延期，没有后台训练。剩余预算不代表已有合法待运行任务，不反复重启已处置ID。')
    text=f'''# FALCON基础运动与RGB-D技能：真实执行报告

证据快照：{actual['snapshot_utc']}。本轮已完成实现、真实联合短训练、原策略/旧checkpoint独立评价，并启动有界独立队列。**Stage 1尚未整体通过，Stage 2尚未实际训练，普通帘幕左右重复全身通行仍未证实。没有可冻结的新执行器。** 本报告不把队列结束或迭代数作为技能完成。

## 当前真实状态

- systemd：`{service}`；当前真实任务：`{actual['current_job']}`；当前任务最后完整checkpoint迭代：`{actual['current_last_completed_iteration']}`。
- 实际队列状态：`{state['status']}`。{live_note}
- 本轮新增实际PPO迭代：{actual['actual_new_iterations']}；历史＋本轮累计：{actual['actual_total_iterations']}。计数来自已落盘`training_updates.json`，包含失败/回退发生过的训练迭代。
- 扰动课程累计保护终止：{force_summary.get('failures','仍运行未收尾')}。两个已落盘事件均为env2左踝roll速度约38.13/38.18rad/s，原上限37rad/s，已终止受影响episode；不是有效监督标签，不上调上限。独立名义评价保护终止0。
- 当前实际启动总数：{actual['actual_native_and_render_attempts']}/{cap}（包括原3次渲染尝试）；更新上限保持1472。V22追加16次启动，V24为补足C视觉对照追加2次；没有增加更新额度或重置旧1226次账本。
- 账本余量：{actual['remaining_native_launches']}次启动、{actual['remaining_training_updates']}次PPO更新。没有以未执行的Stage2计划消耗或虚增实际训练数。
- 当前批次已真实收尾{len(actual['completed_new_native_jobs'])}个原生任务（训练与评价合计），不含仅延期而未启动的任务。V26为原FALCON补4次接触评价，使用已隔离候选分支不再使用的启动余量，总上限仍98；登记任务不等于都获技术准入。一次只有1个Kit，单任务1800秒，GPU24GiB/RSS36GiB、可用RAM4GiB/磁盘80GiB保护保持。
- 最新执行清单`{manifest_path.name}`沿用V23原生源码快照。checkpoint192已因实际未见条件速度失败隔离；后续不向它追加PPO。独立任务继续，依赖该候选的C/D分支据实延期。服务与checkpoint不依赖Codex会话，队列结束也不表示研究完成。

详见[精确状态快照](STAGE1_RGBD_LIVE_SNAPSHOT.json)、[全部证据及权重差](FOUNDATION_EXECUTION_EVIDENCE_V22.json)、[逐条件原始指标](FOUNDATION_PAIRED_PHYSICAL_RESULTS.csv)。这些是注明时间的快照；后续进度读取outputs中的`PROGRESS_CHECKPOINT.json`。

## 实现审计与真实量化诊断

PhysX dt=5ms、decimation=4；上下身均按原模型50Hz更新。原115维单帧、5帧历史、575维排序/缩放及官方残差`.25*action+reference`保持。没有将SoFTA的频率直接套在50Hz预训练历史上。关节映射、弧度、PD及原生位置/速度/力矩保护保持。官方ONNX原SHA256仍为`{evidence['original_falcon_sha256']}`。

一个确切实现差异是旧外力API默认局部系；新课程明确`is_global=True`。历史局部系试验保留原解释，不能与新世界系3D扰动混作相同外力。新力幅同时按双手Jacobian合成关节负载和当前力矩余量保守截断，覆盖零、轻微、对称、左右强弱镜像和瞬态释放；实际力只用于课程/审计，不进入Actor。

真实手部参考采用原生凸碰撞几何的固定顶点质心。一次48点实测核对中，URDF完整关节FK＋实际根姿态与Native质心最大差约3.01微米；不再采用AABB前端。它验证参考绑定一致，不能证明接触或开帘技能。

以下每组6个初始条件，不是6个独立物理资产。V21前三组采用相同seed、参考/扰动程序配对；新联合8/64是在无外力运动任务上的独立质量评价，不能与有力V21表行直接作为PPO因果收益比较。相同新任务的原演员对照及±3%质量/惯量、未见参考/扰动配对均已实际运行。独立配置数量很少，不从6个初始化伪造配置级置信区间。

| 实际48秒评价 | 实测掌心间距cm范围 | 手部位置RMSE cm | 平均骨盆cm | 非期望手速RMS m/s | 对应冻结筛查 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(table)}

宽间距改善首先来自参考目标修正，原FALCON就能达到约31/41/51cm，不能归功于PPO。旧upper112的下肢与冻结原演员完全相同；本轮已补上其独立物理评价，没有发现足以证明下肢能力提升的证据。新联合64的上下身参数均真实改变（相对L2约0.000127/0.000167），这只是训练发生的证据，尚不等于质量明显改善。

原200Hz波形可见明显步态周期，示例主峰约1.75Hz，与此前1.58Hz附近分析同属需结合膝关节/阶段检验的范围。频峰和相干性不能单独确定因果，也不能把所有起伏归咎于网络结构。[未经滤波的步态/掌速/膝角图](FOUNDATION_RAW_GAIT_DIAGNOSIS.png)保留正常迈步和不必要末端运动的区分依据。

V1预设瞬时速度RMSE上限0.05m/s在原演员正常迈步下也全部失败，原V1结果保留。V2在新联合训练和新候选评价前冻结：同时保留瞬时误差上限0.10m/s，新增1秒命令/实际均值误差≤0.04m/s，且要求真实前进≥0.24m；没有通过将速度降为近零达标。原始200Hz观测没有滤波。V23进一步从非期望手速中扣除合法参考变化的期望手速；该计算只用于奖励/评价，不改原始输入。旧指标文件不覆盖。

联合8及64的独立评价均为5/6；64剩余一项非期望手速RMS约0.181m/s，相对预设0.18质量门槛略超，原物理保护未触发。这不是严重失稳的证明，也不能改写为6/6。实际受扰保持、STOP/撤回及未见物理配置评价仍须完成，不为一个边缘筛查值无限追加基础训练。

**更实质的未见条件回归：checkpoint192在质量/惯量0.97评价的35.58秒，env0左踝roll达到约37.64rad/s，超过原37rad/s上限，触发技术停止。相同条件原FALCON没有触发保护。** 因此不认证此候选，也不把所有阻塞归于0.18边缘RMS。该批提前截断，不能用其不完整历史编造后半程指标，亦不能宣称6个初始条件都物理失败。质量1.03配对双方均为4/6质量筛查、无保护终止；没有可靠证据证明联合192全面优于原策略。[实际左踝事件](FOUNDATION_ANKLE_STOP_AUDIT.json)与精确快照保留原始记录及哈希。异常原生速度与5ms位置差分并不一致；尚不能区分求解器瞬态与控制反应，不能擅自替换速度或提高上限。

## 已实际训练与有限后续课程

首轮12并行环境、8次PPO迭代实际完成4096个全局物理步和12288条转移，48.27秒墙钟、约254.6转移/秒；峰值GPU4147MiB/RSS4127MiB，保护终止0。8次中5次没有触发KL回退，另外3次出现过单批次KL回退；保留更新后的策略已独立运行48秒。其后56次追加训练实际完成并保存checkpoint64，独立评价也完成。

原双MLP Actor共同训练，按上下身任务优势分组，使用本项目新建双值Critic和优化器；不声称恢复官方PPO优化状态，不增加中层GRU-PPO。奖励含真实掌心位置/间距、骨盆高度、速度/目标、姿态、相对期望运动的手速和平滑性；标准锚定保留原运动能力。接触力真值不作为部署传感器。

随机目标与3D力课程已实际追加128次、累计checkpoint192，65534全局物理步、196608条转移、777.65秒墙钟，训练中发生上述2次左踝保护终止。checkpoint192独立名义评价已完成：0次保护终止、质量筛查仍5/6，尚无全面改善证据。

同一有限队列的原FALCON＋宽间距参考普通帘幕两个初始条件、独立重帘和刚板保持/STOP/撤回结果如下。它们是基础接触诊断，不是新策略能力认证。仅在后续真实Stage1通过且C视觉对照无技术失败时，才允许左右RGB-D各16次D试探训练；当前失败候选不会启动这些依赖分支。保护终止不会转换成合法监督标签。±3%惯量/质量属于真实物理改变，随机关节初值/参考seed不算独立物理配置。

本次已收尾的接触证据：

{chr(10).join(contact_lines) if contact_lines else '尚无已收尾结果；不预填计划结果。'}

普通帘幕seed6300在27.12秒撤回阶段，左手link世界X速度约−0.20297m/s，触发原0.20m/s保护。另一普通初值和重帘也在撤回触发；刚板初始化后50ms即触发，尚未进入有效接触评价。布料最大前向变形约9.38cm，但近手距离/电机响应/无接触对照未同时成立，不能认证真实接触；完整撤回及恢复未完成。初始早期段审计已显示接近/变形，不能当成可靠独立无接触对照。此结果准确记录失败，不以布料变形替代成功，不将其转成BLOCKED标签。后续首先修复近场初始化和撤回控制、定位左踝异常并使用真正的配对空场对照，保留当前失败试验。全身通行仍为0。

原FALCON联合控制与力课程思想参考[FALCON论文](https://proceedings.mlr.press/v331/zhang26a.html)及[官方实现](https://github.com/LeCAR-Lab/FALCON)。[SoFTA](https://proceedings.mlr.press/v305/li25i.html)、[HOMIE](https://homietele.github.io/)和[CAPS](https://ai.bu.edu/caps/)仅用于末端质量、姿态课程与平滑性的设计参考，没有复制其完整控制系统。

## RGB-D真实接入源码与尚未完成的物理验证

已实现机载模拟相机RGB＋轴向深度、DINO/SAM掩码、深度反投影、边缘/平面、固定初始边界和实时操作边缘、合法编码器FK＋IMU/足部里程计。Actor不读取真实机器人世界位姿、布料节点、固定点或隐藏墙。Actor原575维不变，新增21个合法视觉/目标条件的输入列零初始化，初始化前后输出一致性已验证。指定侧并不固定使用哪只手，残差策略允许单手/双手/交替。

初始边界需真实看到两侧；已建立边界后，只可在操作侧边缘仍可见时使用单侧局部视图，图像裁切边缘不当作物理边缘。近场视场问题已在可替换V2仿真配置中显式处理：理想针孔水平视场约112.62度，初始距离0.65m；这不是实际硬件规格。真实相机安装、内外参、畸变和噪声尚未提供，必须以后替换并重新验证。

缺帧/过期/不确定或不可达目标停止命令，持续2秒无有效视觉则技术停止；无盲目前进奖励。保存真实RGB/深度/掩码/K/FK外参和时间戳、PNG及NPZ；Stage2也记录200Hz本体信息。没有使用几何真值代替相机结果。

删除了“节点比例/手间距即开口”的错误代理。新奖励用实际Native三角形在整个X范围上的保守YZ投影并集：纯向前变形不增加开口奖励，2cm栅格及一格膨胀仅是奖励塑形，不能作为通行真值。最终仍要求所有原生身体碰撞体、原始覆盖范围内的全身通过和稳定/穿透门禁。

本机Torch2.7.0+cu128与现有TorchAudio cu126不兼容导致Transformers视觉Processor导入失败。修复采用独立`external_inputs/vision_python_overlay_v1`的匹配TorchAudio2.7.0+cu128，未升级/替换Isaac环境。两套官方预训练权重已下载、固定revision、与官方SHA256核对，并在CPU成功加载：DINO约1.72亿参数，SAM约9374万参数。[资产及加载证据](RGBD_PINNED_ASSET_EVIDENCE.json)记录全部路径、哈希和替换相机配置。

权重来源：[IDEA-Research Grounding DINO tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny)、[Meta SAM ViT base](https://huggingface.co/facebook/sam-vit-base)；[TorchAudio官方兼容说明](https://docs.pytorch.org/audio/stable/installation.html)支持版本匹配要求。

**尚未在Native Kit运行RGB-D闭环、未取得Stage2 PPO学习收益、未完成左右普通帘幕重复全身通行。** 工作空间盒只是必要检查，不是实际手可达或任务成功证明。足部里程计可能因滑移漂移；视觉帘幕检测、近场遮挡、实际渲染延迟及接触操作仍需后续真实验证。

## 技术门禁、视频与保留事项

Stage2必须同时读取真实200Hz基础能力评价及Native接触/STOP/撤回结果，且匹配Stage1初始化权重SHA256。技术结果报告只在全部实际通过后计算产生；没有新签名、JSON审批要求或历史Windows PAUSE迁移依赖。条件未满足则延期该分支，独立合法任务继续。

V26仅供受保护接触评价的实用准备检查要求原策略实际姿态/跟踪/前进/目标/恢复及技术保护项通过，单项非期望RMS失配如实记录。空场手速用于诊断，原0.20/0.50m/s上限由接触子进程在近场逐步执行，不将空场峰值新增为另一道近场限制。此准备检查不改V2质量结论，不产生Stage1认证，也不解除Stage2 PPO门禁。近场速度、关节及穿透保护均保持，实际6300超速后确实停止。

已有SIGSEGV根因仍未确定。新短训练在GDB下正常完成，不能据此认定崩溃已修复；后续候选评价和接触试验已配置原生栈采集。未用显存不足或布料求解器猜测代替根因证据。旧近场手速失败、SIGSEGV目录和checkpoint112均保留。

本轮没有新增代表视频，项目仍3/8；尚无经证实的新技能收益，因此未为每次迭代渲染或伪造成功镜头。此前普通帘幕左右认证全身通行0次的结论未改变。完成实际改善/关键诊断后再在预算内制作指定1080p多视角视频。

66项有针对性的CPU检查已通过，包括冻结演员一致性、输入扩展、图像几何/裁切/时效、接触证据及防止前向变形冒充开口；这些不替代真实物理能力验收。56份既有dirty场景与保护哈希相比变化为{len(evidence['protected_dirty_scene_hash_changes'])}。原始trial、冻结E1/FALCON、M0–M6及R1–R3保留，正式大规模监督采集继续暂停。仅本地scoped commit，不push。

## 精确运行和恢复

```bash
cd /home/ivy/curtein/round4070-g-5090
systemctl --user status sim5090-falcon-skills.service --no-pager -l
systemctl --user list-jobs
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/run_sim5090_falcon_skill_queue.py --status
```

服务当前登记`{manifest_path.name}`；若有限队列收尾停止，`systemctl --user start sim5090-falcon-skills.service`仅处理未处置ID，不重跑旧失败队列；没有合法剩余任务时不要反复restart。中断目录保留，不自动覆盖重跑。checkpoint包含本项目模型/优化器/RNG，物理从新episode开始，不声称恢复PhysX中途状态。

本地重新导出实际报告：

```bash
PYTHONPATH=/home/ivy/curtein/round4070-g-5090 /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_foundation_v23.py
```
'''
    (REPORT/'STAGE1_RGBD_EXECUTION_REPORT_ZH.md').write_text(text)
    print({k:actual[k] for k in ('snapshot_utc','service','queue_status','current_job','actual_new_iterations','actual_total_iterations','actual_native_and_render_attempts','remaining_native_launches','stage1_certified','stage2_certified')})
    return actual


if __name__=='__main__':report()
