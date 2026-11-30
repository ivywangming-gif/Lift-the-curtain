## 当前恢复点：新版站立式探测（2026-11-30，延续4c810b9）

最新实际结果见[站立探测/RGB-D报告](STANDING_PROBE_RGBD_RESULTS_ZH.md)、[逐任务数据](STANDING_ACTUAL_RESULTS.json)及[视频索引](STANDING_VIDEO_INDEX.json)。旧说明按历史时点保留，不再启动低速专项PPO或旧固定站位采集。

本轮21次真实物理运行，PPO新增0、正式监督episode新增0。原FALCON弯肘参考可在站立时将固定手前端推进约10cm并撤回；.77m命令的实际骨盆约.749m，不能称已站到.77m。普通帘幕/右固定帘幕的独立站立动作完成，刚板和左固定的受阻撤回仍有表面手速保护，RGB-D近场停靠未通过，Stage1/Stage2均未自动认证。不要把有限队列结束当作研究完成。

最新清单skill_queue_v56.json，原108次启动账本未重置；本轮21次物理启动＋代表视频04两次相机QA渲染，累计上限131次Native调用，训练仍1418/1472（54次未用）。所有raw、失败、旧模型及56个预存dirty场景字节保留。视频04有两个派生QA版本，索引只选清晰版本作一个代表视频，不伪造成端到端成功。

```bash
cd /home/ivy/curtein/round4070-g-5090
systemctl --user status sim5090-falcon-skills.service sim5090-standing-video-qa.service --no-pager
PYTHONPATH=scripts/round4070_g:. /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_standing.py
cat outputs/round4070_comprehensive_traversability/sim5090_skills_v1/standing_video_checkpoint.json
```

物理中断不支持伪造中途恢复；已有目录不覆盖/不自动重试。只有真实技术修正的新任务才登记新ID和增量预算，旧队列不可反复start冒充续跑。当前没有需要人工签名的授权事项；剩余是视觉连续性、受阻撤回及实际高度能力的技术限制。

---

## 当前恢复点：Stage 1技术修复与独立RGB-D（2026-11-30）

最新结果见[真实技术/RGB-D报告](STAGE1_TECHNICAL_RGBD_RESULTS_ZH.md)和[实际checkpoint](STAGE1_TECHNICAL_RESULTS.json)。下面旧恢复说明按原时间点保留。

当前执行清单为 `skill_queue_v37.json`；16次新Kit初始化、59,618个真实物理步、370帧RGB-D，新增PPO为0。原FALCON＋新参考优先，192隔离。空场前进和撤回已有无保护的运行，但STOP/恢复漂移及左侧RGB-D遮挡未闭合，Stage2未启动。服务有限队列已结束且无剩余任务，**不是研究完成**。累计108/108启动、1418/1472更新（54未用）。没有新的人工审批要求，也不能在没有新修正任务ID/增量账本时反复重启旧队列。

只读状态命令：`systemctl --user status sim5090-falcon-skills.service --no-pager`。实际运行日志及不可覆盖源码保留在 `outputs/round4070_comprehensive_traversability/sim5090_skills_v1`；Native物理中途状态不支持恢复。重新导出本轮结果使用 `scripts/round4070_g/report_sim5090_technical_revalidation.py` 和 `analyze_sim5090_rgbd_diagnostics.py`，具体命令见新报告。

# FALCON技能阶段续跑

当前优先级已切换为基础运动预训练与RGB-D技能，最新执行清单是`skill_queue_v26.json`，沿用同一进度账本及独立服务。首先读取[当前真实执行报告](STAGE1_RGBD_EXECUTION_REPORT_ZH.md)及[时间戳快照](STAGE1_RGBD_LIVE_SNAPSHOT.json)。本轮已经完成原演员/upper112配对评价、双Actor联合192次训练及未见配置配对评价；累计真实更新1418。Stage1尚未整体通过，Stage2未实际训练；不是继续等待192训练完成。新结果和剩余ID以outputs中的`PROGRESS_CHECKPOINT.json`为准。

checkpoint192在未见质量/惯量0.97条件触发左踝速度37.64>37rad/s，原FALCON配对条件无保护触发，该候选已隔离；其接触/C/D依赖任务据实延期。V26使用原FALCON＋新自然参考开展4个有界接触/STOP/撤回基线，未向退化候选追加PPO，也不解除Stage2准入。首个普通帘幕基线在撤回阶段触发原近场X手速0.203>0.20m/s，保留失败，其他独立条件继续。该试验有布料变形但未认证接触或全身通行。

V26保留V2质量结果；接触准备检查仅允许单项边缘RMS失配，不新增空场近场速度限制。Stage2仍须实际基础技能＋接触/STOP/撤回全部通过及匹配初始化SHA，C视觉引导对照先于D学习。全局启动上限98、PPO上限1472，余量实时读取账本；V26复用隔离分支未消耗的启动槽，不重置旧账本。不要restart旧失败ID或重启Natural V5采集。视觉源码和官方权重就绪仅表示准备完成，不表示Native相机/图像闭环已验证。

以下V20描述是保留的历史恢复点，不是当前服务状态。新报告可用文末当前报告中的命令只读导出；旧`report_sources_v20`只导出历史结果。

工作目录：`/home/ivy/curtein/round4070-g-5090`。当前是基础运动/接触技能阶段，正式通行性监督采集继续暂停。原Natural V5服务不启动。

```bash
cd /home/ivy/curtein/round4070-g-5090
systemctl --user status sim5090-falcon-skills.service --no-pager -l
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/run_sim5090_falcon_skill_queue.py --status
```

当前V20队列已于2026-11-30 09:30:26（香港时间）结束，服务inactive；不是正在训练。左侧24次后手速失败，右侧续训新增80次、累计checkpoint112后SIGSEGV。计划checkpoint160及其评价未完成。旧清单没有剩余未处置ID，直接start不会恢复未完成的计划训练。

历史独立服务执行`skill_queue_v20.json`。真实进度以
`outputs/round4070_comprehensive_traversability/sim5090_skills_v1/PROGRESS_CHECKPOINT.json`
为准，不以计划迭代数或旧报告估算。V18的512-update基础训练、左右contact32及其45秒评价均已实际完成；没有全身通过。V19空场45秒对照完成，接触试探实际5次更新后手速保护失败；该目录及权重保留且不再使用。V20使用先前安全contact32的演员作为新课程起点，新建critic/optimizer，保留原探索std和下肢冻结，拒绝超KL更新。

V20顺序：左右新候选包络的原演员45秒对照 → 两侧各32次新奖励接触训练及真实checkpoint评价 → 每侧技术评价无失败才继续128次更新及评价。两侧任务隔离，所需checkpoint不存在则不启动依赖任务，失败ID不会自动重试。所有已运行代码的独立快照在`queue_sources_v1`至`queue_sources_v20`，实际执行argv和源哈希已记录。没有运行的任务不能称为完成。

当前增量账本事件10上限：80次启动（包括渲染尝试）、1472次训练迭代；单任务1800秒、单Kit，GPU24GiB/RSS36GiB、剩余内存4GiB/磁盘80GiB保护。V20最多新增10次Native调用、320次更新；不会重置旧账本。渲染额度独立保留，未成功通行不生成成功视频。

在任务边界暂停（不要给原生子进程强制发送SIGKILL）：

```bash
systemctl --user stop --no-block sim5090-falcon-skills.service
systemctl --user list-jobs
```

parent收到SIGTERM后等待当前原生任务按1800秒上限收尾；`deactivating`表示边界等待。仅当后续修复已用新ID登记未执行任务后，才用下面命令启动；当前已结束的V20无任务可自动恢复：

```bash
systemctl --user start sim5090-falcon-skills.service
```

自动服务不依赖Codex会话存活，队列结束不等于技能完成。不要为重跑失败ID反复restart；新增修正必须使用新ID、准确源配置和剩余预算。若注册脚本失败，不启动或重载服务。

查看当前实际任务更新：

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python - <<'PYTHON'
from pathlib import Path
import json
p=Path('outputs/round4070_comprehensive_traversability/sim5090_skills_v1')
s=json.loads((p/'PROGRESS_CHECKPOINT.json').read_text())
print(s['status'],s.get('current_job'),s['remaining_jobs'])
f=p/'queue'/str(s.get('current_job'))/'training_updates.json'
if f.exists():
    updates=json.loads(f.read_text())
    print(updates[-1] if updates else 'No completed update yet')
PYTHON
```

每次迭代的真实模型、critic、本项目optimizer和RNG保存于各run目录；`latest.json`提供实际路径与SHA256。继续同课程时从实际checkpoint恢复本项目优化器，物理仍从新episode开始；不声称恢复官方PPO优化器或PhysX中途状态。新奖励课程显式`weights_only_warmstart`，不得伪称完整优化器续训。

重新导出此版本的实际证据快照：

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python outputs/round4070_comprehensive_traversability/sim5090_skills_v1/report_sources_v20/audit_falcon_contact_nov30.py
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python outputs/round4070_comprehensive_traversability/sim5090_skills_v1/report_sources_v20/update_falcon_skill_continuation_report.py
```

第一项只分析已存在且有summary的真实记录；第二项生成带时间戳的研究快照。没有原始记录的任务仍是NOT_RUN。图和旧视频不冒充当前候选成功证据。现有交互视频`videos/02_right_candidate_recorded_cloth_diagnostic.mp4`显示原策略真实变形、0次全身通过；本次完整解码验证181帧、18.1秒、1080p、10fps。

普通帘幕左右镜像任务仍须重复完成肩部/躯干/骨盆/双腿全身通过、多物理配置稳定性、停止和保留原能力的评价，才可冻结执行器并恢复后续研究。不得以空场能力、reward、手间距或单次偶然结果替代。原始56场景和所有冻结研究证据保留；仅本地scoped commit，不push。

## 本批次最后恢复点

右侧实际checkpoint112（CPU载入及SHA256核验通过）：`outputs/round4070_comprehensive_traversability/sim5090_skills_v1/queue/cloth_right_progressv2_sweep76_160/checkpoint_000112.pt`。累计112包含短训练32和续训80，不是完成160。左侧实际checkpoint24，因近场手速失败停止。两者均未完成新的独立通行评价，不可提升为执行器。余量7次启动、246次训练迭代；旧账本不重置。参见`FINAL_EXECUTION_RESULTS.json`。当前只读检查命令仍有效；先排查具体技术故障，再按新ID从新物理episode续跑，禁止覆盖旧失败目录。
