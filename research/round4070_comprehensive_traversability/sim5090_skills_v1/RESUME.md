# FALCON技能阶段续跑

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
