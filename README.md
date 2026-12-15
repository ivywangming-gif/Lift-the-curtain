# R2-M 算法交接 · 2026-12-15

本分支独立于 Native 开发历史。Windows 负责因果算法、时钟对照、误判和早停机会分析。5090 保留 Native 物理、RGB-D、导航、随机化及独立校准。源工作区基线 `27799360d196ff16c6d48719406517c07ae6dbd5`，另含当时工作树中实际执行的代码。逐文件身份以 `SHA256SUMS` 和各次 `registration.json` 为准。

## Windows 复现

推荐短路径与 Python 3.11。重放和训练只用 CPU，无需 Isaac、USD、显卡、FALCON 权重或全部工程。数据由原始记录导出，保留文件字节，路径在载入时映射。直接在 PowerShell 执行以下命令。`unpack` 自动验证并合并 `volumes` 内的分卷，校验 ZIP 及每个文件，解压到 `data`。

```powershell
git clone --single-branch -b codex/r2m-algorithm-handover-20261215 https://github.com/ivywangming-gif/Lift-the-curtain.git r2m
Set-Location r2m
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==1.26.0 scipy==1.15.3 torch==2.7.0
.\.venv\Scripts\python.exe -I r2m_cpu.py unpack
.\.venv\Scripts\python.exe -I r2m_cpu.py rebuild
.\.venv\Scripts\python.exe -I r2m_cpu.py train --out run01
```

离线备份保留轻量代码提交 `90c0c090ab8cb478ff5bc08a0e1de3a3e3d25104` 的独立 bundle 和相同原始 ZIP。核对外部 `SHA256SUMS` 后，将克隆命令的远端地址换成 `R2M_ALGORITHM_20261215.bundle`，在 `unpack` 命令后加 `--archive ..\R2M_ALGORITHM_DATA_20261215.zip` 即可。

`verify` 只校验数据，`replay` 只复核首轮在线和匹配样本，`rebuild` 另从 200 Hz 重建两种时钟。`train` 在新目录运行原始 `v3_train.py`。数据另存时加 `--data`。已在 Linux Python 3.11 隔离进程用 CPU 验证，Windows 尚未实机运行。原训练脚本与 Native 依赖均保留在 `source`。`cpu` 只提供文件读写和从原源码抽取的 FK、表格函数。Native 审核脚本供查阅，跨平台执行使用 `r2m_cpu.py`。

## 数据边界

- `registry/COUPLED_V3_SUPERVISION_CANONICAL_PORTABLE_V1_20261214.json` 是未改字节的 canonical，SHA-256 `5c1abdf78ba8ff44b1438d8d0aa55b7b106fe62d642a98a353d6affa96fe3bbf`。使用 `eligible` 及 `usable`，共 145 条、49 P、96 B、30 家族。`registry/splits.json` 含 119 Train、26 Validation 及 24/6 家族分配。另有 V1 独立工程校准 3 家族。V2 只发布规则、原登记哈希和留出数量。隐藏分配、观测、分数、验证结果和正式测试不在本包。
- `data/episodes/<ID>` 含原 241 维 `20hz.npz`、`200hz/index.json` 与完整合法原始分块，145 条共 576128 个物理样本。只取实际 ADVANCE/HOLD 且不晚于各自 cutoff。保留后续记录供事件核对，禁用未来样本。`effective_scene.json` 仅供家族和离线监督核验。P 用匹配独立全身通行证明 `passage`，B 用 `seal.usd` 及 canonical 封闭证明。`registry/windows` 保留 Windows 交接原始及可移植哈希映射。未附整个物理场景依赖及几何录像。
- `training/r2m_dev.pt` 是实际运行的 195457 参数开发检查点，SHA-256 `405040fb4a48f1c541671f89ef4341a5ea415e6a9f11eb55802813d0527e138d`。`source/sim5090_expa_r5_models.py` 的 `make_model` 创建模型。`training` 保留归一化来源、逐时刻分数、匹配表、BCE 及排除项。Train 有 115 条、169 个匹配时刻参与损失，Validation 有 24 条、36 个匹配时刻。几何筛选只能用于离线监督分析。不得以匹配时刻的准确率替代全过程评估。
- `early20` 和 `clock50` 保存规则、普通 GRU、R2-M 的实际开发对照与检查点。`data/clock50/histories_50hz` 是从 200 Hz 每 4 步重建的独立输入。20 Hz 为每 10 步，正式部署协议未变。场景、隐藏距离、标签、物理家族、root 真值、未来持续时间和保护事件均禁止作为模型特征。
- `source/v3_pointgoal_policy.py` 与 `source/v3_pointgoal_drop.py` 为实际策略。V1 在第 21 帧起 P 分数低于 0.15 判 B，第 91 帧起连续 5 帧高于 0.95 判 P。V2 另允许从第 21 帧起在 3 帧前高于 0.97 且下降超过 0.08 时判 B。V2 用过 V1 开发记录，不能以首轮回放声称独立泛化。`registry` 保留 V1 登记、工程证书和 V2 冻结算法登记摘录。V2 原登记 SHA-256 `74b5d1f35306fafd8f42a1ee0f6b376bd587bd63e80ced3c3e98556ee93a7ef3`。

## 首轮在线与核验

`online/summary.json` 汇总 S0 至 S9 的实际决策与保护。S0 无探测，其他九项的 `pointgoal_r2m.json` 记录逐帧概率、首次阈值、执行步及延迟。`core_trial_result.json` 给出 cutoff 和逐手保护事件。`standing_result.json` 及 `experiment_b.json` 给出撤回、分支、地图和规划时间。`r2m_online_replay.csv` 与 `.json` 逐步对照，`data/online` 提供同一任务的合法原观测。按 5 ms 物理步核算，以 `applied` 和实际 `R2M_*` 动作为准。S1、S2、S7、S8、S9 共 5 次模型 P，S3 至 S6 均为保护卸载后 U。实际模型 B 为 0。未执行阈值、保护、超时和绕行均不能算作模型成功早停。

Linux 隔离验证已复核 3499 个数据文件。718 个在线时刻最大概率差 0。重建 7247 帧 20 Hz 和 17969 帧 50 Hz，最大特征差均为 0。CPU 原脚本复训 30 轮后 30 个状态张量完全一致，`loss.csv`、`scores.csv`、`equal_time_pairs.csv` 哈希一致。复训 checkpoint 保存了重定位后的 manifest 哈希，文件字节与交付权重有差异。离线校准不能代替新的独立物理验证。
