# Round 4070-G BIMANUAL_V1：5090 接手记录

日期：2026-11-11（Asia/Hong_Kong）
适配标识：`STAGE2A_5090`
Git 分支：`codex/round4070-g-5090`
交接基线：`6d5dc91289caebd57cab22131ada7afedc19110f`

GitHub 核对：`origin/codex/round4070-g-comprehensive-traversability` 的本地 tracking ref 与远端 `git ls-remote` 均为 `6d5dc91289caebd57cab22131ada7afedc19110f`；5090 适配工作在独立分支进行。

## 当前结论

5090 已具备启动 Isaac Sim 5.1、创建 SimulationContext、加载 PhysX 和完成有限空场景步进的能力。但 Stage 2A 仍未获授权，当前不能启动 Native USD/布料物理队列；没有任何 Stage 2A 场景被标记为 `USD_AUTHORED`、`PHYSICS_VALID` 或 `PHYSICS_INVALID`。

本记录不修改旧计划、旧 checkpoint、冻结 manifest、`PAUSE.flag`、`PAUSE_G1.flag`、Stage 2A runner 或 worker。所有新的物理数据和后续学习训练均指定由 RTX 5090 产生；4070 仅作为待迁移证据来源。

完整机器可读审计见：
`BIMANUAL_STAGE2A_5090_FINAL_PREFLIGHT_20261111.json`。
旧版环境/迁移快照仍保留在 `BIMANUAL_STAGE2A_5090_ADAPTER_20261111.json`。

## 5090 环境

| 项目 | 5090 实测/记录 |
|---|---|
| OS | Ubuntu 24.04.4 LTS，kernel `6.8.0-139-generic`，x86_64 |
| CPU | AMD Ryzen 9 9950X，16 cores / 32 threads |
| RAM | 46 GiB；审计时约 35 GiB available |
| 磁盘 | `/` 1.8T，总剩余约 1.4T |
| GPU | NVIDIA GeForce RTX 5090，32,607 MiB，compute capability 12.0 |
| Driver | `580.65.06` |
| CUDA / PyTorch | CUDA runtime `12.8`，PyTorch `2.7.0+cu128` |
| Isaac Sim | `5.1.0.0` |
| PhysX | Kit smoke 中加载 `107.3.26` |
| Isaac Lab Python package | `0.48.0` |
| Isaac Lab source | tag `v2.3.1`，commit `5c2ec81cb17532d32f7922dd7fcaae40d123b71a` |

旧 4070 环境报告记录 Isaac Lab `0.54.4`；5090 当前实际 package/source 身份不同，已作为兼容性审查项保留，不能静默宣称两者完全相同。Isaac Sim 仍保持 5.1，未尝试升级到 6.x。

Vulkan 枚举中 AMD 集成 GPU 排在 NVIDIA 之前，但 Kit 实际选择并报告了 RTX 5090。已使用 `CUDA_VISIBLE_DEVICES=0` 和 `--device cuda:0` 完成探针；正式运行前仍要保留设备选择和 GPU telemetry。

## Isaac Lab 兼容性

当前 5090 是 Isaac Lab `0.48.0`，4070 handoff 记录为 `0.54.4`。现有 Builder 顶层导入不依赖 Isaac Lab、Kit、USD 或 Omni；在不写回计划的情况下重新 compose 56 个场景，与已提交 dynamic plans 的语义内容差异为 0，结果为 53 个 `BUILDER_READY`、3 个真实材料缺失。worker 的 Kit 路径实际使用 `AppLauncher`、`SimulationCfg`、`SimulationContext`、`RigidObject/RigidObjectCfg`，这些 0.48.0 本地源符号均存在。

5090 主机没有 4070 的 0.54.4 源树，因而不能伪造逐行 API diff；精确的 0.54.4 runtime 行为仍需在获准 Native USD pilot 中验证。没有升级 Isaac Lab 或 Isaac Sim 6.x，也没有把 offline Builder 兼容性误标成 runtime 兼容性。

## Kit/PhysX 探针

探针目录：`outputs/round4070_comprehensive_traversability/5090_environment_smoke/`

这是独立的空场景能力测试，不是 Stage 2A 运行。结果：

- `AppLauncher` 返回。
- RTX 5090 被 Kit/Warp 识别为 `cuda:0` / `sm_120`。
- PhysX extension `107.3.26` 加载。
- `SimulationContext` 创建、reset 和 5 个 bounded steps 完成。
- 结果文件 `empty_headless/summary.json` 为 `PASS`。
- Kit 的关闭路径出现迟滞；已终止该探针的退出路径，保留启动和步进证据。此项不等同于物理失败，也不等同于 Stage 2A 通过。

该探针没有创建 BIMANUAL Native USD，没有加载布料资产，没有验证 attachment、接触、释放、穿透或 solver failure。

## 证据迁移

已完成字节级迁移并复算 SHA256：

| 输入 | 来源 | 5090 目标 | SHA256 |
|---|---|---|---|
| V5 manifest | `research/round4070_comprehensive_traversability/campaign_manifest_v5.json` | `outputs/round4070_comprehensive_traversability/campaign_manifest_v5.json` | `c311a6aa876bf5bae011148c3df5b6e87d986f16e6197bdb52bb67cfa828b200` |
| FALCON ONNX | `/home/ivy/robotics/runtime_inputs/g1_29dof.onnx` | `external_inputs/falcon/g1_29dof.onnx` | `8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0` |

已另外按 V5 manifest 的运行时路径复制并验证以下冻结契约文件；这些复制不改变 Git 中的源文件：

| 冻结运行时文件 | 目标 SHA256 |
|---|---|
| `outputs/round4070_comprehensive_traversability/g1_action_contract_v2.json` | `c4182e3ec33f0e7c60b9074c1f37bdef3e0dc22e5c86b28d6d43c4679ec01329` |
| `outputs/round4070_comprehensive_traversability/g1_reset_randomization_v1.json` | `ece03e333aaebe83d4072e27c1b64eecee6494ef3d91f49c3cf55ba3e2a373ec` |
| `outputs/round4070_comprehensive_traversability/g1_native_collision_library_v3.json` | `03dfddb9dd026ef461130372fc1d59bc499deb7ada4314bdc2b793f8d0067fa8` |
| `outputs/round4070_comprehensive_traversability/g1_native_geometry_validation_v2.json` | `a276297dd4f5d3e37312aeb37b074e2e7e69b435495bc5749db7a7a578ee4782` |

这四个冻结证据文件内部仍保留 Windows `C:\Robotics\...` USD 路径和 Win PhysX module provenance。它们是历史证据 metadata，不是已认证的 Linux runtime asset；5090 后续 G1 必须通过独立 machine-adapter/config 解析，不能原地改写这些文件。任何改写都要重新计算 hash 并重新审批。

ONNX 未加入 Git。旧 Windows 绝对路径未写入新配置；目标路径是独立的 5090 本地路径。

以下输入在 5090 工作区未发现，未创建替代物：

- `outputs/round4070_comprehensive_traversability/PAUSE.flag`
- `outputs/round4070_comprehensive_traversability/PAUSE_G1.flag`
- project owner 签名证据
- independent safety reviewer 签名证据

审批模板本身不是签名证据。两枚 pause 文件必须从 4070 或可信安全存储以原始字节传输，并分别复算冻结 SHA256；空文件、复制模板或重新生成内容均不合格。

### Raw/Checkpoint 迁移盘点

审计器同时检查了 manifest、`G1_LAUNCH_LEDGER.json`、`PROBE_HISTORY_AUDIT.json`、学习结果表中的路径引用和 `outputs/` 实际目录，结果写入机器可读报告的 `migration.inventory`：

| 项目 | 结果 |
|---|---|
| Git 中的冻结合同/索引/阶段 checkpoint | 16 个 tracked source 存在，已记录各自 SHA256；这不等于 raw 已迁移 |
| 历史 launch/raw 索引引用 | 21 个引用，5090 本地存在 0 个；旧恢复记录中的“19 个缺失”是历史摘要，不能覆盖当前 manifest/ledger 的 21 个唯一路径 |
| 历史 episode `.npz` | 4 个引用，存在 0 个 |
| 旧学习结果引用的 checkpoint | 65 个 `checkpoint.pt` 引用，存在 0 个；没有发现可绑定本轮 campaign provenance 的 `.pt/.pth/.ckpt` |
| `configs_v5/`、`plans_v5/`、`trials/`、`dataset/` | 当前 5090 输出根不存在 |
| V6 replay/native certification | 2 个声明的安全证据文件缺失，仍保持 V6 `NO_GO` |

因此旧训练结果表、旧 Windows 路径和工作区中其他研究的 checkpoint 都不迁入本轮，也不作为新的 FALCON 或学习初始化。历史 raw trial 可按后续训练需要分批安全传输；每个文件必须先取得来源、原始 SHA256 和 campaign 绑定，再放入对应的 ignored output 目录。当前 5090 仅有上述 6 组 exact migration，未伪造任何 raw episode、暂停文件、签名或安全证据。

## Frozen hash 与 5090 适配审计

最终机器可读记录：
`BIMANUAL_STAGE2A_5090_FINAL_PREFLIGHT_20261111.json`。

旧 4070 证据没有被改写。四个 source hash 的 raw LF 值与冻结值不同，但逐个 LF->CRLF 后精确命中；8 个 scene plan 也全部 CRLF 精确命中，路径分隔符只在 5090 适配器内存解析时规范化。旧 approval 的 master-plan SHA 同样精确命中冻结计划的 CRLF 还原值。这个差异是跨系统字节/路径问题，不是代码或物理阈值差异。

5090 适配器不修改旧文件，而绑定当前 Linux 原始字节：

| 组件 | 5090 SHA256 |
|---|---|
| `BIMANUAL_STAGE2A_5090_EXECUTION_PLAN_20261111.json` | `07bd87b6f567e194f466dac7def638a1130f41397d0926f7c38fc37a923d3f81` |
| `run_bimanual_kit_physics_only_5090.py` | `568a75c12b7e5b62406a98bc1700749c50c87c27185297d2fdd6605d6e7ee51d` |
| `bimanual_stage2_kit_physics_worker_5090.py` | `10cdff7ec16f9b5aa29647058de55620f823d1f89eda5f84e6c0949d27531fd8` |
| `BIMANUAL_STAGE2A_5090_DOOR_CONTRACT_20261111.json` | `bf313f63f6a612fa03966e0f573f06f463a0a5665cea58cdbbed810a482359f3` |
| `BIMANUAL_STAGE2A_5090_AUTHORIZATION_20261111.json` | `6d45d22e3f20e21eeb4ae79eefda97be1cddcd2aa85a8508b42e95a35a362c1f` |
| `bimanual_video_capture_5090.py` | `4afb2a0f0baa654539c5de6237da156af56d8ed7e66a9729103071a19cc23e3e` |

最终 preflight 已验证：5090 source hashes 全部匹配、8 个 scene plan 全部匹配、door asset/plan 与新 contract 全部匹配、授权记录与新 plan/runner/worker 全部匹配。旧 V5/V6 证据、状态含义和 `7168 MiB` 资源门槛未被覆盖。

## 5090 Runner 适配规则

- 使用版本化的 `run_bimanual_kit_physics_only_5090.py` 和 `bimanual_stage2_kit_physics_worker_5090.py`；旧 4070 runner/worker 保持原样，物理逻辑仅做路径、计划绑定和进程门禁适配。
- worker 由 `sys.executable` 启动，因此正式命令必须使用 `/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python`。
- `cuda:0`、单进程、单场景、串行队列保持不变。
- 计划中和 Runner 中的 `7168 MiB` GPU stop threshold 仍是冻结的有效门槛；没有因为 5090 显存增加而静默放宽，也没有应用新的 5090 threshold。任何改动都需要新 hash 和新审批。
- Stage 2A 输出根保持：`outputs/round4070_comprehensive_traversability/physics_diagnostics/bimanual_v1_kit_physics_stage2_20261109`。
- 正式队列前强制运行 `BI_A01_BASIC_CLOTH` / seed `4070701` 的 `--pilot-only`；必须保存并重开 Native USD、完成 attachment/schema、接触、释放、reset、资源 telemetry 等检查后，才允许继续剩余 23 次。pilot 不改变 `PHYSICS_VALID` 对 PhysX RNG 未验证的旧语义。
- 5090 的物理采集、Domain Randomization、G1 双手同步采集和后续 E1/GRU/TS2Vec/Matched SupCon 训练均串行归属 5090；在 Stage 2A、Stage 2B 和正式 G1 准入前，不启动后续任务。

## RGB 诊断录制

独立模块：`scripts/round4070_g/bimanual_video_capture_5090.py`。它只接收已获准 Kit 渲染帧，输出 `front.mp4`、`side.mp4`、`hand_closeup.mp4` 和帧质量 manifest；不调用仿真步进，不改变物理评价 telemetry。当前已通过本地 MP4 编码、解码帧数和黑帧回归；真实 Kit RGB 测试仍需把 bounded render scope 纳入授权后执行。

## PhysX RNG 与复现性

当前 Stage 2A worker 明确记录 Python、NumPy 和 Torch seed，并生成初始 probe/free-node 扰动签名；它没有设置或验证 PhysX 内部 RNG。当前 5090 的 Isaac Lab 源码提供 `enable_enhanced_determinism`，并把它映射为 PhysX scene 属性，但旧 worker 的 `SimulationCfg` 没有启用该选项。Isaac Lab 的环境 `seed` 方法也主要设置 Replicator、Python、NumPy、Torch、CUDA 和 Warp 状态，不能被本记录解释为已取得可审计的 PhysX 内部 RNG 句柄。

因此：

1. `4070701/4070702/4070703` 继续表示不同、可复现的初始条件扰动和独立进程/舞台重复，不宣称三个独立 PhysX 内部随机种子。
2. 每次运行必须保存初始状态签名、场景和 USD hash、solver/迭代次数、`dt`、PhysX/Isaac/驱动/硬件身份、完整资源 telemetry、失败原因和所有物理门禁结果。
3. 对布料等柔性体，跨运行比较应报告行为稳定性、阈值裕量、接触/释放事件一致性和异常率；不同初始条件下的结果可以作为物理鲁棒性证据，但不能升级旧协议的 `PHYSICS_VALID` 语义。
4. 若未来发现可支持且可独立验证的 PhysX seed 接口，应新建版本化协议修订、更新准确源 hash、重新审批后再考虑改变标签语义；当前不做此修改。

官方依据包括 PhysX Determinism 文档和 Isaac Lab Reproducibility 文档：同硬件、版本、场景和步进条件对刚体/关节体可获得确定性支持；PhysX 当前不对包含 cloth/soft body 的 non-rigid 场景保证确定性，并提示 GPU 调度和浮点顺序会造成差异。该限制与本项目保留物理稳定性证据、但不伪造形式化 RNG 独立性的处理一致。

## Stage 2B 与学习阶段

仍保持：

- `PAUSE.flag` 和 `PAUSE_G1.flag` 必须存在且 hash 正确。
- V6：`NO_GO_FOR_FORMAL_G1_COLLECTION`。
- native hand collider 的 live `PxConvexMesh` 认证未完成。
- STOP/retract、双手协调停止、站立与探测安全、FALCON 接口均未获得独立批准。
- 尚未创建新的双手 episode，尚未启动 E1、GRU、TS2Vec、Matched SupCon 或任何 PPO 训练。
- 既有单手历史不会拼接成双手数据；正式采集仅使用 5090 上新的同步左右手与身体时序，并保留独立物理配置划分和 `LABEL_UNKNOWN`。

## 唯一待人工事项

只剩一项 Stage 2A 人工动作：

1. 通过可信安全通道提供两枚原始 `PAUSE` 文件及可追溯安全证据；5090 将按冻结 SHA256 验证，不接受重建文件。
2. 项目负责人和独立安全审查者在 `BIMANUAL_STAGE2A_5090_AUTHORIZATION_20261111.json` 中对精确 plan/runner/worker/door hash、24-run 范围、`7168 MiB` 门槛、pause 保留、仅 Stage 2A、不含 G1/action、pilot gate 和 PhysX RNG 未验证限制签字。

这两步属于同一份授权包；当前尚未获得。Stage 2B/G1 安全准入仍然独立，不因 Stage 2A 授权自动解除。

## 续跑命令

只读 5090 最终适配审计（当前会以阻塞状态退出码 `2`）：

```bash
cd /home/ivy/curtein/round4070-g-5090
ENV=/home/ivy/miniconda3/envs/falcon_isaaclab
"$ENV/bin/python" scripts/round4070_g/audit_stage2a_5090.py \
  --root "$PWD" \
  --python "$ENV/bin/python" \
  --falcon "$PWD/external_inputs/falcon/g1_29dof.onnx" \
  --smoke-root "$PWD/outputs/round4070_comprehensive_traversability/5090_environment_smoke" \
  --output "$PWD/research/round4070_comprehensive_traversability/BIMANUAL_STAGE2A_5090_FINAL_PREFLIGHT_20261111.json"
```

只读 Runner preflight（不启动 Kit）：

```bash
cd /home/ivy/curtein/round4070-g-5090
ENV=/home/ivy/miniconda3/envs/falcon_isaaclab
CUDA_VISIBLE_DEVICES=0 "$ENV/bin/python" scripts/round4070_g/run_bimanual_kit_physics_only_5090.py \
  --root "$PWD"
```

只有两枚 pause 文件、安全证据和两方签字已按上述新 5090 bundle 落盘，且 preflight 返回 ready 后，才允许先运行 pilot：

```bash
cd /home/ivy/curtein/round4070-g-5090
ENV=/home/ivy/miniconda3/envs/falcon_isaaclab
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 "$ENV/bin/python" \
  scripts/round4070_g/run_bimanual_kit_physics_only_5090.py \
  --execute --pilot-only --root "$PWD"
```

pilot 通过独立复核后，再去掉 `--pilot-only` 继续已有 24-run 队列。当前不得执行上述执行命令。所有输出、Native USD、日志、配置 hash、物理步进状态和失败原因必须写入新的 Stage 2A 输出根；大型 raw trial 和 ONNX 不提交 Git。
