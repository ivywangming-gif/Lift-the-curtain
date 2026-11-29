# FALCON skill phase recovery

Working directory: `/home/ivy/curtein/round4070-g-5090`.

```bash
systemctl --user status sim5090-falcon-skills.service --no-pager -l
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/run_sim5090_falcon_skill_queue.py --status
tail -f outputs/round4070_comprehensive_traversability/sim5090_skills_v1/opening_balance_rate1_256.log
```

The finite independent service is currently executing `skill_queue_v18.json`.
V1–V17 and every executed source snapshot remain in the same output directory.
V6, V8 and V9 were superseded before their pending changes launched. New physical
configurations or revised executed actions use distinct trial IDs. The runner
selects the highest numbered registered manifest and skips recorded completed IDs;
it never overwrites an interrupted run directory or resets the budget.

`PROGRESS_CHECKPOINT.json` lists real launches, child PID, failures and remaining
jobs. `queue/opening_balance_rate1_256/training_updates.json` lists actual completed
updates. Checkpoints there are named `checkpoint_000001.pt`, etc.; only files
already present have actually been produced. The prior official96 and opening-pose112 runs have actually completed. Current
opening_balance checkpoints256/512 and contact checkpoints32 are not considered
complete until their actual files/results exist.

The current opening_balance branch starts from the official two-head ONNX, with a new critic,
optimizers and exploration distribution. It does not resume the official PPO
optimizer. Earlier checkpoint160/224/official96/opening112 branches remain independent and unpromoted.
No traversability model or formal supervision queue runs here.

Pause at a job boundary:

```bash
systemctl --user stop sim5090-falcon-skills.service
```

Resume registered, unexecuted tasks after checking state:

```bash
systemctl --user start sim5090-falcon-skills.service
```

Do not repeatedly start the service to retry a failed trial: failed records are
preserved and skipped. A new continuation must have a new ID, source/config
record and an available launch/update budget. The phase ledger currently permits
68 launches (including existing render attempts), 1152 actual PPO updates, one Kit,
no automatic retries and 1800 seconds per job. Original research ledgers are untouched.
A global resource failure stops the phase, rather than trying the next task.

For an explicitly new continuation, reuse the saved actor, critic, optimizers and
RNG state but initialize physics at an episode reset. Match these run flags:
`--official-upper-residual --fixed-height --height .8 --episode-s 60
--goal-feedback --goal-integral-feedback --command-speed-scale .7
--sim-velocity-scale .9 --solver-position-iterations 32
--solver-velocity-iterations 8 --perturbation-n 3
--initial-pose outputs/round4070_comprehensive_traversability/sim5090_skills_v1/stable_stance_t11p5_v1.json
--arm-task mirrored_opening --upper-target-rate 1.0 --adaptive-actor-lr
--hand-speed-penalty 30 --normal-hand-speed-penalty 80
--velocity-tracking-weight 6 --velocity-tracking-scale .0009`.
Pass an existing actual checkpoint with `--checkpoint` and a new `--run-root`;
run under `runtime_environment()` from `run_sim5090_v3_queue.py`. Budget a new
launch before executing. This is recovery guidance, not an extra scheduled trial.
No mid-episode PhysX state restoration is claimed.

The latest report and timestamped evidence are
`FALCON_SKILL_PHASE_REPORT_ZH.md` and `CURRENT_EXECUTION_AUDIT.json`.
The original Natural V5 service remains inactive with autostart disabled.
No Git push is authorized or performed.

Current finite service ordering: finish the already running `opening_balance_rate1_256`
job, then at a task boundary reload V18 to execute independently admitted right/left
ordinary-cloth contact PPO32 pilots and their actual-checkpoint evaluations, then
finish the remaining motion training/evaluations. Each contact pilot starts from
the original official actor with its lower actor frozen, uses a specified candidate
side, and preserves the same physical guards. No candidate is certified yet.

Recorded stable stance is a separately versioned curriculum initial state; x/y
relocation happens only at a new episode reset. Current legal frame is repeated
for five-frame history warm start. This is not a continuous approach trial,
original latent history restoration, or PhysX mid-state restore.

The new verified interaction clip is
`videos/02_right_candidate_recorded_cloth_diagnostic.mp4` under the phase output
directory. Its outcome is TASK_NOT_COMPLETED, zero full-body passes; exact native
robot and cloth timestamps match. Do not reinterpret it as a passage video.

At this snapshot systemd has a boundary restart pending to load V18. Its
`deactivating (stop-sigterm)` status refers to the queue parent waiting for its
already running native child, not a killed training episode. Check the live
child and training_updates.json, then `systemctl --user list-jobs` for the
registered restart. TimeoutStopSec is1950s and each native task is bounded1800s.
The manager restart proceeds without the Codex shell remaining attached.
