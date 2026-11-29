# FALCON skill phase recovery

Working directory: `/home/ivy/curtein/round4070-g-5090`.

```bash
systemctl --user status sim5090-falcon-skills.service --no-pager -l
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/run_sim5090_falcon_skill_queue.py --status
tail -f outputs/round4070_comprehensive_traversability/sim5090_skills_v1/official_falcon_native96.log
```

The finite independent service is currently executing `skill_queue_v11.json`.
V1–V10 and every executed source snapshot remain in the same output directory.
V6, V8 and V9 were superseded before their pending changes launched. New physical
configurations or revised executed actions use distinct trial IDs. The runner
selects the highest numbered registered manifest and skips recorded completed IDs;
it never overwrites an interrupted run directory or resets the budget.

`PROGRESS_CHECKPOINT.json` lists real launches, child PID, failures and remaining
jobs. `queue/official_falcon_native96/training_updates.json` lists actual completed
updates. Checkpoints there are named `checkpoint_000001.pt`, etc.; only files
already present have actually been produced. Checkpoint 96 and the following
three evaluations are not considered complete until the real files/results exist.

The current branch starts from the official two-head ONNX, with a new critic,
optimizers and exploration distribution. It does not resume the official PPO
optimizer. Earlier checkpoint160/224 branches remain independent and unpromoted.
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
44 launches (including existing render attempts), 512 actual PPO updates, one Kit,
no automatic retries and 1800 seconds per job. Original research ledgers are untouched.
A global resource failure stops the phase, rather than trying the next task.

For an explicitly new continuation, reuse the saved actor, critic, optimizers and
RNG state but initialize physics at an episode reset. Match these run flags:
`--official-upper-residual --fixed-height --height .8 --episode-s 60
--goal-feedback --goal-integral-feedback --command-speed-scale .7
--sim-velocity-scale .9 --solver-position-iterations 32
--solver-velocity-iterations 8 --perturbation-n 3`.
Pass an existing actual checkpoint with `--checkpoint` and a new `--run-root`;
run under `runtime_environment()` from `run_sim5090_v3_queue.py`. Budget a new
launch before executing. This is recovery guidance, not an extra scheduled trial.
No mid-episode PhysX state restoration is claimed.

The latest report and timestamped evidence are
`FALCON_SKILL_PHASE_REPORT_ZH.md` and `CURRENT_EXECUTION_AUDIT.json`.
The original Natural V5 service remains inactive with autostart disabled.
No Git push is authorized or performed.
