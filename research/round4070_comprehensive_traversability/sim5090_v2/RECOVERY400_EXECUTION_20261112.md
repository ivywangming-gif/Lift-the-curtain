# Recovery400 execution record

This is a continuation of sim5090_v2, not a completed 400-episode experiment.
The owner instructed continued pure-software collection and local commits; no
new administrative approval or Git push is required.

The 138-episode stop came from two exhausted seed=1 queues: DR01 submitted 20
jobs (14 complete labels), and DR02 submitted four jobs (three complete).
Their 400-episode argument was a stopping ceiling, not a queue generator.
The original budgets were not exhausted: 20/400 and 4/80 launch records existed.
Individual invalid configurations had been quarantined; no global resource
stop explained that batch ending.

The first continuation milestone is 143 complete episodes, 43 physical groups,
103 overall PASSABLE, 40 overall BLOCKED and seven asymmetric episodes.
Five newly complete episodes at this milestone are:

- `paired_dr01_wall_s2_dr1`: both BLOCKED.
- `paired_mirror200_left_s1_recovery1`: left BLOCKED, right PASSABLE.
- `paired_mirror225_left_s1_recovery1`: left BLOCKED, right PASSABLE.
- `paired_finiteboard410_right_s1_rigidrecovery1`: left PASSABLE, right BLOCKED.
- `paired_finiteboard410_left_s1_rigidrecovery1`: left BLOCKED, right PASSABLE.

These labels come from both actual frozen candidate actions and independent
physics audits. Raw parent statuses, including contact-test-incomplete statuses,
are retained. Native closed-corridor certificates have their separately scoped
versioned labels; controller refusal alone remains UNKNOWN. Failed joint-speed
or cloth-geometry conditions remain quarantined, not relabeled negative.

`RECOVERY400_INCREMENT_V1.json` records a separate maximum of 400 new starts.
V2 adds finite A02 rigid geometry alternatives under that same counter, without
increasing or resetting it. The original DR400/DR80 and historical V5/V6 ledgers
remain separate. Planned alternatives are not launched trials. The raw manifest
and each launch log pin exact sources. Old runner bytes remain in queue_sources.
Two supervisor startup errors (a source path and Python global declaration) were
fixed before the new worker started; they were not additional physics starts.

New finite rigid geometry uses the existing native A02 Builder and the unchanged
100 mm bilateral probe, FALCON, STOP/retract, V3.5 actions and physical limits.
The new provenance auditor explicitly scopes reuse of the existing finite-wall
certificate to this new rigid geometry; the original B-family builder is not
claimed to have created it. Nine closed native stages were independently reopened
in recovery_native_reopen02.json. Attribute readback is separate from physical
acceptance; known CPU resolver/visual warnings are retained.

The old 16 external configurations already informed screening. New test roles
are reserved in immutable recovery manifests before model inference. For the
400-episode cohort, candidates are selected using Validation at Calibration-chosen
thresholds; reserved Test is confirmation only. Earlier inspected test groups
become development/training data under the new cohort version. The previous 155
jobs remain the 121-episode result; no 400-episode fit has run at this milestone.

Latest actual counts, active run, quarantines and budget use are in
`PROGRESS_CHECKPOINT.json` and raw `recovery400_state_v2.json`. Resume from this
working directory with:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u \
  scripts/round4070_g/run_sim5090_recovery400.py --manifest-version 2
```

Existing raw episode directories are never relaunched. On a stop signal the
supervisor finishes the active physical run and audits, checkpoints the remaining
queue, and launches nothing further. A queue ending below the target is explicitly
incomplete, not research completion.

## Live service handover

At handover there are 151 complete episodes, 50 physical configurations, P/B
103/48 and seven asymmetric episodes. Relative to raw_evidence_checkpoint01,
20 new physical processes have closed: 13 complete labels (nine BLOCKED, four
PASSABLE), seven incomplete/invalid outcomes. The 21st new process is active;
these launch counts exclude revalidation of previously completed directories.
The baseline138 stop was queue exhaustion, not a global resource or budget stop.

The running user service is `round4070-g-recovery400.service`. It is linked to
the checked-in service file; it does not require the Codex process to remain open.
It is not enabled for automatic boot, and this user's linger setting is off.
Host reboot or logout requires starting it again. It executes the same pinned
recovery manifest, independently checks every episode, then freezes the enlarged
cohort and runs all155 M0-M6/view/initialization combinations sequentially.
The target remains at least400 complete labels, each overall class at least120,
and at least eight newly reserved valid physical test configurations. No new
400-episode training has occurred at this handover milestone.

```bash
systemctl --user status round4070-g-recovery400.service --no-pager
systemctl --user start round4070-g-recovery400.service
systemctl --user stop round4070-g-recovery400.service
```

`start` on the active unit does not launch another copy. `stop` asks the supervisor
to finish the active physical episode and its audits before stopping. Its stop
hook runs the full actual-results reporter and writes a new immutable raw SHA256
index. Runtime output is in `outputs/round4070_comprehensive_traversability/`
`sim5090_v2/logs/recovery400_service.log`. The checkpoint includes a separate
timestamp for fields last rebuilt by the full reporter; live counts, groups,
quarantines, budgets and remaining queue update at each episode boundary.

The inherited mesh:v2 and pleat/stretch:tracev2 quarantines were corrected using
their existing six complete audited repetitions each. Old crashed versions stay
invalid; any new failure in a repaired namespace quarantines it again. Historical
raw files, frozen probe/FALCON/E1 and old cohort01 are unchanged.
