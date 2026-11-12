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

## Continued execution and observed information limit

At 2026-11-12T05:18:14Z the live checkpoint contains 165 complete episodes,
61 physical configurations, overall P/B 114/51 and 18 asymmetric episodes.
This is 27 additional complete episodes since the 138-episode baseline, still
235 below the collection target. The complete labels cover 15 nonempty scene
IDs and the EMPTY reference. Configuration count is not scene-matrix coverage.
No new 400-cohort training has run; the earlier 155 jobs use the old cohort121.

The far finite A02 fixtures exposed a reproducible information limitation:
their seed=1 causal probe histories were byte-identical although the subsequent
legal left/right actions gave opposite labels. Physical validity and label
validity are retained; these are no-contact controls, not evidence that the
frozen history can distinguish sides. The 162-episode audit found six conflicting
history cells containing 40 episodes. It changes neither labels nor inputs.
Different histories likewise do not, by themselves, prove useful information.

Manifest V3 preserves V1/V2, inherits their completed records and quarantines,
and adds 120 closer A02 alternatives under the same incremental 400-start ledger.
The original DR400/DR80 counters are not reset. Further far rigid repetitions
are deferred explicitly. New static planes 0.376--0.381 m are actual geometry
changes; the probe, FALCON, STOP/retract, observation cutoff, followups and
acceptance checks are unchanged. Roles were reserved before model inference.
The V3 raw manifest SHA256 is
`33d42f2954196b10be87ebd9bd840e30e5b08a00c01d3da8a952cf8141cd9ac4`.

`paired_nearboard376_right_s1_rigidrecovery2` actually completed Kit/PhysX,
native hand contact, coordinated STOP, verified bilateral return and both legal
actions. Independent labels are left PASSABLE, right BLOCKED. Its raw process
took 108.86 seconds. The native sensor logged 251 contact/proximity records;
three exceeded the frozen 0.05 N force threshold. First positive force was at
step2410, whereas the common history ended at step2400, about 50 ms earlier.
Therefore this run does not establish direct contact force inside the frozen
model window. Contact truth remains diagnostic-only. The separately saved
observability audit records exact-history conflicts and native rigid-contact
timing without claiming that absent rigid-force records imply absent cloth or
proprioceptive information. No cutoff is moved to improve results.

The corresponding left fixtures at 0.376 and 0.377 m retained left UNKNOWN and
right PASSABLE; they are excluded from complete supervised counts and isolated
from further collection. Contact refusal is not converted to BLOCKED. Other
independent profiles continue. New no-contact controls defer their repetitions.

Thirty closed new native stages, including the first four closer fixtures, were
reopened in `outputs/round4070_comprehensive_traversability/sim5090_v2/`
`recovery_native_reopen04.json`; geometry bounds and all39 robot bodies were
checked. Readback SHA256 is
`21f5e018a96cbc9b37a254978857645405971aa8760d79f29a3f96dcc50e0295`.
This attribute check is separate from physical acceptance; resolver/visual
warnings remain in the readback log.

The graceful V2 stop also produced an immutable raw index covering 32,046 files
and 68,715,574,444 logical bytes through that closed checkpoint:
`raw_evidence_recovery_20261112T050222Z.json`, SHA256
`206e96e2dfcbb708cba4a0da1ff0a10295c87c1ebb85c514ccca542011d56811`.
All indexed bytes were reverified, including 1,691 historical V1 files with
zero changes. Later V3 runs retain their individual outcome/history/source
hashes; the service stop hook will append another full index. Raw files stay
outside Git.

Current service execution uses V3. It continues actual collection and only then
freezes the enlarged group split, audits observability and runs the existing
155 M0--M6/view/initialization combinations. Validation selects candidates at
Calibration-chosen thresholds; new Test configurations remain confirmation.

```bash
systemctl --user status round4070-g-recovery400.service --no-pager
systemctl --user start round4070-g-recovery400.service
```

The exact direct resume command, when the service is inactive, is:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u \
  scripts/round4070_g/run_sim5090_recovery400.py --manifest-version 3
```

Earlier sections are dated milestones. The live checkpoint and V3 raw state
hold subsequent actual counts, source hashes, active jobs and remaining work.

## V4 negative priority and training compatibility

The V3 geometry check reached 170 complete episodes, 66 configurations,
P/B119/51 and 23 asymmetric episodes. Closer rigid fixtures also produced
identical histories before some post-cutoff contacts. V4 therefore retains all
rigid labels/controls but defers their unlaunched repetitions, and prioritizes
eligible existing hidden-wall tasks until BLOCKED reaches120. It then resumes
the existing order. No jobs or startup budget are added by V4. Its manifest
SHA256 is `ab988ef33282b0dd94d6b437a11b44cb1466971659890b9f1171b8155e56d93c`.
The latest execution entry is now:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u \
  scripts/round4070_g/run_sim5090_recovery400.py --manifest-version 4
```

Another actual compatibility check found two complete histories of401 samples
among171 complete exports; the others had400. Both lengths satisfy the frozen
200Hz, at-most2s observation contract. The original training entry requires
equal lengths and would fail on this cohort. It is retained unchanged.
`train_sim5090_screening_v2.py` preserves every real sample and the original
M0--M6 architectures, budgets, seeds and views. GRU uses packed actual lengths;
the unchanged CNN runs on each actual length before output padding, so GroupNorm
never sees padding. Pooling, contrastive candidates, predictions and time
permutations use actual lengths. E1 continues using original unpadded arrays.
Equal-length loss and CNN outputs match the original implementation. Seven
focused length/observation checks pass, including padding invariance and finite
gradients; all171 actual exports loaded with their original sample counts and
all five views excluded padded samples. No new model fit is claimed by this check.

The read-only audit of old cohort121 found six test episodes whose exact history
tensors also occur in development splits. This does not change the frozen old
results or labels, but narrows their interpretation. The new frozen cohort audit
will explicitly report cross-split tensor equivalence in addition to physical
configuration separation. Ambiguous or previously seen histories are not
silently dropped or moved between roles to improve scores.

After the training compatibility repair, V4 resumed actual Kit collection at
172 complete episodes, 66 physical configurations, P/B119/53 and23 asymmetric
episodes. `paired_confirm235_wall_s2_recovery1` was launched by the live user
service after the completed `confirm195` and `confirm215` seed2 runs each added
a fully audited both-BLOCKED episode. Pinned sources were rechecked after resume.
No new400-cohort model result exists. Remaining gaps at this checkpoint are
228 complete episodes, one PASSABLE and67 BLOCKED to the class minima.

The closed172 checkpoint raw index is
`raw_evidence_recovery_20261112T054023Z.json`, SHA256
`e7ff85f52e732b9070ec35ff29f194a9958bfbda2803cef27eee2a02e1b22f04`:
34,139 files, 69,933,736,936 logical bytes, all reverified, with the1691 historical
V1 files unchanged. The later observability snapshot records172 episodes,
133 distinct float32 legal-history tensors and44 episodes in six conflicting
history cells. These are empirical ambiguity diagnostics, not population-risk
estimates. Rigid-contact timing reports eight episodes whose first positive
probe force occurs after the frozen cutoff; deformable feedback is not measured
by that rigid contact counter.

Implementation commit `d723c97` preserves the original trainer and frozen physical
sources. The new trainer source SHA256 is
`a8ca596d3e58cacab78e3f1de08343b03194e08e7f4ab51b1402d171d9fa9c00`.
The service remains a user service without boot enablement/linger; after host
reboot or logout, start the same service to resume its real remaining queue.
No Git push was performed.

## Closed236 checkpoint and actual ankle-velocity replays

Continued V4 collection reached234 complete supervised episodes:153 PASSABLE,
81 BLOCKED,73 physical configurations and25 asymmetric episodes. All eligible
hidden-wall profiles had by then been quarantined after UNKNOWN or actual
followup joint-velocity stops. Continuing only the remaining positive jobs
could not satisfy the BLOCKED minimum. This was a technical/qualification
shortfall, not launch-budget exhaustion or research completion.

Thirteen newly recorded velocity failures all involved the right ankle roll
joint. The preceding sample was below1rad/s, followed by a one-step spike above
the frozen37rad/s limit plus its0.01rad/s audit tolerance. Old failed runs stay
invalid. No velocity, torque, position, penetration or stability limit changed.

The installed PhysX107.3.26 bundle documents the contact-last scene option added
in107.3.24, and the installed IsaacLab exposes it. NVIDIA's107.3
[solver-order documentation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/articulation_stability_guide.html#articulation-solver-order)
states that this order enforces maximum joint velocity last. The independent
`sim5090_g1_solver_order_v1.py` entry tested this single numerical change with
the exact existing probe, FALCON, STOP/retract, followup,200Hz clock and8/4
robot solver iterations. The Native USD flag and source bytes are audited.

Three actual paired replays of previously failed initial conditions completed:

| Original physical fixture and IC seed | New independently audited outcome |
| --- | --- |
| confirm195_wall,7 | Both BLOCKED; complete export |
| confirm215_wall,6 | Left BLOCKED, right UNKNOWN; excluded from complete count |
| confirm305_wall,3 | Both BLOCKED; complete export |

All six new branches completed4200 followup physics steps without a technical
hard stop and stayed inside the frozen native joint-velocity limits. The195
replay still approached37.00051rad/s: passing the existing gate does not prove
smooth ankle motion or universal stability. The215 right-branch cloth audit
could not exclude penetration at two outer-envelope states, steps827/828. It
does not prove actual penetration and cannot certify clearance; that numerical
configuration remains quarantined. No UNKNOWN became BLOCKED.

The closed checkpoint is236 complete episodes,153 PASSABLE /83 BLOCKED,
73 physical configurations,53 with PASSABLE and20 with BLOCKED outcomes.
There are25 asymmetric episodes:13 left-BLOCKED/right-PASSABLE and12 opposite.
Valid episodes cover18 matrix scene IDs including EMPTY,17 obstacle conditions,
across existing A/B/C/D/E families. These counts do not imply that all56 scenes
or every initial condition are stable. Relative to the requested138 baseline,
98 additional complete episodes have actually been collected. The remaining
minimum gaps here are164 complete episodes and37 BLOCKED.

The V5 manifest preserves the three replays and their global gate. V6 records
the observed failure and replaces the global cross-fixture gate with three
predetermined distinct initial conditions per numerical configuration before
bulk repeats. All three must have complete exports, no hard stop and no audit
failure. Failed configurations stay isolated; independent configurations can
continue. V6 adds zero jobs and zero budget beyond the V5 alternatives. The
original400/80 DR ledgers and400-start recovery ledger remain unreset.

Solver order is recorded per episode and never creates a new independent
physical group. The195 replay was checked to have exactly the same physical
group as its original fixture. The400-cohort freezer retains those whole-group
roles and restricts matched pairs to the same numerical variant. Its report
also stratifies test errors by numerical variant; neither variant metadata nor
contact truth enters deployed histories. Ten focused admission, history-length
and observation checks pass. New400-cohort fits are still0; the earlier155
results belong to the old121-episode study.

The235-episode read-only observability snapshot is
`probe_observability_checkpoint235_orderpilot1.json`, SHA256
`713d51f0cf2df1fe33c4c8bae15c8334f916c14d65a171f847d0e4cbc1ef427c`.
It contains196 distinct float32 causal-history tensors and44 episodes in six
conflicting cells. Ambiguous controls remain in the dataset. This diagnostic
does not establish that every distinct history is informative.

The closed236 raw index is `raw_evidence_recovery_20261112T104249Z.json`, SHA256
`3cd57367087fb26fffe5e612e6cb2602dd073e3285b6edc52314ee71c48a7789`:
47,659 files and104,644,789,377 logical bytes reverified. All1,691 historical
V1 files remain byte-identical. Later live runs retain their own source,
configuration, native-geometry, history and outcome hashes until the next
append-only closed checkpoint index.

The latest direct resume entry is now:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u \
  scripts/round4070_g/run_sim5090_recovery400.py --manifest-version 6
```

Use the existing user service to avoid duplicate supervisors. It collects real
episodes first, freezes the common physical-group cohort only when the targets
are met, and then runs the existing155 M0--M6/view/initialization jobs serially
with Kit. The actual current run and counts are in `PROGRESS_CHECKPOINT.json`
and `recovery400_state_v6.json`. Historical manifests, raw failures and V5/V6
safety evidence are retained; no Git push or administrative signature is needed.

V6 has now actually completed `paired_solverorder_confirm195_wall_s11_order1`
with both BLOCKED, a complete export, no hard stop and no audit failure. The
live checkpoint reached237 complete episodes,153 PASSABLE /84 BLOCKED,
73 physical configurations and25 asymmetric episodes; the next actual Kit run
is `paired_solverorder_confirm235_wall_s11_order1`. The195 numerical condition
has two of its three required qualification runs, not bulk admission yet.
Remaining minimum gaps at this milestone are163 complete episodes and36 BLOCKED.
Implementation commits are `55ddaf2` and `ea685d6`; new400-cohort training
remains0/155. Live service execution continues beyond this dated snapshot.
