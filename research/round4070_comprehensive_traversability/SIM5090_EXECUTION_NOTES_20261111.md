# SIM5090_V1 execution notes

The project owner explicitly authorized independent Isaac software simulation
in the 2026-11-11 conversation. This supersedes the earlier administrative
signatures and missing historical Windows PAUSE-file prerequisite for this new
protocol. No real robot or external robot command interface is used.

`run_sim5090_v1.py` executes the existing 53 Builder-ready candidates in a new
output namespace. It directly reuses the existing physics worker and builders,
with the compatibility changes in `sim5090_native_adapter.py`. It never calls
the paused V5/V6 queues. Historical source files, PAUSE evidence, launch ledgers,
manifests and approval records remain historical records.

The prior handoff report's administrative requirements are historical. The
owner's latest instruction supersedes them for this new protocol. Its byte
audit remains useful: four source files, eight scene plans and the old approval
plan hash match the 4070 values after LF-to-CRLF reconstruction. Paths are
normalized in memory; historical bytes are preserved. Actual 5090 execution has
now exercised the Lab 0.48.0 Builder, RigidObject, Articulation, implicit drives,
native attachments, contact tensor and FALCON paths without upgrading the
environment. This establishes compatibility for these tested paths, not a
complete source diff against the unavailable Lab 0.54.4 installation.

Actual results are indexed in `SIM5090_ACTUAL_RESULTS_20261111.json`. Large USD,
NPZ, MP4, Kit logs, per-step trajectories and their SHA256 inventory remain under
`outputs/round4070_comprehensive_traversability/sim5090_v1/`.

## Actual checkpoint

The completed checkpoint contains 135 Physics-only Kit launches: 124 recorded
positive physics time (2,899.7 simulated seconds), 96 passed complete run checks,
and 39 failed. These include diagnostics and repeated conditions, not 135 unique
scenes. Native USD was saved and reopened in 133 launches; schema failures can
reopen USD without reaching physics.

All 53 Builder-ready candidates were attempted. In each scene's latest physical
version, 9 have three-condition stability evidence, 22 have only single-condition
checks, and 22 are failed or mixed. The three missing-material candidates were
skipped. The nine stable conditions are ordinary cloth, rigid board, 4/6/8 cm
hidden walls, very-high density cloth, open mesh proxy, independent PVC proxy,
and the repaired right-open movable curtain. Triangle/four-corner second-condition
failures remain failures despite their first-condition passes.

There were also 16 virtual G1 diagnostic launches with 33,591 recorded control
steps, including unsuccessful attempts. Three implicit-actuator rigid-obstacle
profiles passed force-triggered bilateral stop/retract. Five cloth-combination
attempts failed technical checks. Valid labeled bilateral episodes: 0. Trained
comparison methods: 0. No method ranking or sample sufficiency is claimed.

Physics-only sampled peaks were 4,235 MiB GPU and 3,127.34 MiB process-tree RSS.
The evidence index hashes 1,691 raw files at this checkpoint. Video outputs
`cloth_replay07` have 151 decoded frames per view; `g1_replay02` has 180 per view.
Each has zero decoded black frames and a paused, unchanged physical clock.

## Technical execution

- One Kit process and scene at a time, with a common Linux file lock shared by
  physics, virtual G1 diagnostics and video replay.
- 200 Hz integration, existing 50 Hz sampled geometry checks, 24 simulated
  seconds per Physics-only run. Initial-condition seed perturbations and all
  failures are retained. The resource supervisor stops globally at 24,576 MiB
  GPU memory, less than 4,096 MiB available system RAM, 36,864 MiB process-tree
  RSS, or 50 GiB campaign output. Per-run wall timeout is 600 seconds.
- Failed scenes are isolated. Resume checks the physics source and acceptance
  configuration plus the actual environment, and does not convert failed
  attempts into successful results. Later launches archive exact source bytes
  before starting Kit. Some early exploratory revisions have only their recorded
  hashes; source-snapshot availability is explicitly indexed rather than assumed.
- `RUN_CHECKS_PASS` means one complete technical check passed.
  `PHYSICS_STABLE_V1` requires three initial-condition seeds in the same physics
  version; the evidence summary also retains mixed pass/fail outcomes. These
  labels do not reinterpret the frozen `PHYSICS_VALID` label or certify material
  fidelity, continuous-time collision safety, or a traversability outcome.
- Native USD verification traverses actual descendant collider and attachment
  prims. The existing PhysicsScene is explicitly reused. Empty controls have no
  contact requirement. The door adaptation raises its panel and world joint
  anchor by 0.02 m to remove floor contact; this is recorded as a new effective
  physical configuration, without editing the old scene asset.
- Optional `--scene-repairs` records a separate physics version. It supplies the
  right-open movable scene's missing runtime rail limit from the existing plan
  (0.3 m) and compares door drive values against their exact USD float32 encoding.
  It does not relax physical thresholds or change the frozen scene files.
- Internal PhysX RNG control is unverified. Flexible-body numerical variation
  is retained and reported; repeated initial-condition seeds are not described
  as independent internal PhysX seeds.

NVIDIA's [PhysX determinism documentation](https://nvidia-omniverse.github.io/PhysX/physx/5.2.1/docs/API.html#determinism)
explicitly excludes cross-platform determinism and identifies GPU cloth/soft
bodies as nondeterministic. The [enhanced determinism discussion](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html#enhanced-determinism)
concerns rigid-body simulation under controlled actor insertion and time steps;
it does not establish a deformable-body RNG guarantee for this installed
107.3.26 integration. We keep the 0.005 s clock, assets, solver values, process
isolation, package/driver record and explicit initial-state perturbations. The
three-condition criterion is empirical stability evidence, not bitwise replay
or proof of three internal random seeds.

## Virtual G1

`sim5090_g1_safety.py` has actually loaded the floating-base 39-body, 29-joint
G1 asset and pinned FALCON ONNX on this machine. Both hand native property
queries return VALID. The diagnostic records synchronized bilateral hands,
joint positions/velocities/commands, actual projected joint forces, root and
body trajectories at every 200 Hz step. It checks the frozen joint limits,
tilt, body drift, hand depth, resource use, coordinated stopping and actual
return after retract. No pose is teleported after initialization.

The implicit-drive `get_dof_actuation_forces()` query is zero-filled in this
environment. It is retained for diagnosis and is not used to establish motor
torque safety. `get_dof_projected_joint_forces()` measures the active projection
of incoming link load, not isolated motor drive torque. The implicit diagnostic
uses it as a conservative load stop and retains the native actuator effort
limits. A separate opt-in IdealPD diagnostic exposes actual commanded/applied
efforts while preserving the frozen gains and motor caps. It is experimental,
has failed a velocity gate, and is not an admitted collection controller.

Free-space motion and recovery alone do not admit collection. Obstacle contact,
penetration evidence and verified STOP/retract remain technical checks. Current
valid labeled bilateral episode and trained-model counts are in the actual
results index. Diagnostics are not silently exported as valid learning data.
The existing E1_BI and M1-M6 comparison scope remains unchanged.

Left-, right- and full-width rigid-obstacle tests have actually passed
force-triggered coordinated STOP/retract using the implicit mode. The left
test measured 10.33 N at the trigger and returned each hand within 3 mm.
Ordinary-cloth/G1 composition has also actually been attempted. It currently
fails early incoming-load or body-drift checks. Initial-height and startup-ramp
experiments are retained as failures; none is promoted to a valid episode.
The combined scene records both hands/body and cloth on explicit step indices,
and writes LABEL_UNKNOWN rather than inventing traversability or left/right
outcomes. Its plane is moved to 0.43 m in a separately saved effective config;
the old scene asset remains untouched.

## Diagnostic video

`sim5090_video_replay.py` opens a hash-checked Native USD and replays recorded
10 Hz position snapshots with a paused timeline. It renders front, side and
probe-closeup MP4s and checks decoded frame counts and black frames. This is
rendered diagnostic replay, not a new physics run. A Physics-only scene contains
a probe, so its closeup must not be described as a G1 hand recording. G1 hand
recording uses `--g1` and replays actual recorded poses of all robot bodies.
Gray body, orange hands and a translucent obstacle are display-only changes
made to expose the contact and retract motion. Native source USD and physical
trajectories are unchanged.

Kit's camera callback and zero-delta Replicator orchestrator paths stalled in
this installed build. Direct RGB annotators with paused application render
updates produced the verified recording. Rendering does not change the original
physical integration or evaluation trajectories.

## Resume

Run from `/home/ivy/curtein/round4070-g-5090`:

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_v1.py --scenes all --seeds 1
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_v1.py --scenes all --seeds 3
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/summarize_sim5090_v1.py
```

The first command completes one-condition coverage. The second completes the
three initial-condition checks for scenes without a prior failed run in that
physics version. Explicit `--retry-failed` creates a new attempt; old evidence
remains. SIGTERM/SIGINT checkpoints after the active run. All work stays on the
RTX 5090. No additional administrative approval is requested.

The separately versioned repaired right-open movable scene can be resumed with:

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_v1.py --scenes all --scene-id BI_F_RIGHT_OPEN_MOVABLE --seeds 3 --scene-repairs
```

Replay the successfully tested G1 obstacle diagnostic without advancing physics:

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/sim5090_video_replay.py --g1 --source outputs/round4070_comprehensive_traversability/sim5090_v1/g1_safety/attempt10_both_force --output outputs/round4070_comprehensive_traversability/sim5090_v1/videos/g1_replay_next
```
