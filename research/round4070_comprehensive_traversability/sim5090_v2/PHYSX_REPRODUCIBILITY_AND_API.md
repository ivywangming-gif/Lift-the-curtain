# Actual 5090 runtime evidence

The installation remains Isaac Sim 5.1.0.0, omni.physics.tensors/PhysX
extension 107.3.26 and Isaac Lab package 0.48.0 (source v2.3.1). No upgrade
was made. Actual runs exercise AppLauncher, Articulation, implicit drives,
native rigid contact tensors, surface deformables, attachments and DLS IK.
The installed Jacobian is at the body center of mass: shifting it to the
hand link origin reduced the measured velocity residual from approximately
0.008 m/s to approximately 1e-8 m/s. This is runtime compatibility evidence;
the unavailable Windows 0.54.4 installation was not compared line by line.

The full Builder board's actual static collision prim is
`/World/Bimanual/RigidBarrier/geometry/mesh`. Filtering its Xform parent
missed contacts. The new entry resolves the enabled CollisionAPI prim;
old failed runs and Builder code remain unchanged. Native overlap and six
face raycasts verify the analytic board independently. The corrected x=0.38m
pilot detected an initial 13mm overlap and stopped at step zero. The x=0.42m
pilot instead completed actual hand contact, bilateral STOP and retract.

## What the seeds mean

Each initial-condition seed uses PCG64 to perturb the 29 initial joint
positions within +/-0.002rad. It is not a PhysX internal RNG seed, a material
randomization, or a new independent physical configuration. Simulation dt
is 0.005s and controller dt is 0.020s; source, asset layers, native binding,
ONNX, solver settings, actual clocks and raw states are retained per run.

[PhysX's rigid-body documentation](https://nvidia-omniverse.github.io/PhysX/physx/5.6.0/docs/RigidBodyDynamics.html#enhanced-determinism)
describes limited determinism conditional on scene insertion order, time
stepping, release and platform. It describes an enhanced-determinism flag
for additional rigid-island isolation, not a certificate for this GPU cloth
pipeline. We did not toggle that flag or claim an internal seed interface.
[Isaac Lab's reproducibility guidance](https://isaac-sim.github.io/IsaacLab/v2.3.1/source/features/reproducibility.html)
is contextual documentation; the byte-pinned local runtime is the authority
for this experiment.

The three repeats support measured motion/retraction stability under explicit
initial-state perturbations. GPU flexible-body numerical nondeterminism and
cross-machine/version differences remain limitations. Stable runs remain
under the new SIM5090 status vocabulary; no frozen V5/V6 PHYSICS_VALID meaning
or historical label was changed.

The installed Lab documentation explicitly excludes cloth/soft bodies from
its determinism guarantee. Recording explicit perturbations, fixed 200Hz
steps, source/asset bytes and repeat stability remains useful evidence; it
does not recover an unavailable internal RNG API or prove bitwise cloth
reproducibility.

The new shared-probe entry executes a single actual bilateral probe, then
two real candidate actions from a saved explicit state. It restores and
reads back joint position/velocity, root state, all body poses, cloth node
position/velocity, joint target and FALCON history/action buffers. Native
physics time stays monotonic and branch reset gaps are recorded. Internal
solver caches/warm starts are not exposed or serialized. Every branch
therefore needs its own safety, settling and geometry checks. Two outcomes
remain one episode. The original single-candidate trials remain partial;
no independent probe or hand history is stitched into the new episodes.

The canonical native USD is in the parent run folder. Byte-identical branch
copies preserve the raw file; their relocated relative robot references
do not make them standalone runnable scenes. CPU branch audits read local
cloth topology and separately byte-bound actual native robot geometry.
Use the parent USD with its recorded asset layers when reopening a scene.

The separate V4/paired full-wall outcome proof requires an exact native
interior witness, a fixed wall spanning the entire frozen witness tube,
complete recorded ticks and a step bound smaller than the wall's eroded
thickness. Its BLOCKED label applies to the frozen action tube, not all
conceivable motions. Controller timeout alone never supplies this label.
Original V3 UNKNOWN files are preserved.

## Native process exit diagnostic

The gentle-pleat and high-stretch paired runs exited with SIGSEGV (-11) at
121.3801s and 61.3957s respectively. Their periodic Python traceback files
ended inside a stack dump, coinciding with the 60-second diagnostic timer.
The new `sim5090_g1_paired_fatal_trace_v2.py` entry reuses the exact controller,
paired worker, solver and auditors; it replaces only periodic stack dumping
with fatal-signal diagnostics. No joint, effort, penetration or resource
limit changed. The original raw files remain intact.

The same two configurations and initial-condition seed 1 then completed
both actual candidate actions, exited 0 in 136.7052s and 135.7434s, and
passed independent geometry/outcome audits (both candidates PASSABLE).
These are two measured recoveries, supporting an instrumentation-race
hypothesis; they do not identify the native crash stack or prove that all
future native exits have the same cause. Runtime remains CPython 3.11.15.

[CPython 3.11 documents the timer's watchdog thread](https://docs.python.org/3.11/library/faulthandler.html#dumping-the-tracebacks-after-a-timeout).
[Upstream thread-stack traversal faults](https://github.com/python/cpython/issues/116008)
provide related context, not confirmation of this exact Kit failure.

## Geometry and observation limits

The Linux native library binds 39 actual bodies/shapes: 27 exact native
geometries and 12 conservative native outer envelopes. An eroded outer
envelope can exclude penetration beyond 5mm; its overlap cannot prove
actual penetration or contact. Cloth/robot geometry is checked at recorded
50Hz for the depth sweep and 200Hz for candidate pilots. These are discrete
state checks, not continuous-time guarantees or a cloth force certificate.

The unchanged frozen E1 accepts at most 2s. COMMON_OBSERVATION_CONTRACT_V1
therefore fixes the same actual 2s window for every method, ending at probe
onset+5s or the first earlier STOP. In the board-left seed1 diagnostic,
contact begins at controlled time 12.410s (5.410s after onset), while the
common window ends at 12.000s. Thus its E1 RESPONSIVE false-pass example
does not imply that all later physical contact was observable to any method.
Raw later states remain diagnostic evidence and are excluded from all
model inputs. This window was frozen before the subsequent repeat queue;
the first two exports are explicitly retrospective interface diagnostics.
Do not tune the window on a future test split or give learned models extra
history. Missing linear acceleration has an explicit false validity mask.

## Actual additional branch failures

The heavy-density left candidate stopped at root x=0.2627857m when the
right ankle roll reached -37.06818rad/s against its unchanged 37rad/s cap.
The right candidate completed bounded movement and settling but did not
clear the obstacle. Both labels remain UNKNOWN; neither establishes that
the physical configuration is impassable. Free and light probes remain
stable, so this does not trigger PPO.

The PVC worker initially lacked the explicit cloth velocity initialization
used by the existing physics-only worker. The first controlled sample had
6.42147m/s node speed at x=0.38m; a separate x=0.60m control also failed
before probing. In a new, explicitly configured run, the worker writes zero
nodal velocity before controlled step zero and verifies readback and
unchanged node positions. The raw pre-initialization velocity, post-write
velocity and positions are retained. This is an initial-state operation,
not runtime velocity clamping or an increased limit. The first corrected
PVC run completed actual bilateral probing, retract, candidate advancement
and settling; independent geometry audits decide label eligibility. Old
failed runs and the measured depth-sweep worker remain unchanged.

## Video replay

RGB replay uses frozen same-tick body and cloth states with a paused
timeline and no physics steps. Display-only gray body, orange hands,
sampled cloth mesh edges and native wall bounding-box edges keep diagnostic
views readable. These overlays have no physics APIs. Saved source USD,
raw observations and evaluation data are unchanged. Frame decoding/black
frame checks and visual first/middle/final frame inspection are separate;
the early translucent-only attempts passed decoding but hid the obstacle
and were not accepted as the clear diagnostic videos.

## Verification boundary

New workflow, geometry and observation unit tests: 12 passed. Three isolated
frozen-E1 contract tests also pass. The historical current-primary regression
could not run because the original
`outputs/round4070_comprehensive_traversability/dataset/manifest.json`
is absent. The old 1,691-file raw index and all its indexed SHA256 values
were verified unchanged. The missing historical manifest/PAUSE/raw evidence
is still a migration gap, not a gate on independent software experiments.
