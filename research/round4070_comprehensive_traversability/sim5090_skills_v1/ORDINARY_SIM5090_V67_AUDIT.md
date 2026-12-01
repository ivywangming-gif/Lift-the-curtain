V67 nowall bounded audit — original recorded run; read-only CPU analysis

Finding: the right-hand tilt begins in the extension reference, then the STOP/retract overrides cause major sag. The V67-named run actually used queue_sources_v68/protocol V11, independently of V71.

Video 05 6–18 s = raw 20.9–32.9 s. Fixed native tip ΔXYZ: left [-235.0,+19.8,-537.4] mm; right [-328.7,-61.3,-529.2] mm. Right wrist rotates 118.3°. The full V67 video segment is 5.1–18.8 s = raw 20.0–33.6 s.

All 17 raw chunk SHA256 values match: 6,728 continuous 200 Hz samples. Trace step/time/root match raw exactly; body-pose reconstruction of fixed tips agrees within 9.8e-8 m. Quaternions: wxyz; RPY: extrinsic xyz, degrees; world +Z up. Joint arrays use Isaac order; action/upper_ref use policy order, mapped by names.

Actual phase endpoints; ΔXYZ is end minus first sample of that phase:

| Phase / raw samples (s) | Left tip ΔXYZ (mm) | Right tip ΔXYZ (mm) | Pelvis ΔXYZ (mm) |
|---|---|---|---|
| extend 14.005–24.360 | [122.4, -24.3, 10.4] | [128.8, -6.9, -154.3] | [4.8, -22.2, -2.5] |
| hold 24.365–24.560 | [0.9, -4.1, -5.1] | [-3.6, 1.5, -22.3] | [-0.2, 0.4, -0.0] |
| retract 24.565–33.640 | [-257.1, 70.5, -561.8] | [-326.8, -58.2, -335.9] | [157.8, 63.7, -19.5] |

Right depth-budget STOP is at 22.000 s; left STOP/hold at 24.360 s; retract transition at 24.560 s. Both budget_stop_each=true, both blocked_each=false: these are depth-budget stops, not detected material blockage. Retract is truncated after 9.075 s by the original surface X-speed guard: right max |vx|=0.201767 m/s >0.20; right max norm=0.229168 m/s <0.50. Program_complete=false.

World fixed tips and right wrist orientation:

| Raw s (video s) | Left tip XYZ (m) | Right tip XYZ (m) | Right wrist RPY (°) |
|---|---|---|---|
| 14.000 (before clip) | [0.6927, 0.2133, 1.1020] | [0.6942, -0.2009, 1.0962] | [-26.1, -64.3, 2.8] |
| 20.900 (6.000) | [0.7810, 0.1953, 1.1072] | [0.7981, -0.2353, 1.1037] | [-16.6, -40.5, -15.6] |
| 22.005 (7.105) | [0.7959, 0.1947, 1.1087] | [0.8152, -0.2302, 1.1061] | [-16.8, -35.4, -15.7] |
| 24.365 (9.465) | [0.8152, 0.1890, 1.1124] | [0.8229, -0.2078, 0.9412] | [-2.1, -8.2, -22.7] |
| 24.565 (9.665) | [0.8160, 0.1848, 1.1072] | [0.8192, -0.2063, 0.9186] | [-1.4, -3.9, -23.4] |
| 30.000 (15.100) | [0.7068, 0.1879, 0.7360] | [0.5486, -0.1710, 0.5930] | [-35.7, 56.3, -47.9] |
| 32.900 (18.000) | [0.5460, 0.2151, 0.5698] | [0.4694, -0.2965, 0.5745] | [-66.1, 56.9, -90.3] |
| 33.640 (18.740) | [0.5589, 0.2553, 0.5454] | [0.4924, -0.2644, 0.5828] | [-63.2, 53.5, -94.0] |

Before STOP (14–22.005 s), right wrist rotates 31.45° (left 14.81°), but right tip rises 9.88 mm. During right-only STOP (22.005–24.360 s), right drops 164.21 mm and rotates 30.26° while left rises 3.65 mm. Pelvis ΔXYZ=[−0.80,−2.16,−0.22] mm; torso RPY spans [0.29,0.55,1.05]°. Right drop in torso coordinates is 159.49 mm. Retract start→30 s: left/right drops 371.22/325.61 mm; pelvis rises 0.91 mm, torso pitch span 2.66°. Late (32–33.64 s) pelvis movement [+150.51,+44.13,−13.21] mm amplifies the failure; it cannot explain early sag. Base command/walk remain zero; height command=0.77 m.

Reference / PD evidence (arm order: shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw):

- Quiet 13–14 s right q−upper_ref bias (rad): [0.03199, -0.00226, -0.01807, 0.00215, -0.02353, -0.00100, -0.00486].
- Quiet right q_cmd−q support (rad): [−0.05509,−0.02779,−0.01542,−0.02722,+0.02281,−0.03900,−0.00834]. Shoulder-pitch spring support=−4.96 Nm (Kp=90); wrist-pitch=−0.156 Nm (Kp=4). These are supporting loads.
- 22.005→24.365 s: right upper_ref shoulder pitch −1.397→−1.246 rad; FK(upper_ref) Z 1.1256→0.9472 m; adding quiet q−ref bias gives 1.1088→0.9302 m. Actual Z 1.1061→0.9412 m: the reference follows the sag.
- PD tracking RMS extend/hold/retract: left 0.0318/0.0308/0.0331 rad; right 0.0311/0.0348/0.0329 rad. Small error does not imply pose retention. Retract upper_ref=q_cmd−residual within 5.97e-8 rad, so upper_ref is no longer an independent intended trajectory.

Code cause, in the actually launched queue_sources_v68:

1. standing_probe.py:263–266 interpolates joint endpoints without constraining path orientation. Reference wrist-pitch change: right −0.9786→−0.2248 rad, left −0.8367→−0.6380. This causes unequal pre-STOP tilt.
2. standing_probe.py:345–356 handles budget stops like blockage: all seven stopped-side PD targets slew toward encoder q (±0.0012 rad/update), then upper_ref=target−residual. This replaces holding support with a moving reference. Pre-step CPU reconstruction matches raw STOP targets within 3.93e-8 rad.
3. standing_probe.py:324–344 replaces original residual tracking during retract: requested=q_encoder+delta, target=slew(previous,requested), upper_ref=target−residual. standing_retract.py:15–20 clips Cartesian error to 8 mm/axis, rotation to 0.08 rad/axis, delta to 0.04 rad. Requested shoulder spring support is capped at 3.6 Nm, below quiet 4.96 Nm (actual offset can exceed this through slew lag). Right retreat also starts from an already-sagged pose. All 454 updates/hand match this rule within 6.04e-8 rad. Frozen-goal orientation error at 30.005 s: left/right 59.8°/67.3°.

V67 empty/V11 cross-check: right extend/retract drops 202.93/347.68 mm; left retract drop 531.28 mm, without a guard. Curtain loading is not required for failure. force_truth records programmed external force, not cloth-contact force.

Concrete fix to implement later, preserving original FALCON residual tracking:

- Keep an independent task reference in docking_commands across extend/hold/retract. Solve a continuous fixed-tip XYZ + wrist-rotation path with Y/Z/rotation constraints and elbow reserve, compensating legal encoder/IMU body motion. For physical joint goal q*, command u*=q*−measured(q−upper_ref bias); validate the quiet calibration along the path.
- Preserve falcon_skills.py:429–433: r=clip(0.25*actor_action,±0.12); target=slew(previous_target,u+r,0.003 rad/update); slew u at ≤0.003/update. Remove q-following overrides and target−residual back-writing. Do not double-count q_cmd−q support on top of actor residual. At depth-budget STOP, freeze task pose/reference and retain actor support. For overload, back off excess normal load while preserving Y/Z/rotation and baseline support.
- Retract along decreasing X from the last accepted height-preserving task pose. Gate progress on actual 3D height/orientation/tracking; hold/back off or terminate on failure. Preserve motor/effort/0.20-X/0.50-norm/penetration guards. No encoder-reset servo or V71 substitution. This is a proposed fix; no implementation or new physical run occurred.

Exact evidence paths / fields (all under /home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_skills_v1):

- queue/standing_v67_nowall_bounded/proprio_200hz/index.json and chunk_00000.npz through chunk_00016.npz: step, time, root, q, qdot, q_cmd, effort, upper_ref, action, torso_quat, base_command, reference_local. q/qdot/q_cmd/effort are Isaac order; upper_ref and action are policy order.
- queue/standing_v67_nowall_bounded/standing_trace.npz: step, time_s, phase, tip, body_pos, body_quat, root, upper_reference, hand_link_velocity, hand_link_angular_velocity, command, walk, height_command; hand bodies 37/38; torso body 10. Native fixed offsets left [0.11590836,-0.03393640,-0.04300008] m, right [0.11558162,0.04368506,-0.03991749] m.
- Same run: native_contract.json joint_names/body_names; standing_result.json dock_events/budget_stop_each/blocked_each/failure_sample/program_complete; run_config.json standing_protocol; standing_contract.json protocol_sha256. standing_metrics.json is cross-check only. native_states.npz is the 10 Hz replay source, not the quantitative time series.
- PROGRESS_CHECKPOINT.json launches[161].argv and completed[197] identify the actual V67 run. Launch source is queue_sources_v68/sim5090_falcon_skills.py, protocol standing_protocol_v11_encoder_retreat.json; its SHA256 94eaecd54aef650256c32a1a0714d56ed83dfa2bd1e2f0ba03c8abd4a960d39a matches standing_contract. skill_queue_v68.json sources hashes match the code audited. The older skill_queue_v67.json nominal V10 entry is not the executed configuration.
- Actual source files: queue_sources_v68/{sim5090_standing_probe.py,sim5090_standing_retract.py,sim5090_falcon_skills.py,sim5090_falcon_foundation.py}; relevant lines above. CPU FK: foundation_reference_bank_v2.json urdf=/home/ivy/robotics/FALCON-original/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf. Proposed edits belong in working scripts/round4070_g equivalents; preserve archived snapshots.
- queue/standing_v67_empty_bounded/standing_trace.npz, proprio_200hz/*.npz, standing_result.json, run_config.json provide the V67 empty cross-check. No V71 raw run is mixed into measurements.
- /home/ivy/curtein/round4070-g-5090/research/round4070_comprehensive_traversability/sim5090_skills_v1/STANDING_REPAIR_RESULTS_ZH.md and STANDING_REPAIR_VIDEO_INDEX.md identify reported outcomes and video mapping.

Detailed vectors/quaternions, both-arm biases and phase metrics: /tmp/sim5090_v67_metrics.json. Numerical target-law verification: /tmp/sim5090_v67_law_check.json. CPU-only reproduction: /tmp/sim5090_v67_compute.py and /tmp/sim5090_v67_replay_law.py. This audit made no repository writes and launched no Kit process; concurrent working-tree changes were left untouched.
