# Probe drop reconstruction

The replay is a real rigid-obstacle diagnostic, not a cloth trial. Video 9.0 s
maps to raw step 1800 / physics 9.000 s.
The pre-loop reset/warmup is not represented in the video clock.

At 8.970 s (step 1794), left-hand native contact measured
11.09179 N. This triggered
`NATIVE_OBSTACLE_CONTACT_STOP` and bilateral `coordinated_retract` before the
next controlled physics step. There was no probe-hold phase.

The STOP implementation replaced all 14 commanded arm angles with actual q.
Its largest one-step command change was 0.095202 rad, at
left_wrist_pitch_joint. This erased the existing load-supporting
position error (notably wrist pitch), then retracted from this changed target.
The ensuing 300 ms contains drops of 39.99/
39.30 mm. This identifies a command-switch
mechanism; the counterfactual continuous-command runs must establish causality
and the size of any improvement. It does not demonstrate that FALCON cannot
extend the hands in free space.

Before that switch the left/right FK forward motion was
31.805/35.512 mm;
at the contact/STOP sample it was 31.892/
35.641 mm. World-frame FK includes base motion.

| Physics s | Phase | Arm tracking max rad | Incoming load / cap | Unclipped PD proxy / cap |
|---|---|---:|---:|---:|
| 8.900 | bilateral_bounded_probe | 0.0955 | 0.178 | 0.199 |
| 8.965 | bilateral_bounded_probe | 0.0953 | 0.191 | 0.193 |
| 8.970 | coordinated_retract | 0.0000 | 0.187 | 0.017 |
| 9.000 | coordinated_retract | 0.0102 | 0.075 | 0.083 |
| 9.100 | coordinated_retract | 0.1000 | 0.240 | 0.247 |
| 9.270 | coordinated_retract | 0.0910 | 0.161 | 0.166 |
| 9.300 | coordinated_retract | 0.0844 | 0.161 | 0.164 |

Largest tracking errors during the 300 ms after STOP:
[
  {
    "joint": "right_wrist_pitch_joint",
    "max_error_rad": 0.12702855467796326
  },
  {
    "joint": "left_wrist_pitch_joint",
    "max_error_rad": 0.1261064112186432
  },
  {
    "joint": "left_shoulder_pitch_joint",
    "max_error_rad": 0.06709814071655273
  },
  {
    "joint": "right_shoulder_pitch_joint",
    "max_error_rad": 0.06600421667098999
  },
  {
    "joint": "right_elbow_joint",
    "max_error_rad": 0.04354250431060791
  },
  {
    "joint": "left_elbow_joint",
    "max_error_rad": 0.04337716102600098
  }
]

Base displacement during that interval peaked at
2.590 mm and tilt at
1.444 degrees. Per-sample base and torso
roll/pitch and exact command changes are in the companion JSON.

Original diagnostic did not log IMU angular velocity or acceleration. Orientation is actual recorded base/torso quaternion; no IMU values invented.

Incoming link-load projection and computed PD effort are proxies, not measured implicit drive torque. Native motor caps remained active; zero-filled drive query is not evidence of zero torque.

Fix under test: preserve the last commanded arm target when stopping forward
motion, then use bounded, continuous retreat. Keep the frozen FALCON checkpoint,
joint/torque/workspace/stability limits and all historical files unchanged.

## Executed control

The original prepose, joint sweep, rigid-board position, FALCON, gains and limits
were retained in the new continuous-STOP control (seed 0). Both runs stopped at
step 1794, 8.970 s. The new arm-command jump is
0.000000 rad, and
300 ms hand drops are 0.000/0.029 mm. Peak hand speed fell from
0.4187 to
0.0366 m/s.
Both returns passed. This controlled diagnostic supports the command switch
as the cause of the visible drop; it is not a claim about all contact conditions.
