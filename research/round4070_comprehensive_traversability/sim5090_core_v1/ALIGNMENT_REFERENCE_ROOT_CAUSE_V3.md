Core V3 reference root cause — offline evidence, 2026-12-02T14:43:06.693561+00:00

The old reference embeds a calibration-specific compensation. V64's recorded state at 13.5s has root yaw -6.224883 degrees and nonzero waist joints; its physical fixed tips differ by -1.095414 mm in world X. V63's fitting source explicitly includes recorded root rotation, full waist q and per-arm tracking bias. Ordinary references re-fit with the V65 recorded state and V8 physical offsets; Core copies V37's path. Calibration was partially migrated, but the historical RGBD docking flow omitted explicit shoulder-heading readiness / live reference revalidation for the new stance.

For wall6's first ADVANCE at 28.225s, pelvis yaw is 10.622721 degrees. Exact audited decomposition: local L-R X -41.780031 mm + attitude contribution -69.002261 mm = world L-R X -110.782293 mm. The latter contribution is exact world-minus-local, not a yaw-only isolation. Position braking checks distance; the old settle checks yaw change, not plane-relative heading. Across the existing MATCHED_ALL_RGBD_V2 audit, 136/136 trials have the right hand ahead by more than 2cm (median L-R -11.641 cm). First physical contact is not certified by plane crossings.

Mirror every current Core knot:

```python
sign = np.array([1, -1, -1, 1, -1, 1, -1])
old = np.asarray(protocol["joint_reference_path"])
common = 0.5 * (old[:, :7] + old[:, 7:] * sign)
mirrored_path = np.concatenate([common, common * sign], axis=1)
```

Use the same projected path for initial, extended and walking references. Retain existing physical tip offsets. Zero-waist pelvis-frame FK with those offsets:

| Endpoint | Left tip xyz (m) | Right tip xyz (m) | L-R X (mm) |
|---|---|---|---:|
| Initial | [0.294970, 0.201972, 0.348909] | [0.291955, -0.192268, 0.350170] | 3.014042 |
| Extended | [0.529428, 0.210506, 0.352981] | [0.529522, -0.200899, 0.356522] | -0.094415 |

The sign convention exactly mirrors hand-link rotations; link origins differ by 10 micrometers because of the URDF shoulder offsets. The native offsets are actual left vertex33 / right vertex8, but are not reflected counterparts: reflected right vertex8 is left vertex10 exactly; reflected left vertex33 is 10.229642mm from the nearest right vertex. Do not replace physical coordinates with fabricated reflected offsets. The native mismatch explains the residual millimeters. Core's projected initial elbow remains -0.142116rad, with about29.3cm forward reach and39.4cm lateral spacing; this is not the V64 40cm-forward bent posture.

Before contact, align shoulder heading from fresh legal RGBD normal + relative own odometry + full encoder waist FK, then settle/recheck. Full-waist FK feedback can supply bounded per-arm compensation if needed. Odometry yaw is relative to its reset heading, not native world yaw. Main reports the static mirror path and opt-in shoulder-heading closed loop running on empty + cloth service, no PPO; this note claims no outcome. Current V3 code/protocol adoption is captured in JSON separately from historical omission evidence.

Exact source paths, hashes, line excerpts, native vertex correspondence, endpoint references and all-knot statistics: [ALIGNMENT_REFERENCE_ROOT_CAUSE_V3.json](ALIGNMENT_REFERENCE_ROOT_CAUSE_V3.json). Supporting audit: [ALIGNMENT_AUDIT_V1.json](ALIGNMENT_AUDIT_V1.json). Primary implementation evidence: ../../../scripts/round4070_g/prepare_sim5090_standing_v63.py:22-44; prepare_sim5090_ordinary_reference.py:20-30; run_sim5090_core_research.py:49; sim5090_ordinary_feedback.py:197-224. The JSON records current opt-in Core alignment separately; the legacy else branch retains the earlier flow.

Only these two new evidence files were written. No controller, protocol, raw trial, physical asset or old report was edited; no Kit or PPO was launched.
