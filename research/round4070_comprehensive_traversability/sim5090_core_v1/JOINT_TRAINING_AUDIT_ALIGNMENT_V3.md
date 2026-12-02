# Joint training audit alignment V3

Saved formal **R2-P/R2 fits jointly optimize classification and action-conditioned response**. The code adds masked Huber response loss to classification loss before one backward/optimizer step (`scripts/round4070_g/train_sim5090_core.py:214–219`). The response head receives the shared causal representation and current known plans. Formal fitting initializes a fresh seeded model for each fit key or resumes that same key; it does not load a response-smoke checkpoint.

Counts measured at **2026-12-02T14:29:20.084682+00:00** were rechecked unchanged at **2026-12-02T14:34:27.812835+00:00**. Paths below are relative to `/home/ivy/curtein/round4070-g-5090`. Exact absolute evidence paths and numerical checks are in the companion JSON.

## Completed formal cohort

`outputs/round4070_comprehensive_traversability/sim5090_core_v1/training/2f28bc72bd99b479963047578cd71f630029fa3267591169f7fbbd399ba9eb7f/`

- **95 completed fits**, 95 model files and 95 resume files; **75 validation selections**. R2-P and R2 each have **15 fits**: five seeds × three response weights (0.03/0.1/0.3).
- Every completed fit has 12 epochs and final optimizer step count 240. The 30 joint fits account for 7,200 optimizer updates; best-validation checkpoints can precede epoch 12.
- Train: **20 histories, P5/B15**, three positive families. Validation: **15 histories, P2/B13**, two positive families. Train has 105 classification prefixes and **84/82/78 valid response targets** at 100/250/500 ms across 77 response channels.
- All **95 checkpoint file hashes match**, all **95 model tensor payloads are distinct**, and the five frozen source hashes match current files. Checkpoint identities and Train-only normalizers passed reconstruction checks.
- At seed 50900, changing response weight 0.03 to 0.3 changes response-head, shared-encoder and classification-head weights. Response-head squared differences: **1.0359993177879536 (R2-P)** and **9.786750544396277 (R2)**.

## Newer cohort: stopped by audit

`outputs/round4070_comprehensive_traversability/sim5090_core_v1/training/6b12fbad04c9843253a3980700392c9d7f4e8a2d15a78fedc149798550993604/`

**STOPPED_BY_AUDIT**, as explicitly specified by the user; **not a technical training failure**. There are **48/95 completed fits**, 48 model files and 48 resume files; no final validation-selection file. Completed counts: MLP-S 5, MLP-H 5, Causal-TCN 5, R1 5, R2-M 5, **R2-P 15, R2 8**; controls 0. All 48 completed results have 12 epochs and matching checkpoint file hashes; prior tensor identity/normalizer checks passed for all 48.

The existing `training_status.json` retains a stale RUNNING marker (R2, seed 50902, lambda 0.1, epoch 12; heartbeat 2026-12-02T14:25:42.628191+00:00). Its recorded PID 4162993 was absent. The stop-cause classification comes from the user's instruction, not an inference from the stale marker. The original status is preserved.

## Causal input checks

Checked **39 unique Train/Validation histories**, including eight reference-run prefixes, against **911 hash-verified raw chunks**. Saved timestamps, phases and cutoff steps match the native records; saved inputs contain only ADVANCE/HOLD at or before the cutoff. Current known plans match contemporaneous raw records; candidate channels are zero. Future observations and executed commands are used for targets/loss masks only. No matched-family split overlap was found in either frozen cohort.

Representative saved R2-P/R2 checkpoints, seed 50900/lambda 0.03, gave **zero prefix and future-suffix mutation error** for classification and response on one 100-frame prefix. Maximum streaming discrepancy was **1.1920928955078125e-6**. This inference check is representative, not exhaustive.

## Separate development evidence

All paths below are under `outputs/round4070_comprehensive_traversability/sim5090_core_v1/`.

| Response-only result | Histories | Updates |
|---|---:|---:|
| `response_smoke_v1/result.json` | 2 | 6 |
| `response_smoke_v2/result.json` | 3 | 9 |
| `response_recovery_early_v2/result.json` | 33 | 99 |
| `response_recovery_v2/result.json` | 43 | 129 |

All four use **zero supervised labels** and have matching checkpoint hashes. `model_development_recovery_v2/result.json` is classification-only development evidence: **21 histories, three epochs, 63 updates per method, 15 methods**. These artifacts are separate from the formal joint fits.

## Limits and scope

The completed frozen cohort has **zero Calibration/Test positives**. The newer cohort has one positive in each but remains incomplete and unselected. Formal curves contain combined training loss without separate objective metrics; no held-out superiority or response-accuracy claim follows. The preserved evaluation status reports WAITING_FOR_DATA.

Numerical tensor, optimizer, raw-chunk, mask and inference measurements above were made during the preceding read-only audit. Persistence rechecked counts, file hashes and frozen/current source identity; it did not rerun those inference or raw-array checks. Only this Markdown and its companion JSON were created. No training or Kit was launched; no existing file was edited. Bimanual yaw repair is outside this audit.
