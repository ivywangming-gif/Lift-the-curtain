Collector frozen: `scripts/round4070_g/sim5090_core_v4_dataset.py`
SHA256: `3bc4d46bcd546b2db359ddd5dbfb766e6bf682ebf6108e8208f7196323f02dce`

Hypatia interface: `CORE_V4_CAUSAL_BINARY_COHORT_V1`; `protocol_versions`, `episodes` with `episode_id`, `split`, `physical_config_id`, `physical_family`, scalar `label` (1=P, 0=B, -1=U), hashed `history`, and independent `label_evidence`. Existing 241 causal features at20Hz; legal ADVANCE/HOLD prefix only. Exact schema and paths: `CORE_V4_DATA_HANDOFF.json`.

Current `CORE_V4_DATA_DOCK40_Q06.json`: selected Q06 only; normal136 samples and wall6 truncated100 samples, both U. Three later jobs remain pending. Wall6 stopped on left_rubber_hand face703 at43.165s, conservative unknown; unresolved.

B requires fixed-wall channel geometry, clean raw return/guard checks, cloth deformation and near hands. Ground/global contact counts and motor HOLD are ignored. Cloth-mediated evidence does not certify direct rigid contact. Rigid-board B remains unsupported/U. Right-inside only, no fallback; geometry infeasible U.

Separate `CORE_V4_DATA_LEGACY_ALIGNED.json`: eight V3 runs, three independent P plus one documented exact-config probe P transfer, four U; no formal pooling with V4.

Ten CPU checks passed (`CORE_V4_DATA_CHECKS.json`), including exact real frozen-history equivalence, ground-contact/HOLD negatives, evidence conjunction and transfer/revision barriers. Original2/4cm details: `CORE_V4_LOCAL_FAILURE_DIAGNOSIS.json`. No new physics or model runs.

Refresh command (same owned report, exact revision):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts/round4070_g OPENBLAS_NUM_THREADS=1 /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -B scripts/round4070_g/sim5090_core_v4_dataset.py --catalog outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/job_catalog.json --output research/round4070_comprehensive_traversability/sim5090_core_v1/CORE_V4_DATA_DOCK40_Q06.json --protocol CORE_V4_DOCK_40_Q06
```
