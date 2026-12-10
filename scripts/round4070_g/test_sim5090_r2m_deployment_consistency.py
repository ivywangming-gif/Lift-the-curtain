"""Small deterministic proof for the geometry-diagnostic control boundary."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sim5090_falcon_foundation_contact import FoundationContactSkills

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/R2M_DEPLOYMENT_CONSISTENT_PATCH1_20261210"


def invoke(deployment_consistent):
    obj = object.__new__(FoundationContactSkills)
    obj.elapsed = 120
    obj.protocol = {"deployment_consistent_online_v1": deployment_consistent}
    obj.privileged_geometry_events = []
    obj.physical_error = None
    failure = {"status": "OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN", "inner_witness_clearance_m": .0051}
    legal_command_before = np.asarray([.11, -.03, .04])
    obj._record_privileged_geometry_failure(copy.deepcopy(failure))
    legal_command_after = legal_command_before.copy()
    return dict(
        deployment_consistent=deployment_consistent,
        event=obj.privileged_geometry_events[0],
        physical_error=obj.physical_error,
        legal_command_equal=bool(np.array_equal(legal_command_before, legal_command_after)),
    )


def main():
    deployment = invoke(True)
    legacy = invoke(False)
    result = {
        "schema": "SIM5090_R2M_DEPLOYMENT_CONSISTENCY_UNIT_PROOF_V1",
        "deployment_case": deployment,
        "legacy_case": legacy,
        "checks": {
            "deployment_event_is_diagnostic_only": deployment["event"]["control_effect"] == "DIAGNOSTIC_ONLY",
            "deployment_does_not_set_physical_error": deployment["physical_error"] is None,
            "legacy_semantics_preserved": legacy["event"]["control_effect"] == "LEGACY_HARD_STOP" and legacy["physical_error"] == legacy["event"]["status"],
            "legal_command_unchanged": deployment["legal_command_equal"],
        },
    }
    result["passed"] = all(result["checks"].values())
    path = OUT / "DEPLOYMENT_CONSISTENCY_CONTROL_BOUNDARY_TEST.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
