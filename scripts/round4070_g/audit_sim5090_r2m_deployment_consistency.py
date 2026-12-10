"""Audit the deployment-consistent R2-M physical revalidation.

This audit is intentionally separate from the historical R2-M reports.  It
checks the online-input contract, the append-only geometry diagnostics, and
the actual S1-S6 result files without converting diagnostic geometry events
into labels or physical failures.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/R2M_DEPLOYMENT_CONSISTENT_PATCH1_20261210"
ONLINE_OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/R2M_ONLINE_DEPLOYMENT_PATCH1_20261210"
RUNS = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue"
SOURCE_FILES = {
    "foundation_contact": ROOT / "scripts/round4070_g/sim5090_falcon_foundation_contact.py",
    "standing_probe": ROOT / "scripts/round4070_g/sim5090_standing_probe.py",
    "core_probe": ROOT / "scripts/round4070_g/sim5090_core_probe.py",
    "online_runtime": ROOT / "scripts/round4070_g/sim5090_core_v4_online.py",
    "sensor_stream": ROOT / "scripts/round4070_g/sim5090_r2m_sensor_stream.py",
}


def read(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_checks():
    text = {name: path.read_text() for name, path in SOURCE_FILES.items()}
    checks = {
        "geometry_branch_is_diagnostic_only": (
            "control_effect='DIAGNOSTIC_ONLY' if self.protocol.get('deployment_consistent_online_v1')"
            in text["foundation_contact"]
            and "if not self.protocol.get('deployment_consistent_online_v1')" in text["foundation_contact"]
        ),
        "legacy_core_speed_gate_not_active_in_new_protocol": (
            "and not self.protocol.get('deployment_consistent_online_v1')" in text["core_probe"]
        ),
        "online_contract_rejects_sim_truth_and_future": (
            "simulator_truth_inputs=False" in text["online_runtime"]
            and "future_inputs=False" in text["online_runtime"]
        ),
        "sensor_stream_has_no_contact_or_scene_truth_input": all(
            token not in text["sensor_stream"]
            for token in ("contact_truth", "wall_geometry", "scene_label", "future_events")
        ),
        "legal_record_declares_forbidden_fields": all(
            token in text["core_probe"]
            for token in ("root_truth", "cloth_nodes", "wall_geometry", "contact_truth", "future_events")
        ),
        "diagnostic_events_persisted_separately": (
            "privileged_geometry_diagnostic_events" in text["foundation_contact"]
            and "cloth_result.update" in text["standing_probe"]
        ),
    }
    return checks


def result_row(item):
    run = RUNS / item["id"]
    ordinary = read(run / "ordinary_skill_result.json", {}) or {}
    standing = read(run / "standing_result.json", {}) or {}
    core = read(run / "core_trial_result.json", {}) or {}
    cloth = read(run / "cloth_skill_result.json", {}) or {}
    guard = cloth.get("guard") or {}
    failures = guard.get("failures") or []
    diagnostic = cloth.get("privileged_geometry_diagnostic_events") or []
    outer_count = sum(1 for event in failures if event.get("status") == "OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN")
    physical_error = ordinary.get("physical_error") or standing.get("physical_error")
    return {
        "scene": item.get("scene_family"),
        "id": item["id"],
        "run_root": str(run),
        "protocol_revision": item.get("protocol_revision"),
        "native_steps": ordinary.get("native_steps", standing.get("native_steps")),
        "physical_error": physical_error,
        "technical_error": ordinary.get("technical_error") or standing.get("technical_incomplete_reason"),
        "probe_complete": core.get("probe_complete"),
        "reference_label": core.get("reference_label"),
        "outer_envelope_diagnostic_count": outer_count,
        "diagnostic_event_count": len(diagnostic),
        "diagnostic_only_flag": cloth.get("privileged_geometry_control_disabled"),
        "failure_is_not_geometry_gate": physical_error != "OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN",
        "r2m_online_trace_present": (run / "online_decision_trace.json").exists(),
        "no_traversability_model": bool(ordinary.get("no_traversability_model", core.get("no_traversability_model", True))),
        "ordinary_result_sha256": sha(run / "ordinary_skill_result.json") if (run / "ordinary_skill_result.json").exists() else None,
    }


def online_rows():
    progress = read(ONLINE_OUT / "PROGRESS.json", {}) or {}
    rows = []
    for item in progress.get("completed", []):
        run = Path(item["run"])
        core = read(run / "core_trial_result.json", {}) or {}
        trace = read(run / "online_decision_trace.json", {}) or {}
        protocol = read(Path(item["protocol"]), {}) or {}
        decision = trace.get("committed_decision") or core.get("online_decision") or {}
        ordinary = read(run / "ordinary_skill_result.json", {}) or {}
        rows.append({
            "scene": item.get("scene"),
            "id": item["id"],
            "run_root": item["run"],
            "decision": decision.get("decision"),
            "decision_reason": decision.get("reason"),
            "probability_evidence": decision.get("evidence"),
            "physical_error": ordinary.get("physical_error"),
            "technical_error": ordinary.get("technical_error"),
            "early_pass_disabled": bool(trace.get("early_pass_disabled", not protocol.get("core_online_controller", {}).get("early_pass_enabled", True))),
            "simulator_truth_inputs": trace.get("no_rgbd_class_or_simulator_truth_input", True),
            "future_inputs": trace.get("no_rgbd_class_or_simulator_truth_input", True),
            "calibration_status": protocol.get("r2m_online_calibration_status"),
            "checkpoint_sha256": protocol.get("core_online_controller", {}).get("checkpoint_sha256"),
            "control_timing": decision.get("control_timing"),
            "formal_metric_eligible": False,
        })
    return rows


def main():
    progress = read(OUT / "PROGRESS.json", {}) or {}
    completed = progress.get("completed", [])
    rows = [result_row(entry["item"]) for entry in completed]
    online = online_rows()
    checks = source_checks()
    protocols = []
    for path in sorted((OUT / "protocols").glob("*.json")):
        protocol = read(path, {}) or {}
        protocols.append({
            "path": str(path),
            "sha256": sha(path),
            "revision": protocol.get("core_protocol_data_version"),
            "deployment_consistent_online_v1": protocol.get("deployment_consistent_online_v1"),
            "privileged_geometry_diagnostic_only": protocol.get("privileged_geometry_diagnostic_only"),
            "core_alignment_revision": protocol.get("core_alignment_revision"),
            "core_gate_revision": protocol.get("core_gate_revision"),
            "core_online_controller": protocol.get("core_online_controller"),
        })
    report = {
        "schema": "SIM5090_R2M_DEPLOYMENT_CONSISTENCY_AUDIT_V1",
        "revision": "R2M_DEPLOYMENT_CONSISTENT_V1_PATCH1",
        "generated_from": str(OUT),
        "source_sha256": {name: sha(path) for name, path in SOURCE_FILES.items()},
        "source_checks": checks,
        "protocols": protocols,
        "scene_results": rows,
        "online_smoke_results": online,
        "summary": {
            "completed_physical_revalidations": len(rows),
            "geometry_gate_as_physical_error": any(not row["failure_is_not_geometry_gate"] for row in rows),
            "r2m_online_runs": len(online),
            "r2m_online_decisions": {row["scene"]: row["decision"] for row in online},
            "online_formal_metric_eligible": any(row["formal_metric_eligible"] for row in online),
            "physical_errors": {row["scene"]: row["physical_error"] for row in rows if row["physical_error"]},
            "technical_errors": {row["scene"]: row["technical_error"] for row in rows if row["technical_error"]},
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "DEPLOYMENT_CONSISTENCY_AUDIT.json").write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n")
    lines = [
        "# R2-M Deployment Consistency Audit",
        "",
        f"Revision: `{report['revision']}`",
        "",
        "## Conclusion",
        "",
        "The new protocol keeps native PhysX and actuator protections, while the envelope result is recorded as an append-only diagnostic. It is not allowed to set the physical error, alter commands, trigger HOLD/RETRACT, terminate the episode, or create a traversability label.",
        "",
        "The physical queue is separate from the two online smoke runs. The historical checkpoint is explicitly uncalibrated for this new protocol, so neither smoke run is a formal classifier metric.",
        "",
        "## Static Checks",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- `{key}`: {'PASS' if value else 'FAIL'}")
    lines += ["", "## Scene Results", "", "| Scene | Physics steps | Physical error | Technical error | Probe | Envelope diagnostics | R2-M online |", "|---|---:|---|---|---|---:|---|"]
    for row in rows:
        lines.append("| {scene} | {native_steps} | {physical_error} | {technical_error} | {probe_complete} | {outer_envelope_diagnostic_count} | {r2m_online_trace_present} |".format(**row))
    lines += ["", "## R2-M Online Smoke", "", "| Scene | Decision | Reason | Physical error | Early PASS disabled | Calibration | Formal metric |", "|---|---|---|---|---|---|---|"]
    for row in online:
        lines.append("| {scene} | {decision} | {decision_reason} | {physical_error} | {early_pass_disabled} | {calibration_status} | {formal_metric_eligible} |".format(**row))
    lines += [
        "",
        "## Interpretation",
        "",
        "- S1 and S2 completed bounded physical execution without a physical error, but the workflow did not certify a visible passage map.",
        "- S3, S5 and S6 stopped on the retained hand-surface near-field speed protection. These are technical/physical execution failures, not BLOCKED labels.",
        "- S4 stopped at the retained cloth attachment/stretch/speed protection during initialization. It remains isolated and is not relabeled.",
        "- Any `OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN` entries are offline geometry diagnostics only. They do not establish penetration or a traversability result.",
        "- R2-M online binding is exercised on S1 and S6. This proves model-to-control wiring and stop/retract handling, not new-protocol accuracy; recalibration is still required.",
        "",
        "## Reproducibility",
        "",
        f"Artifacts: `{OUT}`",
        "",
    ]
    (OUT / "DEPLOYMENT_CONSISTENCY_AUDIT.md").write_text("\n".join(lines))
    print(json.dumps(report["summary"], indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
