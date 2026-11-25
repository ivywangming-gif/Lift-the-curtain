"""Join generated V3 physical configurations to immutable Native PhysX run evidence."""
import argparse
import csv
import json
from pathlib import Path

from run_sim5090_v1 import ROOT, sha

OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v3"
TABLE = OUT / "PHYSICAL_DOMAIN_RANDOMIZATION_V3.csv"


def refresh() -> list[dict]:
    with TABLE.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
        fields = list(rows[0]) if rows else []
    for field in ("run_id", "run_config_sha256", "effective_physical_config_id", "physics_steps",
                  "native_contact_samples", "hand_contact_sensor_force_max_n",
                  "native_parameter_readback_status", "retract_return_verified",
                  "cloth_collision_audit_status"):
        if field not in fields:
            fields.append(field)
    for row in rows:
        config_sha = row["config_sha256"]
        matches = []
        for config_path in sorted((OUT / "raw").glob("*/run_config.json")):
            config = json.loads(config_path.read_text())
            if config.get("scene_config_sha256") == config_sha:
                matches.append((config_path.parent, config))
        if not matches:
            continue
        run, config = max(matches, key=lambda item: (item[0].joinpath("native_usd_reopen.json").exists(),
            item[0].joinpath("summary.json").stat().st_mtime if item[0].joinpath("summary.json").exists() else 0.))
        summary_path = run / "summary.json"
        usd_path = run / "native_usd_reopen.json"
        parameter_path = run / "native_physics_parameter_readback.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        usd = json.loads(usd_path.read_text()) if usd_path.exists() else {}
        parameters = json.loads(parameter_path.read_text()) if parameter_path.exists() else {}
        row["run_id"] = run.name
        row["run_config_sha256"] = sha(run / "run_config.json")
        row["native_usd_sha256"] = usd.get("sha256", "")
        row["physx_configuration_sha256"] = sha(parameter_path) if parameter_path.exists() else ""
        row["usd_reopen_status"] = usd.get("status", "NOT_REOPENED")
        row["native_parameter_readback_status"] = parameters.get("status", "NOT_READ_BACK")
        row["effective_physical_config_id"] = parameters.get("physical_config_id", "")
        row["physics_steps"] = summary.get("actual_physics_steps", 0)
        row["native_contact_samples"] = sum(int(summary.get(key, 0) or 0) for key in (
            "deformable_contact_report_count", "native_tensor_hand_contact_samples",
            "mechanical_hand_contact_samples", "native_obstacle_contact_count"))
        row["hand_contact_sensor_force_max_n"] = summary.get("native_hand_contact_sensor_force_max_n", "")
        row["retract_return_verified"] = summary.get("retract_return_verified", False)
        row["cloth_collision_audit_status"] = "NOT_RUN"
        audit_path = run / "cloth_collision_audit_v3.json"
        if audit_path.exists():
            row["cloth_collision_audit_status"] = json.loads(audit_path.read_text()).get("status", "UNKNOWN")
        if not usd.get("sha256") or not parameters.get("status"):
            row["physics_validation_status"] = "NATIVE_OR_PHYSX_READBACK_INCOMPLETE"
            row["physics_gate_status"] = "NOT_PASSED"
        elif not row["native_contact_samples"]:
            row["physics_validation_status"] = "CONTACT_NOT_CONFIRMED"
            row["physics_gate_status"] = "NO_NATIVE_CONTACT_OBSERVED"
        elif not row["retract_return_verified"]:
            row["physics_validation_status"] = "RETRACT_FAILED"
            row["physics_gate_status"] = "FAILED_RETRACT"
        elif summary.get("hard_stop"):
            row["physics_validation_status"] = "TECHNICAL_OR_SAFETY_STOP"
            row["physics_gate_status"] = str(summary["hard_stop"])
        else:
            row["physics_validation_status"] = "CONTACT_AND_RETRACT_OBSERVED_REQUIRES_SCENE_AUDIT"
            row["physics_gate_status"] = "CONTACT_AND_RETRACT_OBSERVED"
    with TABLE.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    rows = refresh()
    print("SIM5090_V3_DOMAIN_INDEX", TABLE, "configs", len(rows),
        "with_native_usd", sum(bool(row.get("native_usd_sha256")) for row in rows),
        "contact_observed", sum(int(row.get("native_contact_samples") or 0) > 0 for row in rows))


if __name__ == "__main__":
    main()
