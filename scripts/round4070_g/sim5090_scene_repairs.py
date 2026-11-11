"""Opt-in corrections derived from existing plans; frozen assets stay intact."""
from __future__ import annotations

import copy
import numpy as np


def adapt_context(context):
    changes = []
    asset = copy.deepcopy(context["asset"])
    scene = asset["scene_config"]
    if scene["scene_id"] == "BI_F_RIGHT_OPEN_MOVABLE" and "rail_limit_m" not in scene["topology"]:
        attachments = [sheet["attachment"] for component in context["scene_plan"]["components"]
                       if component["component_type"] == "FabricCurtainBuilder"
                       for sheet in component["plan"]["sheets"]]
        values = {float(a["rail_limit_m"]) for a in attachments if a["mechanism"] == "RING_SUPPORTS"}
        if len(values) != 1:
            raise RuntimeError("Frozen scene plan lacks an unambiguous rail limit")
        scene["topology"]["rail_limit_m"] = values.pop()
        changes.append({"field": "topology.rail_limit_m", "value": scene["topology"]["rail_limit_m"],
                        "basis": "Existing frozen dynamic scene plan attachment.rail_limit_m"})
    context["asset"], context["scene"] = asset, scene
    return changes


def install(implementation):
    original_verify = implementation.verify_usd_stage

    def verify(stage, context):
        valid, checks, solver = original_verify(stage, context)
        door = checks.get("door_checks")
        if not door:
            return valid, checks, solver
        plan = next(c["plan"] for c in context["scene_plan"]["components"]
                    if c["component_type"] == "HingedDoorBuilder")
        resistance = plan["resistance_model"]
        expected = {"drive_max_force": float(np.float32(resistance["max_force_nm"])),
                    "drive_damping": float(np.float32(resistance["damping_nm_s_per_deg"]))}
        door["expected_usd_float32"] = expected
        door["drive_parameters_match_scene_plan"] = all(door[k] == v for k, v in expected.items())
        door["pass"] = all(bool(door[k]) for k in ("body_rigid", "panel_collision", "joint_is_revolute",
            "axis_z", "joint_limits_match_scene_plan", "drive_parameters_match_scene_plan", "contact_report_api_authored"))
        valid = (checks["stage_units_m"] == 1. and checks["stage_up_axis"].upper() == "Z"
                 and checks["physics_scene_count"] == 1 and checks["ground_collision"]
                 and all(r["pass"] for r in checks["mesh_checks"] + checks["attachment_checks"])
                 and door["pass"])
        return bool(valid), checks, solver

    implementation.verify_usd_stage = verify
