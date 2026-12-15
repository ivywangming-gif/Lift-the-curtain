"""CPU-only Core V4 causal-history collector and conservative binary evidence.

Example: --catalog .../core_v4/job_catalog.json --output .../cohort.json
         --protocol CORE_V4_DOCK_20
Use --protocol legacy for the separate V3 aligned, any-reference legacy view.
No Kit, worker, GPU, PPO, historical collector, or historical report is run.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import os
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "CORE_V4_CAUSAL_BINARY_COHORT_V1"
REFERENCE = "CORE_V4_RGBD_DIRECT_RIGHT_V1"
LEGACY = "LEGACY_ALIGNED_V3R6_ANY_VALID_REFERENCE_V1"
V4_EVIDENCE = "CORE_V4_OBSTACLE_EVIDENCE_V2"
PAUSED_LEGACY = {"BI_C_THREE_MISSING_BOTTOM_LEFT", "BI_C_THREE_MISSING_BOTTOM_RIGHT"}
SPLITS = {"train", "validation", "calibration", "test", "confirmation"}


def path(value, parent=ROOT):
    p = Path(value)
    return p if p.is_absolute() else parent / p


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source(p):
    return {"path": str(Path(p).resolve()), "sha256": sha(p)}


def load_chunks(run, directory):
    index_path = run / directory / "index.json"
    index = read(index_path)
    chunks, evidence = [], [source(index_path)]
    for row in index["chunks"]:
        p = path(row["path"], run)
        if not p.exists() and not Path(row["path"]).is_absolute():
            p = path(row["path"])
        if sha(p) != row["sha256"]:
            raise ValueError("CHUNK_HASH_MISMATCH:" + str(p))
        with np.load(p, allow_pickle=False) as z:
            data = {k: z[k].copy() for k in z.files}
        if len(data["step"]) != row["samples"]:
            raise ValueError("CHUNK_SAMPLE_COUNT:" + str(p))
        chunks.append(data)
        evidence.append(source(p))
    if not chunks:
        raise ValueError("NO_CHUNKS:" + directory)
    raw = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    if np.any(np.diff(raw["step"]) != 1):
        raise ValueError("PHYSICS_STEP_GAP_OR_DUPLICATE:" + directory)
    t = raw.get("time", raw.get("time_s"))
    if t is None or not np.allclose(np.diff(t), .005, rtol=0, atol=1e-7):
        raise ValueError("NOT_CONTIGUOUS_200HZ:" + directory)
    return index, raw, evidence


def validate_history(meta, run):
    if meta.get("schema") != "CORE_V1_LEGAL_CAUSAL_20HZ" or meta.get("feature_count") != 241:
        raise ValueError("HISTORY_SCHEMA_MISMATCH")
    core = read(run / "core_trial_result.json")
    cutoff = core.get("observation_cutoff_step")
    if cutoff is not None and int(meta["cutoff_step"]) != int(cutoff):
        raise ValueError("HISTORY_ACTUAL_CUTOFF_MISMATCH")
    p = path(meta["observations_path"])
    if sha(p) != meta["observations_sha256"]:
        raise ValueError("HISTORY_HASH_MISMATCH")
    if p.name != run.name + "_probe_prefix.npz":
        raise ValueError("HISTORY_RUN_ID_MISMATCH")
    with np.load(p, allow_pickle=False) as z:
        x, t = z["observations"], z["timestamps"]
        if x.ndim != 2 or len(x) != meta["samples"] or x.shape[1] != meta["feature_count"]:
            raise ValueError("HISTORY_SHAPE_MISMATCH")
        if not np.isfinite(x).all() or not np.isfinite(t).all():
            raise ValueError("NONFINITE_HISTORY")
        if len(t) > 1 and not np.allclose(np.diff(t), .05, rtol=0, atol=1e-7):
            raise ValueError("HISTORY_NOT_CONTIGUOUS_20HZ")
        if len(t) < 1 or t[-1] > float(meta["cutoff_s"]) + 1e-7:
            raise ValueError("HISTORY_AFTER_CAUSAL_CUTOFF")
        if len(z["feature_names"]) != x.shape[1] or len(z["feature_groups"]) != x.shape[1]:
            raise ValueError("HISTORY_FEATURE_SCHEMA")
        if not np.isin(z["phase"], ["ADVANCE", "HOLD"]).all():
            raise ValueError("HISTORY_INCLUDES_POSTPROBE")
        if t[-1] > float(meta["cutoff_step"]) * .005 + 1e-7:
            raise ValueError("HISTORY_AFTER_ACTUAL_CUTOFF")
        legal = re.compile(r"(?:(?:position|velocity|target|effort|tracking_error)/[a-z0-9_]+_joint|(?:left|right)/(?:reference_progress/x|hand_fk/[xyz]|delta/[xyz]|velocity/[xyz])|body/(?:(?:imu_angular_velocity|projected_gravity|odometry_velocity)_[xyz]|ankle_fk_height)|action/(?:base_(?:forward|lateral|yaw_rate)|upper_reference_\d+)|known_plan/(?:100ms|250ms|500ms)/upper_reference_\d+|v5_phase/(?:STAND_SETTLE|ADVANCE|HOLD|RETRACT|REFERENCE_PASSAGE)|candidate/(?:left|right)|observation/valid)")
        if not all(legal.fullmatch(str(n)) for n in z["feature_names"]):
            raise ValueError("HISTORY_NONLEGAL_FEATURE")
    return dict(meta)


def causal_history(item, destination):
    """Same 241-channel feature construction / causal 20Hz sampling as Core V1.

    The existing historical history is reused read-only when supplied. Otherwise
    only the requested output directory receives a newly constructed history.
    """
    run = path(item["run"])
    if item.get("history"):
        return validate_history(item["history"], run)
    core = read(run / "core_trial_result.json")
    index, raw, evidence = load_chunks(run, "legal_proprio_200hz")
    if index.get("schema") != "CORE_V1_LEGAL_PROPRIO":
        raise ValueError("LEGAL_PROPRIO_SCHEMA_MISMATCH")
    cutoff = core.get("observation_cutoff_step")
    truncated = cutoff is None
    cutoff = int(raw["step"][-1]) if truncated else int(cutoff)
    keep = (raw["step"] <= cutoff) & np.isin(raw["phase"], ["ADVANCE", "HOLD"])
    if keep.sum() < 4:
        raise ValueError("INSUFFICIENT_PROBE_HISTORY")
    raw = {k: v[keep] for k, v in raw.items()}
    if np.any(np.diff(raw["step"]) != 1):
        raise ValueError("PROBE_PREFIX_NOT_CONTIGUOUS")
    # Native poses, scene geometry and labels never enter these features.
    pose = raw["own_pose"]
    own = np.einsum("nij,nhj->nhi", pose[:, :3, :3], raw["fk"]) + pose[:, None, :3, 3]
    velocity = np.zeros_like(own)
    velocity[1:] = np.diff(own, axis=0) / .005
    use = np.arange(0, len(raw["step"]), 10)
    names, groups, cols = [], [], []

    def add(name, group, value):
        names.append(name)
        groups.append(group)
        cols.append(np.asarray(value).reshape(len(use), -1))

    joint_names = index["joint_names"]
    for label, key in (("position", "q"), ("velocity", "qdot"), ("target", "q_cmd"), ("effort", "effort"), ("tracking_error", None)):
        values = raw[key] if key else raw["q_cmd"] - raw["q"]
        for j, name in enumerate(joint_names):
            arm = any(k in name for k in ("shoulder", "elbow", "wrist"))
            group = ("left" if name.startswith("left_") else "right") if arm else "body"
            add(label + "/" + name, group, values[use, j])
    from sim5090_falcon_foundation import ArmKinematics
    from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
    config = read(run / "run_config.json")
    bank = read(path(config["foundation_bank"]))
    protocol = read(path(config["standing_protocol"]))
    kin = ArmKinematics(bank["urdf"])
    refs = []
    for i in use:
        q = dict(zip(joint_names, raw["q"][i]))
        q.update(zip(OFFICIAL_POLICY_JOINT_ORDER[15:], raw["upper_ref"][i]))
        points = []
        for h, side in enumerate(("left", "right")):
            tr = kin.pose(side + "_rubber_hand", q)
            pt = tr[:3, 3] + tr[:3, :3] @ np.asarray(protocol["fixed_tip_offsets_m"][h])
            points.append(pose[i, :3, :3] @ pt + pose[i, :3, 3])
        refs.append(points)
    refs = np.asarray(refs)
    refs -= refs[:1]
    for h, side in enumerate(("left", "right")):
        add(side + "/reference_progress/x", side, refs[:, h, 0])
        for dim, axis in enumerate(("x", "y", "z")):
            add(side + "/hand_fk/" + axis, side, raw["fk"][use, h, dim])
            add(side + "/delta/" + axis, side, own[use, h, dim] - own[0, h, dim])
            add(side + "/velocity/" + axis, side, velocity[use, h, dim])
    for i, axis in enumerate(("x", "y", "z")):
        add("body/imu_angular_velocity_" + axis, "body", raw["imu_ang_vel"][use, i])
        add("body/projected_gravity_" + axis, "body", raw["gravity"][use, i])
        if i < raw["own_velocity"].shape[1]:
            add("body/odometry_velocity_" + axis, "body", raw["own_velocity"][use, i])
    add("body/ankle_fk_height", "body", raw["own_height"][use])
    for i, axis in enumerate(("forward", "lateral", "yaw_rate")):
        add("action/base_" + axis, "action", raw["base_command"][use, i])
    for j in range(raw["upper_ref"].shape[1]):
        add("action/upper_reference_" + str(j), "action", raw["upper_ref"][use, j])
    for i, horizon in enumerate(("100ms", "250ms", "500ms")):
        for j in range(raw["planned_upper"].shape[2]):
            add("known_plan/" + horizon + "/upper_reference_" + str(j), "action", raw["planned_upper"][use, i, j])
    for phase in ("STAND_SETTLE", "ADVANCE", "HOLD", "RETRACT", "REFERENCE_PASSAGE"):
        add("v5_phase/" + phase, "body", (raw["phase"][use] == phase).astype(np.float32))
    for code, side in ((1, "left"), (2, "right")):
        add("candidate/" + side, "action", (raw["candidate"][use] == code).astype(np.float32))
    add("observation/valid", "body", raw["valid"][use].astype(np.float32))
    content = dict(observations=np.column_stack(cols).astype(np.float32), timestamps=raw["time"][use].astype(np.float64), feature_names=np.array(names), feature_groups=np.array(groups), phase=raw["phase"][use])
    if not np.isfinite(content["observations"]).all():
        raise ValueError("NONFINITE_CAUSAL_FEATURES")
    target = destination / (run.name + "_probe_prefix.npz")
    if target.exists():
        with np.load(target, allow_pickle=False) as z:
            if set(z.files) != set(content) or not all(np.array_equal(z[k], v) for k, v in content.items()):
                raise ValueError("REFUSE_REPLACE_CHANGED_HISTORY:" + str(target))
    else:
        destination.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **content)
        with target.open("xb") as f:
            f.write(buffer.getvalue())
    meta = dict(observations_path=str(target.resolve()), observations_sha256=sha(target), samples=len(use), cutoff_step=cutoff, cutoff_s=float(content["timestamps"][-1]), truncated_technical=truncated, feature_count=len(names), schema="CORE_V1_LEGAL_CAUSAL_20HZ", probe_complete=bool(core.get("probe_complete")), source_legal_index=evidence[0])
    return validate_history(meta, run)


def clean_complete(result, core, quality_required=True):
    acceptance = result.get("acceptance", {})
    return bool(result.get("phase") == "complete" and not any(result.get(k) for k in ("physical_error", "technical_error", "failures")) and acceptance.get("full_return") is True and (not quality_required or acceptance.get("motion_quality") is True) and core.get("probe_complete") is True)


def raw_probe_return(run, history, quality_annotation_only=False):
    """Independently reconstruct the existing world-return and quality gates."""
    _, legal, evidence = load_chunks(run, "legal_proprio_200hz")
    with np.load(run / "standing_trace.npz", allow_pickle=False) as z:
        trace = {k: z[k].copy() for k in ("step", "time_s", "phase", "tip", "root", "palm_velocity")}
    if not np.array_equal(legal["step"], trace["step"]) or not np.allclose(legal["time"], trace["time_s"], rtol=0, atol=1e-7):
        raise ValueError("RETURN_LEGAL_NATIVE_STEP_MISMATCH")
    advance = np.flatnonzero(legal["phase"] == "ADVANCE")
    if not len(advance):
        return {"valid": False, "reason": "NO_ADVANCE"}
    origin = float(legal["time"][advance[0]] - .005)
    t, phase = trace["time_s"], trace["phase"]
    start = (t >= origin - 1) & (t < origin - 1e-9)
    final = np.flatnonzero(phase == "final_settle")[-100:]
    active = np.isin(phase, ["extend", "hold", "retract", "final_settle"])
    if not start.any() or len(final) != 100 or not active.any():
        return {"valid": False, "reason": "MISSING_PREPROBE_OR_COMPLETE_SETTLED_RETURN"}
    error = np.linalg.norm(trace["tip"][final].mean(0) - trace["tip"][start].mean(0), axis=1)
    pelvis = np.ptp(trace["root"][active, :3], axis=0)
    height = np.ptp(trace["tip"][active, :, 2], axis=0)
    cloth = read(run / "cloth_skill_result.json")
    guard = cloth.get("guard", {})
    guard_clean = bool(guard.get("schema") == "SIM5090_V4_ONLINE_NATIVE_CLOTH_GUARD_V1" and not guard.get("failures") and guard.get("counts", {}).get("checked_samples") == len(t))
    out = dict(valid=bool(max(error) < .06 and max(pelvis[:2]) < .08 and (quality_annotation_only or max(height) < .08) and guard_clean), reason="RAW_WORLD_RETURN_AND_EXISTING_QUALITY_GATES", world_return_error_LR_m=error.tolist(), pelvis_xyz_range_m=pelvis.tolist(), hand_height_range_LR_m=height.tolist(), hand_height_quality_pass=bool(max(height)<.08), hand_height_is_quality_annotation_only=quality_annotation_only, native_guard_clean_all_samples=guard_clean, baseline_window_s=[float(t[start][0]), float(t[start][-1])], final_window_s=[float(t[final[0]]), float(t[final[-1]])], final_palm_speed_max_mps=float(np.linalg.norm(trace["palm_velocity"][final], axis=-1).max()), thresholds=dict(world_return_m=.06, pelvis_xy_range_m=.08, hand_height_range_m=.08), sources=[evidence[0], source(run / "standing_trace.npz"), source(run / "cloth_skill_result.json")], all_legal_chunks_sha256_verified=len(evidence)-1)
    return out


def scene_binding(item, run):
    declared_path = item.get("scene_config") or item.get("path")
    if not declared_path:
        declared_path = read(run / "run_config.json")["scene_config"]
    p = path(declared_path)
    declared = read(p)
    declared = declared.get("scene_config", declared)
    effective_path = run / "effective_scene.json"
    effective = read(effective_path)["asset"]["scene_config"]
    expected = item["physical_config_id"]
    if declared.get("physical_config_id") != expected or effective.get("physical_config_id") != expected:
        raise ValueError("PHYSICAL_CONFIG_ID_NOT_BOUND_TO_ACTUAL_SCENE")
    # Hash the actual physical geometry/material/attachments, not the scene name.
    physical = {k: v for k, v in effective.items() if k not in {"scene_id", "physical_config_id", "bimanual_metadata", "core_protocol_asset"}}
    return effective, {"physical_config_id": expected, "actual_physical_scene_sha256": hashlib.sha256(json.dumps(physical, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), "declared_scene": source(p), "effective_scene": source(effective_path)}


def wall_coverage(scene, protocol, reference, run=None, history=None):
    """Grounded wall spans the registered walking channel, not the cloth top."""
    wall, geometry = scene.get("wall") or {}, scene.get("geometry") or {}
    out = {"valid": False, "reference_protocol": reference, "registered_policy": "RGBD right-inside only; no fallback; geometrically infeasible stays U", "source": "Independent actual scene geometry; never a motor event or model prediction"}
    experiment_a=bool(reference == 'EXPERIMENT_A_RGBD_CENTER_DIRECT_3M_V1' and protocol.get('experiment_a_fast_mode') and protocol.get('passage_side')=='center' and protocol.get('goal_behind_visible_plane_m')==3.)
    if experiment_a:
        out['registered_policy']='Experiment A RGB-D center direct 3m; no fallback or bypass'
    if reference != REFERENCE and not experiment_a:
        out["reason"] = "UNREGISTERED_UNIFIED_CHANNEL"
        return out
    try:
        cy, wy = float(geometry.get("center_y_m", 0)), float(wall.get("center_y_m", 0))
        half, whalf = float(geometry["width_m"]) / 2, float(wall["width_m"]) / 2
        bottom = float(geometry["bottom_z_m"])
        top = bottom + float(geometry["height_m"])
        wb = float(wall.get("bottom_z_m", 0))
        wt = wb + float(wall["height_m"])
        gap = float(wall["initial_gap_m"])
        goal = float(protocol["goal_behind_visible_plane_m"])
        out.update(curtain_y_bounds_m=[cy - half, cy + half], wall_y_bounds_m=[wy - whalf, wy + whalf], curtain_z_bounds_m=[bottom, top], wall_z_bounds_m=[wb, wt], wall_initial_gap_m=gap, goal_behind_plane_m=goal)
        if run is None or history is None:
            out["reason"] = "MISSING_REGISTERED_CHANNEL_AND_NATIVE_BODY_BINDING"
            return out
        nav_path = run / "core_navigation_map.json"
        nav = read(nav_path)["map"]
        controlled_center=bool(experiment_a and nav.get('channel_policy')=='CONTROLLED_INITIAL_CENTER_ROUTE_NO_LATERAL_SELECTION')
        feasible = controlled_center or (float(nav["allowance_m"]) > 0 and float(nav["width_m"]) > 0)
        # This registered path is a grounded walking path. A wall covering the
        # full original aperture laterally and the whole native walking body
        # vertically blocks that channel even when the cloth hangs above it.
        from audit_sim5090_cloth import prepared_parts, world_aabb, bind_library
        from collision_clearance import _rotations
        library_path = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json"
        library = bind_library(run, library_path)
        with np.load(path(history["observations_path"]), allow_pickle=False) as h:
            start = float(h["timestamps"][0])
        native_path = run / "native_states.npz"
        with np.load(native_path, allow_pickle=False) as z:
            before = np.flatnonzero(z["time"] <= start)
            if not len(before):
                raise ValueError("NO_PREPROBE_NATIVE_BODY")
            body = z["body"][before[-1], 0]
            native_time = float(z["time"][before[-1]])
        rotations, _ = _rotations(body[:, 3:7], 1e-4)
        bounds = [world_aabb(g["aabb"], rotations[p["body_index"]], body[p["body_index"], :3]) for p, g in prepared_parts(library)]
        body_top = max(float(b[1][2]) for b in bounds)
        if controlled_center:
            body_lo=min(float(b[0][1]) for b in bounds);body_hi=max(float(b[1][1]) for b in bounds)
            feasible=bool(body_lo>cy-half+.02 and body_hi<cy+half-.02)
            out.update(controlled_center_initial_body_inside_aperture=feasible,
                       observed_width_used=False,initial_body_y_bounds_m=[body_lo,body_hi])
        out.update(registered_right_inside_feasible=feasible, measured_allowance_m=float(nav["allowance_m"]), preprobe_native_body_top_m=body_top, preprobe_native_time_s=native_time, vertical_body_margin_m=wt-body_top, vertical_scope="Registered grounded walking channel; no over/under-wall route or side fallback", sources=[source(nav_path), source(native_path), source(library_path)])
        out["valid"] = bool(feasible and protocol.get("normal_gait_navigation") is True and wall.get("fixed") is True and wy - whalf <= cy - half + 1e-6 and wy + whalf >= cy + half - 1e-6 and wb <= .005 and wt >= body_top + .05 and 0 <= gap < goal and float(wall["thickness_m"]) > 0)
        out["reason"] = "FIXED_WALL_COVERS_ALL_REGISTERED_INSIDE_CHANNELS" if out["valid"] else "COVERAGE_NOT_PROVEN"
    except (KeyError, TypeError, ValueError, FileNotFoundError):
        out["reason"] = "MISSING_COVERAGE_GEOMETRY"
    return out


def cloth_interaction(run, history, diagnostic_speed_only=False):
    """Post-probe cloth response + near hands; global rigid callbacks ignored."""
    out = {"valid": False, "mode": "CLOTH_MEDIATED", "direct_rigid_contact_certified": False, "global_reported_contact_points_used": False, "motor_hold_used_as_interaction": False}
    cloth_path = run / "cloth_states.npz"
    if not cloth_path.exists() or not (run / "cloth_guard_200hz/index.json").exists():
        out["reason"] = "MISSING_RAW_CLOTH_RESPONSE_OR_NEAR_HAND_EVIDENCE"
        return out
    _, guard, evidence = load_chunks(run, "cloth_guard_200hz")
    with np.load(path(history["observations_path"]), allow_pickle=False) as h:
        start = float(h["timestamps"][0])
    end = float(history["cutoff_step"]) * .005
    with np.load(cloth_path, allow_pickle=False) as z:
        t, nodes = z["time"], z["positions"]
        before, during = np.flatnonzero(t <= start), np.flatnonzero((t >= start) & (t <= end))
        if not len(before) or not len(during):
            out["reason"] = "NO_PREPROBE_BASELINE_OR_PROBE_CLOTH_SAMPLES"
            return out
        baseline = int(before[-1])
        deformation = float(np.linalg.norm(nodes[during] - nodes[baseline], axis=-1).max())
        quiet = np.flatnonzero((t >= start - 1) & (t <= start))
        baseline_motion = float(np.linalg.norm(nodes[quiet] - nodes[baseline], axis=-1).max()) if len(quiet) >= 2 else None
    keep = (guard["time_s"] >= start) & (guard["time_s"] <= end)
    near = {side: float(np.min(guard["hand_" + side + "_node_aabb_gap_m"][keep])) if keep.any() else None for side in ("left", "right")}
    triggers = {k: int(np.count_nonzero(guard[k])) for k in ("speed_trigger", "stretch_trigger", "attachment_trigger")}
    proximity = any(v is not None and v <= .005 for v in near.values())
    out.update(probe_window_s=[start, end], cloth_deformation_from_last_preprobe_sample_m=deformation, preprobe_last_second_motion_m=baseline_motion, minimum_hand_cloth_node_aabb_gap_m=near, structural_guard_triggers=triggers, speed_alerts_diagnostic_only=diagnostic_speed_only, sources=[source(cloth_path), *evidence], thresholds={"deformation_m": .01, "near_hand_proxy_m": .005, "preprobe_motion_m_max": .005}, proximity_is_contact_proxy_not_contact_certificate=True)
    out["valid"] = bool(deformation >= .01 and baseline_motion is not None and baseline_motion <= .005 and proximity and not any(v for k,v in triggers.items() if not(diagnostic_speed_only and k=="speed_trigger")))
    out["reason"] = "DEFORMED_CLOTH_WITH_NEAR_HANDS_AND_QUIET_BASELINE" if out["valid"] else "EFFECTIVE_INTERACTION_NOT_PROVEN"
    return out


def evaluate(item, history, is_v4):
    run = path(item["run"])
    result, core = read(run / "ordinary_skill_result.json"), read(run / "core_trial_result.json")
    actual_scene=read(run/"effective_scene.json")["asset"]["scene_config"]
    # The V2 quality exception is narrowly scoped to independent fixed-wall B
    # probes. Positive passage references retain their original quality gates.
    height_quality_only=bool(is_v4 and item.get("role")=="probe" and (actual_scene.get("wall")or{}).get("fixed")is True)
    evidence = {"label": -1, "reason": "UNKNOWN", "source_run_id": item["id"], "result_sources": [source(run / "ordinary_skill_result.json"), source(run / "core_trial_result.json")], "clean_complete_full_return": clean_complete(result, core, quality_required=not height_quality_only), "label_protocol_version": V4_EVIDENCE if is_v4 else LEGACY, "generic_motion_quality_annotation": result.get("acceptance", {}).get("motion_quality"), "fixed_wall_height_quality_annotation_only":height_quality_only, "motor_holds_are_labels": False}
    if not clean_complete(result, core, quality_required=not height_quality_only) or history.get("truncated_technical"):
        evidence.update(reason="INCOMPLETE_OR_FAILED_CONTROL_IS_UNKNOWN", physical_error=result.get("physical_error"), technical_error=result.get("technical_error"), full_return=result.get("acceptance", {}).get("full_return"))
        return evidence
    scene, binding = scene_binding(item, run)
    evidence["scene_binding"] = binding
    config = read(run / "run_config.json")
    protocol_path = path(config["standing_protocol"])
    protocol = read(protocol_path)
    evidence["actual_protocol"] = source(protocol_path)
    if is_v4 and protocol.get("core_protocol_data_version") != item["protocol_revision"]:
        evidence["reason"] = "ACTUAL_PROTOCOL_REVISION_MISMATCH"
        return evidence
    reference = item.get("reference_protocol") or protocol.get("core_v4_unified_reference_protocol")
    if is_v4 and (reference != REFERENCE or protocol.get("core_v4_unified_reference_protocol") != REFERENCE):
        evidence["reason"] = "UNREGISTERED_UNIFIED_REFERENCE"
        return evidence
    own_reference = item.get("role", "").startswith("reference") or item.get("role") in {"direct_pass", "unified_reference"}
    if is_v4 and (protocol.get("passage_side") != ("right" if own_reference else "center") or protocol.get("core_role") != ("reference_pass" if own_reference else "probe")):
        evidence["reason"] = "ACTUAL_REGISTERED_ROUTE_OR_ROLE_MISMATCH"
        return evidence
    if is_v4:
        nav_path = run / "core_navigation_map.json"
        nav = read(nav_path)["map"]
        feasible = float(nav.get("allowance_m", -1)) > 0 and float(nav.get("width_m", -1)) > 0
        evidence["registered_channel"] = dict(right_inside_only=True, left_fallback=False, feasible=feasible, measured_allowance_m=nav.get("allowance_m"), source=source(nav_path))
        if not feasible:
            evidence["reason"] = "REGISTERED_RIGHT_CHANNEL_GEOMETRICALLY_INFEASIBLE"
            return evidence
    evidence["protocol_identity_verified"] = True
    raw_return = raw_probe_return(run, history, quality_annotation_only=height_quality_only)
    evidence["independent_raw_return"] = raw_return
    if not raw_return["valid"]:
        evidence["reason"] = "RAW_RETURN_OR_GUARD_NOT_CLEAN"
        return evidence
    evidence["truth_transfer_eligible"] = True
    if own_reference:
        # Existing independent full-body + PointGoal + actual cloth release audit.
        from sim5090_core_dataset import _passage_proof
        proof = _passage_proof(run)
        if proof and proof.get("valid") is True and proof.get("full_body_record", {}).get("full_body") is True:
            evidence.update(label=1, reason="INDEPENDENT_FULL_BODY_POINTGOAL_RELEASE", passage_proof=proof, reference_protocol=reference if is_v4 else LEGACY)
            return evidence
    if not is_v4 or item.get("role") != "probe":
        evidence["reason"] = "NO_INDEPENDENT_PASSAGE_PROOF"
        return evidence
    coverage = wall_coverage(scene, protocol, reference, run, history)
    evidence["independent_wall_coverage"] = coverage
    if not coverage["valid"]:
        evidence["reason"] = "NO_INDEPENDENT_REGISTERED_CHANNEL_BLOCK_PROOF"
        return evidence
    initial_path = run / "core_initial_rigid_clearance.json"
    initial = read(initial_path) if initial_path.exists() else {}
    evidence["initial_rigid_clearance"] = initial
    if initial_path.exists():
        evidence["initial_rigid_clearance_source"] = source(initial_path)
    if initial.get("minimum_native_AABB_gap_m", -1) < .005:
        evidence["reason"] = "INITIAL_RIGID_CLEARANCE_NOT_VERIFIED"
        return evidence
    interaction = cloth_interaction(run, history)
    evidence["effective_physical_interaction"] = interaction
    if interaction["valid"]:
        evidence.update(label=0, reason="INDEPENDENT_WALL_COVERAGE_CLEAN_RETURN_CLOTH_MEDIATED_INTERACTION")
    else:
        evidence["reason"] = "WALL_EXISTS_BUT_INTERACTION_UNPROVEN"
    return evidence


def transfer_same_config_probes(episodes):
    """Only independent P truth, exact physical config AND actual scene hash.

    No cross-protocol, cross-split or opposite-side pseudo truth is constructed.
    The recipient must have a clean, complete probe and a causal history.
    """
    donors = [e for e in episodes if e["label"] == 1 and not e.get("disabled_reason")]
    for e in episodes:
        if e["role"] != "probe" or e["label"] != -1 or e.get("disabled_reason"):
            continue
        evidence = e["label_evidence"]
        if not evidence.get("truth_transfer_eligible") or not evidence.get("scene_binding"):
            continue
        matches = [p for p in donors if p["protocol_revision"] == e["protocol_revision"] and p["reference_protocol"] == e["reference_protocol"] and p["split"] == e["split"] and p["physical_config_id"] == e["physical_config_id"] and p["physical_family"] == e["physical_family"] and p["label_evidence"]["scene_binding"]["actual_physical_scene_sha256"] == evidence["scene_binding"]["actual_physical_scene_sha256"]]
        if matches:
            e["label"] = 1
            e["label_evidence"] = {**evidence, "label": 1, "reason": "EXACT_CONFIG_INDEPENDENT_REFERENCE_PASS_TRANSFER", "transfer": {"recipient_run": e["episode_id"], "recipient_dock_shift_m": e["dock_shift_m"], "donors": [{"episode_id": p["episode_id"], "physical_config_id": p["physical_config_id"], "protocol_revision": p["protocol_revision"], "dock_shift_m": p["dock_shift_m"], "passage_proof": p["label_evidence"]["passage_proof"], "result_sources": p["label_evidence"]["result_sources"]} for p in matches], "exact_physical_config_and_scene_hash_match": True, "source_side_only_match_used": False, "opposite_probe_truth_created": False}}


def collect(catalog, output, protocol):
    data = read(catalog)
    items = data if isinstance(data, list) else data.get("jobs", data.get("rows", []))
    selected, excluded = [], []
    for original in items:
        item = dict(original)
        revision = item.get("protocol_revision", "")
        is_v4 = revision.startswith("CORE_V4_")
        if not ((protocol == "legacy" and not is_v4) or protocol == revision or protocol == item.get("reference_protocol")):
            excluded.append({"id": item["id"], "reason": "OTHER_PROTOCOL"})
            continue
        item["physical_family"] = item.get("physical_family", item.get("matched_family"))
        if not item.get("physical_family") or not item.get("physical_config_id"):
            raise ValueError("MISSING_PHYSICAL_IDENTITY:" + item["id"])
        item["split"] = str(item["split"]).lower()
        if item["split"] not in SPLITS:
            raise ValueError("UNKNOWN_SPLIT:" + item["split"])
        item["protocol_revision"] = revision if is_v4 else LEGACY
        item["_is_v4"] = is_v4
        selected.append(item)
    if len({i["id"] for i in selected}) != len(selected):
        raise ValueError("DUPLICATE_EPISODE_ID")
    identities = {}
    for item in selected:
        for kind, identity in (("config", item["physical_config_id"]), ("family", item["physical_family"])):
            key = (kind, identity)
            if key in identities and identities[key] != item["split"]:
                raise ValueError("PHYSICAL_GROUP_CROSSES_SPLITS:" + str(key))
            identities[key] = item["split"]
    episodes, unavailable = [], []
    histories = output.parent / (output.stem + "_histories")
    for item in selected:
        run = path(item["run"])
        if not (run / "ordinary_skill_result.json").exists() or not (run / "core_trial_result.json").exists():
            unavailable.append({"id": item["id"], "status": "NOT_COMPLETE_OR_NOT_RUN", "label": -1})
            continue
        try:
            history = causal_history(item, histories)
        except Exception as exc:
            unavailable.append({"id": item["id"], "status": "HISTORY_UNAVAILABLE", "label": -1, "error": f"{type(exc).__name__}:{exc}"})
            continue
        disabled = item.get("disabled_reason") or ("HISTORICAL_TOPOLOGY_DISABLED" if not item["_is_v4"] and item["scene_id"] in PAUSED_LEGACY else "CURRENT_BI_C_SCOPE_PAUSED" if item["_is_v4"] and item["scene_id"].startswith("BI_C_") else None)
        if disabled:
            evidence = {"label": -1, "reason": disabled, "clean_complete_full_return": False}
        else:
            try:
                evidence = evaluate(item, history, item["_is_v4"])
            except Exception as exc:
                evidence = {"label": -1, "reason": "INDEPENDENT_EVIDENCE_NOT_VERIFIED", "error": f"{type(exc).__name__}:{exc}", "clean_complete_full_return": False}
        episodes.append(dict(episode_id=item["id"], run=str(run), scene_id=item["scene_id"], split=item["split"], physical_config_id=item["physical_config_id"], physical_family=item["physical_family"], protocol_revision=item["protocol_revision"], reference_protocol=item.get("reference_protocol", REFERENCE) if item["_is_v4"] else LEGACY, dock_shift_m=item.get("dock_shift_m"), role=item["role"], label=evidence["label"], history=history, label_evidence=evidence, formal_eligible=bool(item["_is_v4"] and item.get("formal_eligible") is True and not disabled), disabled_reason=disabled))
    transfer_same_config_probes(episodes)
    versions = sorted({i["protocol_revision"] for i in selected})
    if any(v.startswith("CORE_V4_") for v in versions) and LEGACY in versions:
        raise ValueError("V3_V4_POOLING_FORBIDDEN")
    if len(versions) > 1:
        for e in episodes:
            e["formal_eligible"] = False
    # Independent opposite conclusions on one exact configuration are a proof
    # conflict. Preserve both pieces of evidence without training on either.
    grouped = {}
    for e in episodes:
        grouped.setdefault((e["protocol_revision"], e["physical_config_id"]), []).append(e)
    for group in grouped.values():
        if {e["label"] for e in group} >= {0, 1}:
            conflict = [{"episode_id": e["episode_id"], "label": e["label"]} for e in group if e["label"] != -1]
            for e in group:
                e["label"] = -1
                e["label_evidence"] = dict(label=-1, reason="CONFLICTING_INDEPENDENT_EXACT_CONFIG_PROOFS", conflicts=conflict, original_evidence=e["label_evidence"])
    return dict(schema=SCHEMA, label_protocol_version=V4_EVIDENCE if protocol != "legacy" else LEGACY, collector_source=source(Path(__file__)), protocol_versions=versions, reference_protocols=sorted({e["reference_protocol"] for e in episodes}), protocol_selector=protocol, created_utc=datetime.now(timezone.utc).isoformat(), catalog=source(catalog), episodes=episodes, unavailable_runs=unavailable, excluded_runs=excluded, summary=dict(selected_runs=len(selected), episodes_with_history=len(episodes), label_counts={str(k): sum(e["label"] == k for e in episodes) for k in (0, 1, -1)}, independent_passage_runs=sum(e["label_evidence"]["reason"] == "INDEPENDENT_FULL_BODY_POINTGOAL_RELEASE" for e in episodes), exact_config_P_transfers=sum(e["label_evidence"]["reason"] == "EXACT_CONFIG_INDEPENDENT_REFERENCE_PASS_TRANSFER" for e in episodes), formal_eligible_episodes=sum(e["formal_eligible"] for e in episodes)), contract=dict(target="One obstacle binary label, not per-side classes", label_codes={"1": "P", "0": "B", "-1": "U"}, legacy_formal_pooling=False, multi_dock_revision_formal_pooling=False, new_development_formal_default=False, right_inside_only=True, left_fallback=False, infeasible_geometry_label=-1, motor_holds_are_not_B=True, global_rigid_callbacks_are_not_interaction=True, actual_truth_used_only_for_label_audit=True, causal_features="Existing Core 241-channel legal 20Hz ADVANCE/HOLD prefix; no truth or labels in observations", disabled_topology_not_training_data=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", required=True, help="Exact dock revision, registered reference ID, or legacy (never mixes legacy with V4)")
    args = parser.parse_args(argv)
    catalog, output = args.catalog.resolve(), args.output.resolve()
    if output == catalog:
        parser.error("Output must not overwrite the catalog")
    if output.exists() and read(output).get("schema") != SCHEMA:
        parser.error("Refusing to replace a historical or foreign output")
    result = collect(catalog, output, args.protocol)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({"output": str(output), "schema": SCHEMA, "protocol_versions": result["protocol_versions"], **result["summary"]}))
    return result


if __name__ == "__main__":
    main()
