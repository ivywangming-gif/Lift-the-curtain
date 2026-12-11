"""Bounded S7 surface-deformable initialization diagnostic, without G1.

Example: --source-run /path/to/PATCH3_S7 --run-root /new/evidence/path
         --variant both --seconds .3

Original and explicit cases share a seed and authored local geometry, separated
along Y. Explicit offsets follow PATCH3: rest=thickness/2, contact=rest+.005.
Optional --fit-support-to-strip changes only support width to strip width+.002
before reset, retaining collisions and the same seven top attachment vertices.
No velocity zeroing, contact filtering changes, probe, controller, or ledger.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
DT = .005
SUPPORT_EXTRA_WIDTH_M = .002
CASE_Y = {"original": -1.5, "explicit": 1.5}
LOCK_PATHS = (
    ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/coordinator.lock",
    ROOT / "outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue.lock",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "__iter__"):
        return [json_value(v) for v in value]
    return str(value)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(json_value(value), handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_arrays(path, **values):
    import numpy as np
    with Path(path).open("xb") as handle:
        np.savez_compressed(handle, **values)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resource_snapshot():
    # Limits and the two locks match run_sim5090_expa_minimal_native_probe.py.
    import psutil
    gpu = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    return dict(gpu=gpu, gpu_used_mib=int(gpu.split(",")[2].strip()),
                free_ram_mib=int(psutil.virtual_memory().available // (1024 ** 2)),
                disk_free_gib=psutil.disk_usage(str(ROOT)).free / (1024 ** 3),
                process_rss_mib=int(psutil.Process().memory_info().rss // (1024 ** 2)))


def resources_exceeded(snapshot):
    return (snapshot["gpu_used_mib"] > 24576 or snapshot["process_rss_mib"] > 36864
            or snapshot["free_ram_mib"] < 4096 or snapshot["disk_free_gib"] < 80)


def source_scenes(args):
    source = args.source_run.resolve()
    if source.is_dir():
        source /= "effective_scene.json"
    envelope = read_json(source)
    spec = envelope["asset"]["scene_config"]
    if (spec["scene_id"] != "BI_E_PVC_INDEPENDENT_PROXY"
            or spec["geometry"]["kind"] != "surface" or len(spec.get("sheets", [])) != 6
            or spec.get("wall") is not None
            or spec["topology"]["kind"] != "TOP_EDGE"
            or spec["topology"]["suspension"] != "STATIC"):
        raise ValueError("EXPECTED_S7_SIX_INDEPENDENT_TOP_FIXED_SURFACE_STRIPS")
    if any(k in spec["physics"] for k in ("surface_rest_offset_m", "surface_contact_offset_m")):
        raise ValueError("ORIGINAL_S7_MUST_RETAIN_AUTOMATIC_SURFACE_OFFSETS")
    source_args = args.source_args or source.with_name("run_config.json")
    if args.source_args is not None and not source_args.is_file():
        raise FileNotFoundError(source_args)
    original_args = read_json(source_args) if source_args.is_file() else {}
    seed = args.seed if args.seed is not None else original_args.get("seed")
    if not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
        raise ValueError("SOURCE_SEED_MISSING_OR_INVALID: supply --seed or --source-args")
    variants = ("original", "explicit") if args.variant == "both" else (args.variant,)
    scenes = {}
    for variant in variants:
        scene = copy.deepcopy(spec)
        # Per-strip center_y overrides the parent in expanded_sheets; shift both.
        scene["geometry"]["center_y_m"] += CASE_Y[variant]
        for strip in scene["sheets"]:
            if "center_y_m" in strip:
                strip["center_y_m"] += CASE_Y[variant]
        if variant == "explicit":
            rest = float(scene["physics"]["thickness_m"]) / 2
            if not math.isfinite(rest) or not 0 < rest < .025:
                raise ValueError("INVALID_S7_THICKNESS_FOR_PATCH3_OFFSETS")
            scene["physics"].update(surface_rest_offset_m=rest,
                                     surface_contact_offset_m=rest + .005)
        # The parent identifier describes the source, not this diagnostic case.
        from physics_scenes import physical_hash
        scene["physical_config_id"] = physical_hash(scene)
        scenes[variant] = scene
    return source, source_args, envelope, original_args, seed, scenes


def parameter_readback(stage):
    from pxr import Usd, UsdPhysics, PhysxSchema
    rows = []
    relevant = ("physics:", "physx", "omniphysics:", "pvcDiagnostic:")
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not (path.startswith("/World/PVC_") or prim.IsA(UsdPhysics.Scene)
                or path.startswith("/World/defaultGroundPlane")):
            continue
        attributes = {}
        for attr in prim.GetAttributes():
            if attr.GetName().startswith(relevant):
                attributes[attr.GetName()] = dict(value=json_value(attr.Get()),
                    authored=bool(attr.HasAuthoredValueOpinion()), custom=bool(attr.IsCustom()))
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            api = PhysxSchema.PhysxCollisionAPI(prim)
            for name, attr in (("restOffset", api.GetRestOffsetAttr()),
                               ("contactOffset", api.GetContactOffsetAttr())):
                attributes["schema_readback/" + name] = dict(
                    value=json_value(attr.Get()) if attr else None,
                    authored=bool(attr and attr.HasAuthoredValueOpinion()),
                    api_applied=bool(prim.HasAPI(PhysxSchema.PhysxCollisionAPI)))
        fallbacks = {}
        if prim.HasAPI("OmniPhysicsDeformableBodyAPI"):
            # Read registry fallbacks without applying an API to the live prim.
            for schema in ("PhysxBaseDeformableBodyAPI", "PhysxSurfaceDeformableBodyAPI",
                           "PhysxCollisionAPI"):
                definition = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(schema)
                if definition is None:
                    fallbacks[schema] = dict(registered=False)
                    continue
                values = {}
                for name in definition.GetPropertyNames():
                    prop = definition.GetSchemaPropertySpec(name)
                    if hasattr(prop, "default"):
                        attr = prim.GetAttribute(name)
                        values[name] = dict(schema_fallback=json_value(prop.default),
                            prim_value=json_value(attr.Get()) if attr else None,
                            authored=bool(attr and attr.HasAuthoredValueOpinion()))
                fallbacks[schema] = dict(registered=True, api_applied=bool(prim.HasAPI(schema)),
                                         attributes=values)
        relationships = {r.GetName(): [str(p) for p in r.GetTargets()]
                         for r in prim.GetRelationships()}
        rows.append(dict(path=path, type=prim.GetTypeName(), schemas=list(prim.GetAppliedSchemas()),
                         attributes=attributes, relationships=relationships,
                         registered_schema_fallbacks=fallbacks))
    return dict(prims=rows, solver_computed_offsets_observed=False,
                note="Schema fallback or unauthored sentinel is not a measured cooked offset. "
                     "Self collision within a sheet and collision between sheets are distinct. "
                     "Custom omniphysics solver/damping attributes are recorded as authored; "
                     "their presence alone does not establish solver consumption.")


def support_readback(stage, path):
    from pxr import Usd, UsdGeom, UsdPhysics
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsA(UsdGeom.Cube) or not prim.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("EXPECTED_TOP_SUPPORT_COLLISION_CUBE:" + path)
    if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
        raise RuntimeError("TOP_SUPPORT_COLLISION_DISABLED:" + path)
    cube_size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
    scale = prim.GetAttribute("xformOp:scale").Get()
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bound = box.ComputeWorldBound(prim).ComputeAlignedBox()
    return dict(path=path, min=list(bound.GetMin()), max=list(bound.GetMax()),
                collision_enabled=True, rigid_body_api=bool(prim.HasAPI(UsdPhysics.RigidBodyAPI)),
                cube_size=cube_size, scale=list(scale), local_size_m=[cube_size * abs(v) for v in scale],
                xform_ops={op.GetOpName(): json_value(op.Get())
                           for op in UsdGeom.Xformable(prim).GetOrderedXformOps()},
                annotation={a.GetName(): json_value(a.Get()) for a in prim.GetAttributes()
                            if a.GetName().startswith("pvcDiagnostic:")})


def attachment_readback(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise RuntimeError("TOP_ATTACHMENT_MISSING:" + path)
    indices = set()
    descendants = []
    for child in stage.Traverse():
        if str(child.GetPath()).startswith(path + "/"):
            attr = child.GetAttribute("omniphysics:vtxIndicesSrc0")
            if attr:
                indices.update(map(int, attr.Get() or []))
            descendants.append(str(child.GetPath()))
    return dict(path=path, local_vertex_indices=sorted(indices), descendants=descendants,
                attributes={a.GetName(): json_value(a.Get()) for a in prim.GetAttributes()
                            if a.GetName().startswith(("physx", "omniphysics:", "physics:"))},
                relationships={r.GetName(): [str(p) for p in r.GetTargets()]
                               for r in prim.GetRelationships()})


def fit_top_supports(stage, bundle):
    import numpy as np
    from pxr import Gf, Sdf, UsdGeom
    from omni.physx import get_physx_attachment_private_interface
    records = []
    if len(bundle.infos) != 6 or len(bundle.constraints) != 6:
        raise RuntimeError("EXPECTED_SIX_S7_TOP_SUPPORTS_AND_ATTACHMENTS")
    for info, config in zip(bundle.infos, bundle.configs):
        matches = [c for c in bundle.constraints if c["support_path"] == info.support_path]
        if len(matches) != 1 or matches[0]["mechanism"] != "WORLD_FIXED":
            raise RuntimeError("UNEXPECTED_S7_TOP_SUPPORT_MAPPING:" + info.prim_path)
        constraint = matches[0]
        before = support_readback(stage, info.support_path)
        attachment = attachment_readback(stage, constraint["attachment_path"])
        if before["rigid_body_api"] or attachment["local_vertex_indices"] != list(range(7)):
            raise RuntimeError("EXPECTED_STATIC_SUPPORT_AND_SEVEN_TOP_VERTICES")
        for key in ("enableDeformableVertexAttachments", "enableRigidSurfaceAttachments"):
            if attachment["attributes"].get("physxAutoDeformableAttachment:" + key) is not True:
                raise RuntimeError("TOP_ATTACHMENT_NOT_ENABLED:" + key)
        prim = stage.GetPrimAtPath(info.support_path)
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        width_axis = np.asarray(matrix.TransformDir(Gf.Vec3d(1, 0, 0)), dtype=float)
        width_scale = float(np.linalg.norm(width_axis))
        if (width_scale <= 0 or not np.allclose(np.abs(width_axis / width_scale), [0, 1, 0], atol=1e-7)
                or not math.isclose(width_scale, abs(before["scale"][0]), abs_tol=1e-7)):
            raise RuntimeError("TOP_SUPPORT_LOCAL_X_MUST_MAP_TO_WORLD_Y_WITHOUT_PARENT_SCALING")
        width = float(config["geometry"]["width_m"])
        target = width + SUPPORT_EXTRA_WIDTH_M
        scale_attr = prim.GetAttribute("xformOp:scale")
        old_scale = scale_attr.Get()
        if not scale_attr.Set(Gf.Vec3f(target / before["cube_size"], old_scale[1], old_scale[2])):
            raise RuntimeError("TOP_SUPPORT_SCALE_EDIT_FAILED:" + info.support_path)
        annotation = (
            ("fitSupportToStrip", Sdf.ValueTypeNames.Bool, True),
            ("stripWidthM", Sdf.ValueTypeNames.Double, width),
            ("totalExtraWidthM", Sdf.ValueTypeNames.Double, SUPPORT_EXTRA_WIDTH_M),
            ("targetWidthM", Sdf.ValueTypeNames.Double, target),
            ("originalLocalSizeM", Sdf.ValueTypeNames.Double3, Gf.Vec3d(*before["local_size_m"])),
            ("widthAxis", Sdf.ValueTypeNames.String, "local X / world Y"),
            ("sourceSheet", Sdf.ValueTypeNames.String, info.prim_path),
            ("hypothesisId", Sdf.ValueTypeNames.String, "H_SUPPORT_FOREIGN_TOP_OVERLAP"),
        )
        for name, kind, value in annotation:
            prim.CreateAttribute("pvcDiagnostic:" + name, kind, custom=True).Set(value)
        after = support_readback(stage, info.support_path)
        unchanged = all(before["xform_ops"][k] == v for k, v in after["xform_ops"].items()
                        if k != "xformOp:scale")
        if (not unchanged or before["local_size_m"][1:] != after["local_size_m"][1:]
                or not math.isclose(after["max"][1] - after["min"][1], target, abs_tol=1e-6)
                or not np.allclose(np.asarray(before["min"])[[0, 2]], np.asarray(after["min"])[[0, 2]], atol=1e-7, rtol=0)
                or not np.allclose(np.asarray(before["max"])[[0, 2]], np.asarray(after["max"])[[0, 2]], atol=1e-7, rtol=0)):
            raise RuntimeError("TOP_SUPPORT_FIT_CHANGED_OTHER_DIMENSIONS_OR_TRANSFORMS")
        records.append(dict(sheet_path=info.prim_path, before=before, after=after,
                            attachment_before=attachment))
    # Recompute native attachment/filter geometry after all six collider edits.
    interface = get_physx_attachment_private_interface()
    for record in records:
        before = record["attachment_before"]
        if not interface.update_auto_deformable_attachment(before["path"]):
            raise RuntimeError("TOP_ATTACHMENT_REFRESH_FAILED:" + before["path"])
        after = attachment_readback(stage, before["path"])
        if any(after[k] != before[k] for k in ("local_vertex_indices", "attributes", "relationships")):
            raise RuntimeError("TOP_ATTACHMENT_SELECTION_OR_SETTINGS_CHANGED:" + before["path"])
        record["attachment_after"] = after
    return records


def initial_geometry(stage, bundle):
    import numpy as np
    from pxr import UsdGeom
    cache = UsdGeom.XformCache()
    sheets, supports, points, layout = [], [], [], []
    start = 0
    for index, (info, sheet, faces) in enumerate(zip(bundle.infos, bundle.configs, bundle.faces)):
        prim = stage.GetPrimAtPath(info.prim_path)
        local = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float).T
        world = (np.c_[local, np.ones(len(local))] @ matrix.T)[:, :3]
        points.append(world)
        g = sheet["geometry"]
        fixed = set(info.requested_fixed_vertex_indices)
        layout.extend((index, i, i // g["columns"], i % g["columns"], i in fixed)
                      for i in range(len(local)))
        sheets.append(dict(path=info.prim_path, sheet_index=index, global_start=start,
                           node_count=len(local), columns=g["columns"], rows=g["rows"],
                           triangle_count=len(faces), min=world.min(0).tolist(), max=world.max(0).tolist()))
        start += len(local)
    support_paths = sorted({c["support_path"] for c in bundle.constraints})
    for path in support_paths:
        owners = [i for i, info in enumerate(bundle.infos) if info.support_path == path]
        if len(owners) != 1:
            raise RuntimeError("TOP_SUPPORT_OWNER_MISMATCH:" + path)
        supports.append(dict(support_readback(stage, path), sheet_index=owners[0]))
    if len(supports) != 6 or any(c["local_vertex_indices"] != list(range(7))
                                 for c in bundle.constraints):
        raise RuntimeError("UNEXPECTED_S7_TOP_ATTACHMENT_SELECTION")
    return np.concatenate(points), np.asarray(layout, dtype=np.int64), sheets, supports


def overlap_matrices(positions, sheets, supports):
    import numpy as np
    groups = [positions[s["global_start"]:s["global_start"] + s["node_count"]] for s in sheets]
    lo = np.asarray([p.min(0) for p in groups]); hi = np.asarray([p.max(0) for p in groups])
    slo = np.asarray([s["min"] for s in supports]); shi = np.asarray([s["max"] for s in supports])
    sheet_support = np.minimum(hi[:, None, :], shi) - np.maximum(lo[:, None, :], slo)
    support_support = np.minimum(shi[:, None, :], shi) - np.maximum(slo[:, None, :], slo)
    sheet_sheet = np.minimum(hi[:, None, :], hi) - np.maximum(lo[:, None, :], lo)
    inside, top_inside, nearest = [], [], []
    for s, p in zip(sheets, groups):
        hits = ((p[:, None, :] >= slo - 1e-7) & (p[:, None, :] <= shi + 1e-7)).all(2)
        inside.append(hits.sum(0).tolist()); top_inside.append(hits[:s["columns"]].sum(0).tolist())
        nearest.append([float(np.linalg.norm(p[:, None, :] - other[None, :, :], axis=2).min())
                        for other in groups])
    return dict(sheet_paths=[s["path"] for s in sheets], support_paths=[s["path"] for s in supports],
                sheet_sheet_axis_overlap_m=sheet_sheet, sheet_support_axis_overlap_m=sheet_support,
                support_support_axis_overlap_m=support_support,
                sheet_support_nodes_inside=inside, sheet_support_top_nodes_inside=top_inside,
                sheet_sheet_nearest_node_distance_m=nearest,
                interpretation="Geometric world AABBs: positive axis value means overlap; negative "
                "means gap. Right-angle S7 support cubes are axis aligned in world. Counts include "
                "boundaries. Nearest-node distance is not triangle distance. These are not cooked "
                "contact/penetration reports; attachment collision filters are in parameter readback.")


def verify_fitted_support_clearance(overlap, supports, sheets):
    import numpy as np
    owners = np.asarray([s["sheet_index"] for s in supports])
    foreign = np.arange(len(sheets))[:, None] != owners[None, :]
    hits = np.asarray(overlap["sheet_support_top_nodes_inside"])
    clearance = -np.asarray(overlap["sheet_support_axis_overlap_m"])[..., 1]
    support_gap = -np.asarray(overlap["support_support_axis_overlap_m"])[..., 1]
    if (np.any(hits[foreign]) or np.any(clearance[foreign] <= 1e-6)
            or np.any(support_gap[~np.eye(len(supports), dtype=bool)] <= 1e-6)
            or any(hits[owner, j] != sheets[owner]["columns"] for j, owner in enumerate(owners))):
        raise RuntimeError("FITTED_SUPPORT_FOREIGN_OVERLAP_OR_OWN_TOP_COVERAGE_FAILED")
    return dict(foreign_top_nodes_inside=0, own_top_nodes_inside=[int(hits[i, j]) for j, i in enumerate(owners)],
                min_foreign_sheet_support_y_clearance_m=float(clearance[foreign].min()),
                min_support_support_y_gap_m=float(support_gap[~np.eye(len(supports), dtype=bool)].min()),
                note="Authored geometric separation; automatic cooked contact envelopes remain unmeasured")


def nodal_metrics(positions, velocities, authored, layout, sheets, bundle):
    import numpy as np
    speed = np.linalg.norm(velocities, axis=1)
    finite_speed = np.isfinite(speed)
    def distribution(values):
        good = values[np.isfinite(values)]
        return dict(zip(("q0", "q50", "q90", "q95", "q99", "q100"),
                        np.quantile(good, [0, .5, .9, .95, .99, 1]).tolist())) if len(good) else None
    peak = None
    if finite_speed.any():
        node = int(np.argmax(np.where(finite_speed, speed, -np.inf)))
        si, local, row, col, fixed = map(int, layout[node])
        peak = dict(global_node=node, sheet_index=si, sheet_path=sheets[si]["path"],
                    local_node=local, row=row, column=col, top_attached=bool(fixed),
                    speed_mps=float(speed[node]), position_world_m=positions[node].tolist(),
                    velocity_world_mps=velocities[node].tolist())
    finite = bool(np.isfinite(positions).all() and np.isfinite(velocities).all())
    return dict(finite=finite, nonfinite_speed_count=int((~finite_speed).sum()), peak=peak,
                speed_quantiles_mps=distribution(speed),
                per_sheet_speed_quantiles_mps=[distribution(speed[layout[:, 0] == i]) for i in range(len(sheets))],
                max_displacement_from_authored_m=float(np.linalg.norm(positions-authored, axis=1).max()),
                max_neighbor_stretch=bundle.max_neighbor_stretch(positions, authored) if finite else None,
                attachment_drift_from_authored_m=bundle.constraint_drifts(positions, authored) if finite else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True,
                        help="S7 episode directory or its effective_scene.json")
    parser.add_argument("--source-args", type=Path, help="Defaults to sibling run_config.json")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--variant", choices=("original", "explicit", "both"), default="both")
    parser.add_argument("--seconds", type=float, choices=(.3, 1.), default=.3)
    parser.add_argument("--seed", type=int, help="Defaults to original run_config seed, shared by cases")
    parser.add_argument("--fit-support-to-strip", action="store_true",
                        help="Before reset, fit support local-X width to strip width + 2 mm total")
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts/round4070_g")]
    source, source_args, envelope, original_args, seed, scenes = source_scenes(args)
    run = args.run_root.resolve()
    run.mkdir(parents=True, exist_ok=False)
    from lift_curtain.experiments.stage_log import StageLogger
    logger = StageLogger(run)
    app = sim = None
    locks, frames, callbacks, resources = [], [], [], []
    callback_phase = "before_reset"
    summary = dict(schema="SIM5090_EXPA_PVC_CLOSURE_RESULT_V1", status="NOT_COMPLETED",
                   physics_only=True, robot_instantiated=False, controller_instantiated=False,
                   formal_eligible=False, truth_feedback_to_control=False,
                   seed=seed, variants=list(scenes), physics_dt_s=DT, sampling_hz=200,
                   requested_seconds=args.seconds, explicit_steps_executed=0,
                   ledger_access=False, velocity_zeroing=False,
                   fit_support_to_strip=args.fit_support_to_strip,
                   solver_computed_offsets_observed=False)
    try:
        for path in LOCK_PATHS:
            handle = path.open("a+")
            locks.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Acquire the established single-Kit locks, without opening queue ledgers.
        before = resource_snapshot(); resources.append(dict(stage="preflight", **before))
        if resources_exceeded(before):
            raise RuntimeError("GLOBAL_RESOURCE_PREFLIGHT_FAILED")
        archive = run / "sources"; archive.mkdir()
        source_paths = [Path(__file__), source, ROOT / "scripts/round4070_g/physics_scene_builder.py",
                        ROOT / "scripts/round4070_g/physics_scenes.py",
                        ROOT / "scripts/round4070_fixed_probe_benchmark/structural_curtain_asset.py",
                        ROOT / "scripts/round4070_g/run_sim5090_expa_minimal_native_probe.py",
                        ROOT / "lift_curtain/experiments/stage_log.py"]
        if source_args.is_file():
            source_paths.append(source_args)
        provenance = []
        for i, path in enumerate(source_paths):
            target = archive / f"{i:02d}_{path.name}"
            with target.open("xb") as handle:
                handle.write(path.read_bytes())
            provenance.append(dict(source=str(path.resolve()), archive=str(target.relative_to(run)), sha256=sha(target)))
        registration = dict(schema="SIM5090_EXPA_PVC_CLOSURE_V1", source_files=provenance,
            source_effective_scene_sha256=sha(source), source_scene_sha256=envelope.get("source_sha256"),
            source_physical_config_id=envelope["asset"]["scene_config"].get("physical_config_id"),
            source_args=original_args, seed=seed, source_seed=original_args.get("seed"),
            variants=list(scenes), case_y_translations_m=CASE_Y, duration_s=args.seconds, dt_s=DT,
            explicit_offset_rule="surface_rest_offset_m=thickness_m/2; surface_contact_offset_m=rest+.005",
            top_support_collision="Enabled static colliders and seven original top vertices per strip; "
                                  "optional width edit followed by native auto-attachment refresh before reset",
            support_policy=dict(fit_support_to_strip=args.fit_support_to_strip,
                target_width_rule="physical strip width + .002 m TOTAL (1 mm per side)",
                edited_axis="support local X, validated world Y", other_dimensions_and_transforms="unchanged",
                annotation_prefix="pvcDiagnostic:", collisions_enabled=True, attachment_enabled=True),
            paired_initial_state="Same authored local geometry and seed; activated positions/velocities measured separately",
            hypothesis="Automatic offsets/inter-strip collision and overlapping top supports are separate hypotheses; no fix assumed",
            support_hypothesis=dict(id="H_SUPPORT_FOREIGN_TOP_OVERLAP",
                claim="Builder support width strip+.080 m intersects adjacent strip tops; width strip+.002 m "
                      "removes foreign authored geometry overlap without removing own top attachment",
                comparison="Compare unmodified-support both run against fitted-support both run, same source, seed, "
                           "duration and offset variants; test startup peak reduction, no repair assumed",
                predicted_s7=dict(original_foreign_top_y_overlap_m=.018657450633347,
                    fitted_foreign_top_y_clearance_m=.020342549366653,
                    fitted_support_support_y_gap_m=.019342549366653),
                limits="Geometric overlap is not proof of solver impulse; automatic offsets and PhysX nondeterminism remain"),
            resource_limits=dict(gpu_mib=24576, process_rss_mib=36864, free_ram_mib_min=4096, disk_free_gib_min=80),
            locks=[str(p) for p in LOCK_PATHS], ledger_access=False, formal_eligible=False)
        write_json(run / "REGISTRATION.json", registration)
        write_json(run / "scene_specs.json", scenes)
        logger.mark("BEFORE_APP", details=dict(variants=list(scenes), seed=seed, physics_only=True))
        import numpy as np
        import torch
        from isaaclab.app import AppLauncher
        launch_parser = argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(launch_parser)
        launch_args = launch_parser.parse_args([])
        launch_args.headless = True; launch_args.device = "cuda:0"
        app = AppLauncher(launch_args, multi_gpu=False).app
        after_app = resource_snapshot(); resources.append(dict(stage="after_app", **after_app))
        logger.mark("AFTER_APP", details=after_app)
        if resources_exceeded(after_app):
            raise RuntimeError("GLOBAL_RESOURCE_LIMIT")
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationContext, SimulationCfg
        from isaacsim.core.utils.stage import get_current_stage
        from isaacsim.core.simulation_manager import SimulationManager
        import omni.kit.app
        from pxr import Gf, UsdGeom, UsdPhysics
        from physics_scene_builder import array, create_scene

        def seed_all():
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

        seed_all()
        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=4, device="cuda:0"))
        ground = sim_utils.CuboidCfg(size=(8., 8., .1), collision_props=
                                    sim_utils.CollisionPropertiesCfg(contact_offset=.005, rest_offset=0.))
        ground.func("/World/defaultGroundPlane", ground, translation=(0., 0., -.05))
        stage = get_current_stage(); UsdGeom.SetStageMetersPerUnit(stage, 1.)
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                scene = UsdPhysics.Scene(prim)
                scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
                scene.CreateGravityMagnitudeAttr().Set(9.81)
        cases = {}
        for variant, spec in scenes.items():
            seed_all()
            bundle = create_scene(stage, spec, prim_root="/World/PVC_" + variant)
            support_edits = fit_top_supports(stage, bundle) if args.fit_support_to_strip else []
            authored, layout, sheets, supports = initial_geometry(stage, bundle)
            folder = run / variant; folder.mkdir(); (folder / "states_200hz").mkdir()
            overlap = overlap_matrices(authored, sheets, supports)
            fit_check = verify_fitted_support_clearance(overlap, supports, sheets) if args.fit_support_to_strip else None
            write_json(folder / "SUPPORT_COLLIDER_READBACK.json", dict(
                fit_support_to_strip=args.fit_support_to_strip, edits=support_edits, supports=supports,
                fitted_clearance_check=fit_check, attachments=[attachment_readback(stage, c["attachment_path"])
                                                             for c in bundle.constraints]))
            write_arrays(folder / "authored_geometry.npz", positions=authored, edges=bundle.edges,
                         node_layout=layout, faces=np.concatenate([f + o for f, o in zip(bundle.faces, bundle.offsets)]))
            write_json(folder / "geometry.json", dict(sheets=sheets, supports=supports,
                constraints=bundle.constraints, node_layout_columns=["sheet_index", "local_node", "row", "column", "fixed"],
                note="Authored world geometry, before reset; shared builder material and attachment preserved"))
            write_json(folder / "initial_overlap_authored.json", overlap)
            cases[variant] = dict(bundle=bundle, authored=authored, layout=layout, sheets=sheets,
                                  supports=supports, folder=folder)
        if len(cases) == 2:
            left, right = cases["original"], cases["explicit"]
            a = left["authored"] - [0, CASE_Y["original"], 0]
            b = right["authored"] - [0, CASE_Y["explicit"], 0]
            delta = float(np.abs(a-b).max())
            clearance = min(s["min"][1] for s in right["supports"]) - max(s["max"][1] for s in left["supports"])
            summary.update(paired_authored_max_abs_delta_m=delta, cross_case_support_y_clearance_m=clearance)
            if delta > 1e-9 or clearance < 1.:
                raise RuntimeError("PAIRED_AUTHORED_GEOMETRY_OR_Y_SEPARATION_MISMATCH")
        write_json(run / "PARAMETERS_before_reset.json", parameter_readback(stage))
        if not stage.GetRootLayer().Export(str(run / "authored_scene.usd")):
            raise RuntimeError("AUTHORED_SCENE_EXPORT_FAILED")
        logger.mark("AFTER_SCENE", details=dict(cases=len(cases), sheets_per_case=6, native_probes=0))

        def clock_snapshot():
            return dict(context_time_s=float(sim.current_time), context_step=int(sim.current_time_step_index),
                        native_time_s=float(SimulationManager.get_simulation_time()),
                        native_step=int(SimulationManager.get_num_physics_steps()), callback_count=len(callbacks))

        with (run / "physics_callbacks.jsonl").open("x", encoding="utf-8") as callback_file:
            def tick(dt):
                if callback_file.closed:
                    return
                event = dict(index=len(callbacks) + 1, phase=callback_phase, dt_s=float(dt))
                callbacks.append(event)
                callback_file.write(json.dumps(event) + "\n"); callback_file.flush()
            sim.add_physics_callback("pvc_initialization_tick_audit", tick)
            clocks = {"before_reset": clock_snapshot()}
            callback_phase = "reset"
            sim.reset()
            clocks["immediately_after_reset"] = clock_snapshot()
            summary["reset_physics_callback_count"] = len(callbacks)
            logger.mark("AFTER_RESET", details=clocks["immediately_after_reset"])
            callback_phase = "activation"
            omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
                "isaacsim.core.experimental.prims", True)
            for variant, case in cases.items():
                case["deform"] = case["bundle"].make_deformable()
                data = case["deform"].get_nodal_positions()
                initial = array(data[0])[0].copy()
                velocity = array(case["deform"].get_nodal_velocities())[0].copy()
                if initial.shape != case["authored"].shape:
                    raise RuntimeError("RUNTIME_NODE_LAYOUT_MISMATCH:" + variant)
                case["initial"], case["initial_velocity"] = initial, velocity
                write_arrays(case["folder"] / "post_activation.npz", positions=initial, velocities=velocity,
                             native_rest_positions=array(data[2])[0] if data[2] is not None else np.empty((0, 3)))
                write_json(case["folder"] / "initial_overlap_post_activation.json",
                           overlap_matrices(initial, case["sheets"], case["supports"]))
            clocks["after_activation"] = clock_snapshot()
            write_json(run / "RESET_CLOCKS.json", dict(checkpoints=clocks,
                interpretation="No warmup ticks subtracted. Step zero is post reset/view activation, not authored rest."))
            write_json(run / "PARAMETERS_after_activation.json", parameter_readback(stage))
            baseline_callbacks = len(callbacks)
            count = int(round(args.seconds / DT))
            callback_phase = "explicit"
            with (run / "telemetry_200hz.jsonl").open("x", encoding="utf-8") as telemetry:
                for step in range(count + 1):
                    if step:
                        sim.step(render=False)
                        summary["explicit_steps_executed"] = step
                        if step == 1:
                            logger.mark("FIRST_PHYSICS_STEP", details=clock_snapshot())
                    stamp = clock_snapshot()
                    for variant, case in cases.items():
                        positions = array(case["deform"].get_nodal_positions()[0])[0].copy()
                        velocities = array(case["deform"].get_nodal_velocities())[0].copy()
                        path = case["folder"] / "states_200hz" / f"{step:06d}.npz"
                        write_arrays(path, positions=positions, velocities=velocities,
                                     step=np.int64(step), elapsed_s=np.float64(step * DT))
                        row = dict(variant=variant, step=step, elapsed_since_activation_s=step * DT,
                                   clock=stamp, raw_nodes=str(path.relative_to(run)),
                                   **nodal_metrics(positions, velocities, case["authored"], case["layout"],
                                                   case["sheets"], case["bundle"]))
                        telemetry.write(json.dumps(json_value(row), allow_nan=False) + "\n"); telemetry.flush()
                        frames.append(row)
                        if not row["finite"]:
                            raise RuntimeError("NONFINITE_NATIVE_NODAL_STATE:" + variant)
                    if step % 40 == 0 or step == count:
                        snapshot = resource_snapshot(); resources.append(dict(step=step, **snapshot))
                        logger.heartbeat(progress=step/count, details=dict(step=step, resources=snapshot))
                        if resources_exceeded(snapshot):
                            raise RuntimeError("GLOBAL_RESOURCE_LIMIT")
            summary.update(status="COMPLETED_NATIVE_INITIALIZATION_DIAGNOSTIC",
                           explicit_physics_callback_count=len(callbacks) - baseline_callbacks,
                           total_physics_callback_count=len(callbacks), final_clock=clock_snapshot())
            sim.remove_physics_callback("pvc_initialization_tick_audit")
        peaks = {}
        for variant, case in cases.items():
            records = [r for r in frames if r["variant"] == variant]
            peak = max(records, key=lambda r: r["peak"]["speed_mps"])
            explicit_peak = max(records[1:], key=lambda r: r["peak"]["speed_mps"])
            peaks[variant] = dict(initial=records[0], peak_including_activation=peak,
                                  peak_explicit_steps=explicit_peak)
        summary["peaks"] = peaks
        if len(cases) == 2:
            left, right = cases["original"], cases["explicit"]
            summary["post_activation_pair_delta"] = dict(
                max_abs_position_delta_m=float(np.abs(left["initial"] - [0, CASE_Y["original"], 0]
                    - (right["initial"] - [0, CASE_Y["explicit"], 0])).max()),
                max_abs_velocity_delta_mps=float(np.abs(left["initial_velocity"]-right["initial_velocity"]).max()),
                note="Measured, not forced equal after different collision-offset activation")
        write_json(run / "PARAMETERS_final.json", parameter_readback(stage))
    except BaseException as exc:
        summary.update(status="FAILED_DIAGNOSTIC", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        raise
    finally:
        try:
            summary.update(recorded_frames=len(frames), total_physics_callback_count=len(callbacks), resource_samples=resources)
            write_json(run / "SUMMARY.json", summary)
            logger.finalize(status="PASS" if summary["status"].startswith("COMPLETED") else "FAIL",
                            details=dict(status=summary["status"], formal_eligible=False))
        finally:
            try:
                try:
                    if sim is not None:
                        sim._disable_app_control_on_stop_handle = True
                        if sim.physics_callback_exists("pvc_initialization_tick_audit"):
                            sim.remove_physics_callback("pvc_initialization_tick_audit")
                finally:
                    if app is not None:
                        app.close()
            finally:
                for handle in reversed(locks):
                    handle.close()
    print("PVC_DIAGNOSTIC_RESULT", str(run / "SUMMARY.json"), flush=True)


if __name__ == "__main__":
    main()
