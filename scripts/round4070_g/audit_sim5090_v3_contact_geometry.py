"""Classify recorded deformable triangles against verified native G1 colliders."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

from audit_sim5090_cloth import bind_library, prepared_parts, world_aabb
from collision_clearance import _rotations
from collision_geometry import triangle_collider_relation
from run_sim5090_v1 import sha


def audit(run: Path, library_path: Path, terminal_bilateral: Path | None = None,
          exclude_unmatched_terminal: bool = False) -> dict:
    library = bind_library(run, library_path)
    stage = Usd.Stage.Open(str(run / "g1_safety_scene.usd"))
    binding = json.loads(stage.GetPrimAtPath("/World/Bimanual").GetCustomDataByKey(
        "round4070BundleMetadataJson"))
    faces = []
    node_offset = 0
    for info in binding["infos"]:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(info["prim_path"]))
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if not np.all(counts == 3):
            raise ValueError("Expected triangular deformable surface topology")
        local_faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
        faces.extend((local_faces + node_offset).tolist())
        node_offset += len(info["rest_points"])
    faces = np.asarray(faces, dtype=np.int64)

    with np.load(run / "synchronized_bilateral_diagnostic.npz", allow_pickle=False) as data:
        robot_steps = data["step"].copy()
        body_positions = data["body_pos"].copy()
        body_quaternions = data["body_quat"].copy()
        robot_times = data["physics_time_s"].copy()
    with np.load(run / "synchronized_cloth_diagnostic.npz", allow_pickle=False) as data:
        cloth_steps = data["step"].copy()
        cloth_positions = data["positions"].copy()

    terminal_sha256 = None
    excluded_cloth_steps = []
    if (exclude_unmatched_terminal and terminal_bilateral is None
            and cloth_steps[-1] == robot_steps[-1] + 1):
        excluded_cloth_steps = [int(cloth_steps[-1])]
        cloth_steps, cloth_positions = cloth_steps[:-1], cloth_positions[:-1]
    if cloth_steps[-1] == robot_steps[-1] + 1:
        if terminal_bilateral is None:
            raise ValueError("The final cloth sample requires an exact-time terminal robot sample")
        with np.load(terminal_bilateral, allow_pickle=False) as data:
            if abs(float(data["physics_time_s"][0] - robot_times[-1]) - 0.005) > 1e-7:
                raise ValueError("Terminal robot sample does not match the final cloth timestamp")
            robot_steps = np.r_[robot_steps, cloth_steps[-1]]
            body_positions = np.concatenate((body_positions, data["body_pos"][:1]), axis=0)
            body_quaternions = np.concatenate((body_quaternions, data["body_quat"][:1]), axis=0)
        terminal_sha256 = sha(terminal_bilateral)

    indices = np.searchsorted(robot_steps, cloth_steps)
    if (np.any(indices >= len(robot_steps)) or not np.array_equal(robot_steps[indices], cloth_steps)
            or body_positions.shape[1] != len(library["body_names"])
            or cloth_positions.shape != (len(cloth_steps), node_offset, 3)
            or not np.isfinite(cloth_positions).all()):
        raise ValueError("Synchronized native collision and cloth history is incomplete")

    parts = prepared_parts(library)
    counts = Counter()
    per_body = defaultdict(Counter)
    candidate_count = 0
    exact_closed_intersections = 0
    conservative_overlaps = 0
    face_separated_pairs = 0
    pairs_without_face_separator = 0
    minimum_face_gap_lower_bound_m = float("inf")
    maximum_gap_s = float(np.diff(cloth_steps).max() * 0.005)
    for sample_index, (robot_index, nodes) in enumerate(zip(indices, cloth_positions)):
        if sample_index % 1000 == 0:
            print(f"CONTACT_GEOMETRY {sample_index}/{len(indices)} candidates={candidate_count}", flush=True)
        rotations, _ = _rotations(body_quaternions[robot_index], 1e-4)
        cloth_low, cloth_high = nodes.min(axis=0), nodes.max(axis=0)
        for part, geometry in parts:
            body_index = part["body_index"]
            rotation = rotations[body_index]
            body_position = body_positions[robot_index, body_index]
            world_low, world_high = world_aabb(geometry["aabb"], rotation, body_position)
            if np.any(cloth_high < world_low - 1e-8) or np.any(cloth_low > world_high + 1e-8):
                continue
            local_nodes = (nodes - body_position) @ rotation
            triangles = local_nodes[faces]
            bounds = np.asarray(geometry["aabb"])
            candidates = np.flatnonzero(
                np.all(triangles.max(axis=1) >= bounds[0] - 1e-8, axis=1)
                & np.all(triangles.min(axis=1) <= bounds[1] + 1e-8, axis=1))
            for triangle_index in candidates:
                relation = triangle_collider_relation(triangles[triangle_index], geometry,
                                                       penetration_tolerance=0.)
                status = relation["contact_status"]
                candidate_count += 1
                counts[status] += 1
                per_body[part["body_name"]][status] += 1
                if geometry["type"] == "convex" and status == "DISJOINT":
                    signed = (triangles[triangle_index] @ geometry["planes"][:, :3].T
                              + geometry["planes"][:, 3])
                    plane_gaps = signed.min(axis=0)
                    separating = plane_gaps[plane_gaps > 1e-9]
                    if len(separating):
                        face_separated_pairs += 1
                        minimum_face_gap_lower_bound_m = min(minimum_face_gap_lower_bound_m,
                                                             float(separating.max()))
                    else:
                        pairs_without_face_separator += 1
                if relation["intersects_closed"]:
                    if part.get("exact_intersection_allowed", True):
                        exact_closed_intersections += 1
                    else:
                        conservative_overlaps += 1

    if conservative_overlaps:
        status = "NOT_VERIFIED_CONSERVATIVE_ENVELOPE_OVERLAP"
    elif exact_closed_intersections:
        status = "CLOSED_GEOMETRIC_INTERSECTION_AT_RECORDED_SAMPLE"
    else:
        status = "NO_CLOSED_INTERSECTION_AT_RECORDED_SAMPLES"
    source_paths = [run / name for name in (
        "g1_safety_scene.usd", "asset_evidence.json", "native_body_inventory.json",
        "synchronized_bilateral_diagnostic.npz", "synchronized_cloth_diagnostic.npz")]
    if terminal_bilateral is not None:
        source_paths.append(terminal_bilateral)
    return {
        "schema": "SIM5090_V3_RECORDED_CLOTH_NATIVE_COLLISION_GEOMETRY_AUDIT_V1",
        "status": status,
        "physical_contact_claim": False,
        "scope": "Exact/conservative native collider geometry versus recorded cloth triangles at synchronized sampled timestamps; no continuous-time or PhysX-force claim",
        "sample_count": len(cloth_steps),
        "excluded_unmatched_terminal_cloth_steps": excluded_cloth_steps,
        "sample_interval_max_s": maximum_gap_s,
        "cloth_triangle_count": len(faces),
        "native_collision_shape_count": len(parts),
        "broadphase_candidate_pair_count": candidate_count,
        "candidate_relation_counts": dict(counts),
        "exact_closed_intersection_count": exact_closed_intersections,
        "conservative_envelope_overlap_count": conservative_overlaps,
        "candidate_pairs_with_face_plane_separation_bound": face_separated_pairs,
        "candidate_pairs_without_face_plane_separation_bound": pairs_without_face_separator,
        "minimum_candidate_face_plane_gap_lower_bound_m": (
            minimum_face_gap_lower_bound_m if face_separated_pairs == candidate_count else None),
        "relation_counts_by_body": {name: dict(value) for name, value in sorted(per_body.items())},
        "source_sha256": {str(path): sha(path) for path in source_paths},
        "native_library_sha256": sha(library_path),
        "auditor_sha256": sha(__file__),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--terminal-bilateral", type=Path)
    parser.add_argument("--exclude-unmatched-terminal", action="store_true",
                        help="Audit the exact common prefix; report exclusion of one unmatched final cloth sample")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Append-only audit output already exists: {args.output}")
    result = audit(args.run_root.resolve(), args.library.resolve(),
                   args.terminal_bilateral.resolve() if args.terminal_bilateral else None,
                   args.exclude_unmatched_terminal)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "status", "sample_count", "broadphase_candidate_pair_count",
        "candidate_relation_counts", "exact_closed_intersection_count",
        "conservative_envelope_overlap_count")}))


if __name__ == "__main__":
    main()
