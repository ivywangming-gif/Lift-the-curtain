#!/usr/bin/env python3
"""Verify frozen model artifacts and replay videos; emit compact audit CSVs."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v2"
SCREEN = OUT / "screening/screening400_v1"
RESEARCH = ROOT / "research/round4070_comprehensive_traversability/sim5090_v2"
SEEDS = (40700, 40701, 40702, 40703, 40704)


def read_json(path: Path):
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def training_config_audit():
    manifest_path = SCREEN / "training_manifest.json"
    manifest = read_json(manifest_path)
    manifest_sha = sha256(manifest_path)
    rows = []
    for method in ("M0", "M1", "M2", "M3", "M4", "M5", "M6"):
        seeds = (0,) if method == "M0" else SEEDS
        for seed in seeds:
            folder = SCREEN / f"{method}_left_right_body_{seed}"
            result_path = folder / "result.json"
            pred_path = folder / "predictions.npz"
            result = read_json(result_path)
            if result.get("training_manifest_sha256") != manifest_sha:
                raise RuntimeError(f"training manifest mismatch: {folder}")
            for name, digest in result.get("artifact_sha256", {}).items():
                if sha256(folder / name) != digest:
                    raise RuntimeError(f"artifact hash mismatch: {folder / name}")
            overall = next(row for row in result["metrics"]
                           if row["split"] == "test" and row["target"] == "overall")
            ci = result.get("uncertainty", {}).get("balanced_accuracy_95pct")
            curve_path = folder / "curves.json"
            curve = read_json(curve_path)
            resources = [entry.get("resource", {}) for entry in curve if entry.get("resource")]
            if method != "M0":
                kind = "GRU" if method in ("M1", "M3", "M4") else "CNN"
                cache_path = SCREEN / f"ssl_{kind}_left_right_body_{seed}.pt"
                if cache_path.is_file():
                    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
                    resources.extend(entry.get("resource", {}) for entry in cache.get("curve", [])
                                     if entry.get("resource"))
            peak = {
                key: max((float(sample[key]) for sample in resources if key in sample), default=None)
                for key in ("gpu_mib", "rss_mib", "torch_peak_allocated_mib")
            }
            kind = "frozen E1 rule" if method == "M0" else (
                "1-layer GRU, hidden=48" if method in ("M1", "M3", "M4")
                else "5-block dilated residual CNN, hidden=48, dilation=1/2/4/8/16")
            if method in ("M2", "M3", "M4", "M5", "M6"):
                kind += "; TS2Vec-style hierarchical contrastive pretraining"
            if method in ("M4", "M5"):
                kind += "; matched SupCon"
            if method == "M6":
                kind += "; ordinary SupCon"
            not_applicable = "NOT_APPLICABLE_FROZEN_RULE" if method == "M0" else None
            rows.append({
                "method": method, "seed": seed, "view": result.get("view"),
                "architecture_and_objective": kind,
                "parameter_count": result.get("parameter_count", 0),
                "hidden": not_applicable or manifest["hidden"],
                "ssl_epochs": not_applicable or manifest["ssl_epochs"],
                "supervised_epochs": not_applicable or manifest["supervised_epochs"],
                "learning_rate": not_applicable or manifest["learning_rate"],
                "weight_decay": not_applicable or manifest["weight_decay"],
                "gradient_clip": not_applicable or manifest["gradient_clip"],
                "ssl_batch": not_applicable or manifest["ssl_batch"],
                "supervised_batch": not_applicable or manifest["supervised_batch"],
                "validation_rule": not_applicable or manifest["validation"],
                "calibration_rule": "Frozen E1 thresholds; no learned calibration" if method == "M0" else manifest["calibration"],
                "training_seeds": ";".join(map(str, manifest["seeds"])),
                "training_manifest_sha256": manifest_sha,
                "training_source_sha256": "FROZEN_RULE_NO_TRAINING_SOURCE" if method == "M0" else manifest["source_sha256"],
                "checkpoint_sha256": result.get("artifact_sha256", {}).get("model.pt", "FROZEN_RULE_NO_CHECKPOINT"),
                "prediction_sha256": sha256(pred_path), "result_sha256": sha256(result_path),
                "status": result["status"], "pretraining_cache_reused": result.get("pretraining_cache_reused"),
                "encoder_pretraining_seconds": result.get("encoder_pretraining_seconds"),
                "supervised_training_seconds": result.get("supervised_training_seconds"),
                "test_n": overall["n"], "test_fp": overall["fp"], "test_fn": overall["fn"],
                "test_uncertain": overall["uncertain"], "test_coverage": overall["coverage"],
                "test_balanced_accuracy": overall["balanced_accuracy"],
                "test_ba_ci_low": ci[0] if ci else None, "test_ba_ci_high": ci[1] if ci else None,
                "telemetry_peak_gpu_mib": peak["gpu_mib"], "telemetry_peak_rss_mib": peak["rss_mib"],
                "telemetry_peak_torch_allocated_mib": peak["torch_peak_allocated_mib"],
                "gpu": manifest["gpu_name"], "torch": manifest["torch_version"], "cuda": manifest["cuda_version"],
            })
    if len(rows) != 31:
        raise RuntimeError(f"expected 31 frozen model rows, found {len(rows)}")
    hashes = [row["checkpoint_sha256"] for row in rows if row["method"] != "M0"]
    if len(hashes) != 30 or len(set(hashes)) != 30:
        raise RuntimeError("checkpoint hashes are missing or not unique")
    write_csv(RESEARCH / "MODEL_TRAINING_CONFIG_AUDIT.csv", rows)
    return rows


def video_qa():
    plan = read_json(RESEARCH / "VIDEO_PLAN_400.json")
    rows = []
    checked = 0
    for record in plan:
        output = Path(record["output"])
        source_qa = read_json(output / "video_quality.json")
        overlay = read_json(output / "mechanism_overlay.json")["annotation"]["decode_quality"]
        targets = []
        for view, source_name in (("front", "front"), ("side", "side"), ("hand_closeup", "hand_closeup")):
            source_path = output / f"{source_name}.mp4"
            source_info = source_qa["views"][view]
            targets.append((f"{view}_source", source_path, source_info["mp4_sha256"],
                            source_info["decoded_frames"], source_qa["fps"], source_info["decoded_black_frames"],
                            source_info["pass_decode"], source_qa["resolution"]))
            key = f"{view}_annotated"
            info = overlay[key]
            targets.append((key, Path(info["path"]), info["sha256"], info["frames"], info["fps"],
                            info["black_frames"], info["pass_decode"], info["dimensions"]))
        info = overlay["combined"]
        combined = Path(info["path"])
        targets.append(("combined", combined, info["sha256"], info["frames"], info["fps"],
                        info["black_frames"], info["pass_decode"], info["dimensions"]))
        gallery_copy = RESEARCH / "METHOD_COMPARISON_VIDEOS" / f"{record['run_id']}_combined.mp4"
        targets.append(("method_gallery_copy", gallery_copy, info["sha256"], info["frames"], info["fps"],
                        info["black_frames"], info["pass_decode"], info["dimensions"]))
        for kind, path, expected, frames, fps, black, passed, dimensions in targets:
            actual = sha256(path) if path.is_file() else None
            valid = bool(passed and actual == expected and frames > 0 and fps and black == 0)
            if not valid:
                raise RuntimeError(f"video QA failed: {record['run_id']} {kind} {path}")
            rows.append({"run_id": record["run_id"], "scene_id": record["scene_id"], "video_kind": kind,
                         "path": str(path), "sha256": actual, "frames": frames, "fps": fps,
                         "duration_s": round(float(frames) / float(fps), 3),
                         "width": dimensions[0], "height": dimensions[1], "black_frames": black,
                         "pass_decode_and_hash": valid})
            checked += 1
    if len(plan) != 16 or checked != 128:
        raise RuntimeError(f"unexpected video QA scope: episodes={len(plan)}, files={checked}")
    write_csv(RESEARCH / "VIDEO_QA_16.csv", rows)
    return {"episodes": len(plan), "video_files_verified": checked,
            "source_views": 48, "annotated_views": 48, "combined_and_gallery_copies": 32,
            "physics_steps_called": 0, "all_hashes_and_decode_checks_pass": True}


def scene_coverage_check():
    with (RESEARCH / "SCENE56_COVERAGE_AND_VIDEO_INDEX.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["scene_id"] for row in rows]
    if len(rows) != 56 or len(set(ids)) != 56:
        raise RuntimeError(f"scene matrix coverage invalid: rows={len(rows)} unique={len(set(ids))}")
    video_scenes = 0
    for row in rows:
        paths = [value for value in row["video_path"].split(";") if value]
        if row["has_reliable_video"] == "True":
            if not paths or any(not Path(value).is_file() for value in paths):
                raise RuntimeError(f"scene video path invalid: {row['scene_id']}")
            video_scenes += 1
        elif paths:
            raise RuntimeError(f"video path listed while scene is not marked: {row['scene_id']}")
    return {"scene_rows": len(rows), "unique_scene_ids": len(set(ids)),
            "scenes_with_reliable_replay": video_scenes,
            "scenes_without_replay": len(rows) - video_scenes,
            "all_listed_video_paths_exist": True}


def matched_pair_config_keys():
    cohort = read_json(OUT / "screening400_cohort_v1.json")
    episodes = {row["run_id"]: row for row in cohort["episodes"]}
    pair_path = RESEARCH / "MATCHED_OPPOSITE_LABEL_PAIRS.csv"
    with pair_path.open(newline="", encoding="utf-8-sig") as stream:
        pairs = list(csv.DictReader(stream))
    for pair in pairs:
        for side in ("a", "b"):
            episode = episodes[pair[f"trial_{side}"]]
            pair[f"physical_group_{side}"] = episode["group"]
            pair[f"episode_seed_{side}"] = episode["seed"]
            pair[f"nuisance_match_key_{side}"] = episode["nuisance_match_key"]
            pair[f"geometry_material_nuisance_key_{side}"] = episode["geometry_material_nuisance_key"]
    write_csv(pair_path, pairs)
    return len(pairs)


def feature_ablation_audit():
    manifest = read_json(SCREEN / "training_manifest.json")
    rows = []
    root = OUT / "mechanism400_v1/feature_ablation"
    for variant in ("remove_qdot", "add_cross_hand_fk_difference"):
        for result_path in sorted((root / variant).glob("*/result.json")):
            folder = result_path.parent
            result = read_json(result_path)
            checkpoint = folder / "model.pt"
            actual_hash = sha256(checkpoint)
            if (result.get("status") != "EXPLORATORY_EVALUATED"
                    or actual_hash != result.get("checkpoint_sha256")
                    or result.get("base_training_source_sha256") != manifest["source_sha256"]
                    or result.get("cohort_sha256") != manifest["cohort_sha256"]):
                raise RuntimeError(f"supplementary ablation artifact mismatch: {folder}")
            metrics = result["test"]
            rows.append({"method": "M1", "variant": variant, "seed": result["seed"],
                         "input_channel_count": result["input_channel_count"],
                         "architecture": result["architecture"], "checkpoint_path": str(checkpoint),
                         "checkpoint_sha256": actual_hash, "result_sha256": sha256(result_path),
                         "training_manifest_sha256": result["training_manifest_sha256"],
                         "base_training_source_sha256": result["base_training_source_sha256"],
                         "input_diagnostics_source_sha256": result["input_diagnostics_source_sha256"],
                         "status": result["status"], "test_fp": metrics["fp"], "test_fn": metrics["fn"],
                         "test_uncertain": metrics["uncertain"], "test_coverage": metrics["coverage"],
                         "test_balanced_accuracy": metrics["balanced_accuracy"],
                         "test_ba_ci": json.dumps(metrics.get("balanced_accuracy_95pct")),
                         "test_error_run_ids": ";".join(entry["run_id"] for entry in metrics["error_episodes"])})
    if len(rows) != 10 or len({row["checkpoint_sha256"] for row in rows}) != 10:
        raise RuntimeError(f"expected 10 distinct supplementary ablation checkpoints, got {len(rows)}")
    write_csv(RESEARCH / "FEATURE_GROUP_ABLATION_ARTIFACT_AUDIT.csv", rows)
    return {"runs": len(rows), "unique_checkpoints": 10, "variants": 2,
            "all_checkpoint_hashes_match": True}


def main():
    models = training_config_audit()
    videos = video_qa()
    coverage = scene_coverage_check()
    pair_count = matched_pair_config_keys()
    ablations = feature_ablation_audit()
    payload = {"model_rows": len(models), "unique_learned_checkpoints": 30,
               "videos": videos, "scene_coverage": coverage,
               "matched_opposite_label_pairs_with_configuration_keys": pair_count,
               "supplementary_input_ablation_artifacts": ablations}
    (RESEARCH / "MECHANISM_FINAL_ARTIFACT_QA.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
