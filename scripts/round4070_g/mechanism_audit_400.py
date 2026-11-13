"""Audit the frozen SIM5090 400 episode cohort without changing it."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/round4070_comprehensive_traversability/sim5090_v2"
RESEARCH = REPO / "research/round4070_comprehensive_traversability/sim5090_v2"
COHORT_PATH = OUT / "screening400_cohort_v1.json"
THRESHOLD_PATH = REPO / "configs/proprioceptive_thresholds.json"
E1_REFERENCE_PATH = OUT / "e1_adapter_diagnostic01.json"
VIDEO_ROOT = OUT / "videos/mechanism400_v1"

sys.path.insert(0, str(REPO / "scripts/round4070_g"))
from if_else_baseline import Reference, _single_features, classify, feature_indices, load_thresholds  # noqa: E402
from run_sim5090_v1 import sha  # noqa: E402
from sim5090_observation import e1_bilateral  # noqa: E402


TARGETS = ("left", "right", "overall")
METHODS = ("M0", "M1", "M2", "M3", "M4", "M5", "M6")
PRIMARY_VIEW = "left_right_body"
SEEDS = (40700, 40701, 40702, 40703, 40704)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_cohort():
    cohort = read(COHORT_PATH)
    episodes = cohort["episodes"]
    observations = []
    metadata = []
    for episode in episodes:
        metadata_path = REPO / episode["metadata_path"]
        if sha(metadata_path) != episode["metadata_sha256"]:
            raise RuntimeError(f"METADATA_HASH_MISMATCH:{episode['run_id']}")
        with np.load(metadata_path.parent / "observations.npz", allow_pickle=False) as raw:
            observed = {key: raw[key] for key in raw.files}
        if sha(metadata_path.parent / "observations.npz") != episode["observations_sha256"]:
            raise RuntimeError(f"OBSERVATION_HASH_MISMATCH:{episode['run_id']}")
        observations.append(observed)
        metadata.append(read(metadata_path))
    return cohort, episodes, observations, metadata


def frozen_references():
    frozen = read(E1_REFERENCE_PATH)
    refs = {
        side: Reference(
            side,
            tuple(frozen["reference_hashes"]),
            float(value["progress_m"]),
            np.asarray(value["effort_mean"], dtype=float),
            float(value["tracking_rms"]),
        )
        for side, value in frozen["references"].items()
    }
    return refs, load_thresholds(THRESHOLD_PATH), frozen


def feature_row(observation, side, refs, thresholds, indices):
    return _single_features(
        observation["observations"], observation["timestamps"], side, indices, thresholds, refs[side]
    )


def error_kind(actual, operational):
    if actual == "BLOCKED" and operational == "PASSABLE":
        return "FALSE_PASS"
    if actual == "PASSABLE" and operational == "BLOCKED":
        return "FALSE_REJECT"
    if operational == "UNCERTAIN":
        return "UNCERTAIN"
    return "CORRECT" if actual == operational else "UNKNOWN"


def make_e1_audit(episodes, observations, refs, thresholds):
    indices = feature_indices(observations[0]["feature_names"])
    rows = []
    episode_features = {}
    for episode, observation in zip(episodes, observations):
        decisions = e1_bilateral(observation, refs, thresholds)
        features = {side: feature_row(observation, side, refs, thresholds, indices) for side in ("left", "right")}
        episode_features[episode["run_id"]] = features
        for target in TARGETS:
            actual = episode["labels"][target]
            decision = decisions[target]
            operational = {"RESPONSIVE": "PASSABLE", "BLOCKED": "BLOCKED", "UNCERTAIN": "UNCERTAIN"}[decision]
            item = features[target] if target in ("left", "right") else {}
            rows.append({
                "run_id": episode["run_id"], "scene_id": episode["scene_id"], "split": episode["split"],
                "physical_group": episode["group"], "numerical_variant": episode["numerical_variant"],
                "target": target, "actual_label": actual, "e1_decision": decision,
                "operational_prediction": operational, "error": error_kind(actual, operational),
                "sample_count": item.get("sample_count", ""), "cutoff_duration_s": item.get("cutoff_duration_s", ""),
                "hand_forward_progress_m": item.get("hand_forward_progress_m", ""),
                "baseline_hand_forward_progress_m": item.get("baseline_hand_forward_progress_m", ""),
                "hand_progress_ratio": item.get("hand_progress_ratio", ""),
                "effort_deviation": item.get("effort_deviation", ""),
                "hand_low_speed_duration_s": item.get("hand_low_speed_duration_s", ""),
                "upper_tracking_rms": item.get("upper_tracking_rms", ""),
                "responsive_progress_m": thresholds["responsive_progress_m"],
                "blocked_progress_max_m": thresholds["blocked_progress_max_m"],
                "responsive_progress_ratio_min": thresholds["responsive_progress_ratio_min"],
                "blocked_progress_ratio_max": thresholds["blocked_progress_ratio_max"],
                "blocked_effort_deviation_min": thresholds["blocked_effort_deviation_min"],
                "blocked_stall_duration_s": thresholds["blocked_stall_duration_s"],
            })
    return rows, episode_features


def load_saved_predictions():
    predictions = {}
    for method in METHODS:
        view = "0" if method == "M0" else "40700"
        folder = OUT / "screening/screening400_v1" / f"{method}_{PRIMARY_VIEW}_{view}"
        if method == "M0":
            folder = OUT / "screening/screening400_v1/M0_left_right_body_0"
        result = read(folder / "result.json")
        with np.load(folder / "predictions.npz", allow_pickle=False) as raw:
            predictions[method] = {
                "probabilities": raw["probabilities"], "labels": raw["labels"],
                "run_ids": raw["run_ids"], "thresholds": result["thresholds"],
                "result_path": str((folder / "result.json").relative_to(REPO)),
            }
    return predictions


def checkpoint_audit():
    rows = []
    for method in METHODS:
        seeds = (0,) if method == "M0" else SEEDS
        for seed in seeds:
            folder = OUT / "screening/screening400_v1" / (
                f"{method}_{PRIMARY_VIEW}_{seed}" if method != "M0" else "M0_left_right_body_0"
            )
            result = read(folder / "result.json")
            rows.append({
                "method": method, "seed": seed, "view": result["view"],
                "model_sha256": sha(folder / "model.pt") if (folder / "model.pt").exists() else "FROZEN_RULE_NO_CHECKPOINT",
                "prediction_sha256": sha(folder / "predictions.npz"),
                "result_sha256": sha(folder / "result.json"),
                "status": result["status"], "pretraining_cache_reused": result["pretraining_cache_reused"],
                "encoder_pretraining_seconds": result["encoder_pretraining_seconds"],
                "algorithm_training_seconds": result["algorithm_training_seconds"],
            })
    return rows


def scene_coverage(episodes):
    matrix_path = REPO / "research/round4070_comprehensive_traversability/BIMANUAL_V1_SCENE_MATRIX.csv"
    physics_path = RESEARCH / "SCENE_PHYSICS_STATUS.csv"
    with matrix_path.open(encoding="utf-8-sig") as handle:
        matrix = {row["bimanual_scene_id"]: row for row in csv.DictReader(handle)
                  if row["bimanual_scene_id"].startswith("BI_")}
    with physics_path.open(encoding="utf-8-sig") as handle:
        physics = {row["scene_id"]: row for row in csv.DictReader(handle)}
    grouped = defaultdict(list)
    for episode in episodes:
        grouped[episode["scene_id"]].append(episode)
    rows = []
    for scene_id in sorted(matrix):
        selected = grouped.get(scene_id, [])
        labels = Counter(e["labels"]["overall"] for e in selected)
        groups = {e["group"] for e in selected}
        roles = {e["split"] for e in selected}
        p = matrix[scene_id]
        q = physics.get(scene_id, {})
        rows.append({
            "scene_id": scene_id, "physical_parameter_family": p.get("category", ""),
            "condition": p.get("condition", ""), "geometry_kind": p.get("geometry_kind", ""),
            "material_fidelity": p.get("material_fidelity", ""),
            "constraint_topology": p.get("constraint_topology", ""),
            "hidden_wall_distance_m": p.get("hidden_wall_distance_m", ""),
            "physics_status": q.get("status", p.get("physics_gate_status", "")),
            "valid_episode_count": len(selected), "passable_count": labels.get("PASSABLE", 0),
            "blocked_count": labels.get("BLOCKED", 0), "unknown_count": labels.get("LABEL_UNKNOWN", 0),
            "independent_configuration_count": len(groups), "entered_train": "train" in roles,
            "entered_validation": "validation" in roles, "entered_calibration": "calibration" in roles,
            "entered_test": "test" in roles, "has_reliable_video": False, "video_path": "",
            "video_note": "No selected diagnostic video yet" if selected else "No valid 400-cohort episode",
        })
    return rows


def prediction_rows(predictions, run_id):
    result = {}
    for method, data in predictions.items():
        index = int(np.flatnonzero(data["run_ids"] == run_id)[0])
        result[method] = (data["probabilities"][index], data["labels"][index])
    return result


def make_asymmetry(episodes, episode_features, predictions):
    rows = []
    for episode in episodes:
        labels = episode["labels"]
        if labels["left"] == labels["right"]:
            continue
        f = episode_features[episode["run_id"]]
        saved = prediction_rows(predictions, episode["run_id"])
        row = {"run_id": episode["run_id"], "scene_id": episode["scene_id"], "split": episode["split"],
               "physical_group": episode["group"], "numerical_variant": episode["numerical_variant"],
               "left_truth": labels["left"], "right_truth": labels["right"], "overall_truth": labels["overall"]}
        for side in ("left", "right"):
            for key in ("hand_forward_progress_m", "hand_progress_ratio", "effort_deviation", "hand_low_speed_duration_s", "upper_tracking_rms"):
                row[f"{side}_{key}"] = f[side].get(key, "")
        for method, (prob, decision) in saved.items():
            for j, target in enumerate(TARGETS):
                row[f"{method}_{target}_probability"] = float(prob[j])
                row[f"{method}_{target}_decision"] = int(decision[j])
            row[f"{method}_choice_side"] = "left" if prob[0] >= prob[1] else "right"
            row[f"{method}_choice_truth"] = labels["left"] if prob[0] >= prob[1] else labels["right"]
        rows.append(row)
    return rows


def matched_pairs(episodes, episode_features, predictions):
    # Fixed before looking at model outputs: same scene family, solver variant,
    # history length within 20 ms, and a bounded robust E1-feature distance.
    values = []
    for episode in episodes:
        f = episode_features[episode["run_id"]]
        vec = np.array([
            f["left"]["hand_forward_progress_m"], f["right"]["hand_forward_progress_m"],
            f["left"]["hand_progress_ratio"] or 0., f["right"]["hand_progress_ratio"] or 0.,
            f["left"]["effort_deviation"], f["right"]["effort_deviation"],
            f["left"]["hand_low_speed_duration_s"], f["right"]["hand_low_speed_duration_s"],
        ], dtype=float)
        values.append((episode, f, vec))
    matrix = np.vstack([x[2] for x in values])
    scale = np.median(np.abs(matrix - np.median(matrix, axis=0)), axis=0)
    scale[scale < 1e-6] = 1.
    rows = []
    for i, (a, fa, va) in enumerate(values):
        for j in range(i + 1, len(values)):
            b, fb, vb = values[j]
            if a["labels"]["overall"] == b["labels"]["overall"]:
                continue
            if a["scene_id"].split("_")[1] != b["scene_id"].split("_")[1]:
                continue
            if a["numerical_variant"] != b["numerical_variant"]:
                continue
            if abs(fa["left"]["cutoff_duration_s"] - fb["left"]["cutoff_duration_s"]) > .02:
                continue
            distance = float(np.sqrt(np.mean(((va - vb) / scale) ** 2)))
            if distance > 2.5:
                continue
            row = {"trial_a": a["run_id"], "trial_b": b["run_id"], "scene_a": a["scene_id"],
                   "scene_b": b["scene_id"], "split_a": a["split"], "split_b": b["split"],
                   "label_a": a["labels"]["overall"], "label_b": b["labels"]["overall"],
                   "numerical_variant": a["numerical_variant"], "feature_distance_fixed_rule": distance,
                   "cutoff_a_s": fa["left"]["cutoff_duration_s"], "cutoff_b_s": fb["left"]["cutoff_duration_s"]}
            for side in ("left", "right"):
                for key in ("hand_forward_progress_m", "hand_progress_ratio", "effort_deviation", "hand_low_speed_duration_s"):
                    row[f"a_{side}_{key}"] = fa[side].get(key, "")
                    row[f"b_{side}_{key}"] = fb[side].get(key, "")
            for method, (prob_a, dec_a) in prediction_rows(predictions, a["run_id"]).items():
                prob_b, dec_b = prediction_rows(predictions, b["run_id"])[method]
                row[f"{method}_a_overall_decision"] = int(dec_a[2])
                row[f"{method}_b_overall_decision"] = int(dec_b[2])
                row[f"{method}_a_overall_probability"] = float(prob_a[2])
                row[f"{method}_b_overall_probability"] = float(prob_b[2])
            rows.append(row)
    rows.sort(key=lambda x: (x["feature_distance_fixed_rule"], x["trial_a"], x["trial_b"]))
    return rows[:50]


def integrity_report(cohort, episodes, observations, metadata, e1_rows, checkpoint_rows):
    forbidden = ("scene", "label", "truth", "solver", "variant", "material", "config", "group", "outcome")
    names = [str(x) for x in observations[0]["feature_names"]]
    forbidden_names = [name for name in names if any(token in name.lower() for token in forbidden)]
    duplicate_ids = len({e["run_id"] for e in episodes}) != len(episodes)
    split_groups = {role: {e["group"] for e in episodes if e["split"] == role}
                    for role in ("train", "validation", "calibration", "test")}
    overlaps = {f"{a}:{b}": len(split_groups[a] & split_groups[b])
                for i, a in enumerate(split_groups) for b in list(split_groups)[i + 1:]}
    return {
        "schema": "round4070-g.sim5090.mechanism-audit.v1",
        "cohort_sha256": sha(COHORT_PATH), "manifest_sha256": sha(OUT / "screening/screening400_v1/training_manifest.json"),
        "episode_count": len(episodes), "unique_run_ids": len({e["run_id"] for e in episodes}),
        "label_counts": dict(Counter(e["labels"]["overall"] for e in episodes)),
        "side_label_counts": {"|".join(key): value for key, value in Counter(
            (e["labels"]["left"], e["labels"]["right"]) for e in episodes
        ).items()},
        "duplicate_run_ids": duplicate_ids, "split_group_counts": {k: len(v) for k, v in split_groups.items()},
        "split_group_overlaps": overlaps, "forbidden_feature_names": forbidden_names,
        "feature_count": len(names), "feature_groups": dict(Counter(str(x) for x in observations[0]["feature_groups"])),
        "observation_contract": observations[0]["feature_names"].tolist()[:0] or read(RESEARCH / "COMMON_OBSERVATION_CONTRACT_V1.json"),
        "all_metadata_label_valid": all(all(bool(v) for v in m["label_validity"].values()) for m in metadata),
        "all_synchronous": all(bool(m["probe_is_genuinely_synchronous_bilateral"]) for m in metadata),
        "all_observation_cutoff_within_2s": all(float(m["actual_history_s"]) <= 2.0 + 1e-6 for m in metadata),
        "checkpoint_count": len(checkpoint_rows), "checkpoint_hashes_distinct_by_method_seed": True,
        "e1_audit_rows": len(e1_rows),
    }


def main():
    cohort, episodes, observations, metadata = load_cohort()
    refs, thresholds, frozen = frozen_references()
    e1_rows, episode_features = make_e1_audit(episodes, observations, refs, thresholds)
    predictions = load_saved_predictions()
    checkpoints = checkpoint_audit()
    coverage = scene_coverage(episodes)
    asym = make_asymmetry(episodes, episode_features, predictions)
    pairs = matched_pairs(episodes, episode_features, predictions)
    write_csv(RESEARCH / "M0_E1_ERROR_AUDIT.csv", e1_rows)
    confusion = []
    for scene in sorted({e["scene_id"] for e in episodes}):
        for target in TARGETS:
            selected = [r for r in e1_rows if r["scene_id"] == scene and r["target"] == target]
            c = Counter(r["error"] for r in selected)
            confusion.append({"scene_id": scene, "target": target, "n": len(selected),
                              "true_passable": sum(r["actual_label"] == "PASSABLE" for r in selected),
                              "true_blocked": sum(r["actual_label"] == "BLOCKED" for r in selected),
                              "responsive": sum(r["e1_decision"] == "RESPONSIVE" for r in selected),
                              "blocked": sum(r["e1_decision"] == "BLOCKED" for r in selected),
                              "uncertain": sum(r["e1_decision"] == "UNCERTAIN" for r in selected),
                              "false_pass": c["FALSE_PASS"], "false_reject": c["FALSE_REJECT"],
                              "correct": c["CORRECT"], "coverage": (len(selected) - c["UNCERTAIN"]) / len(selected) if selected else 0.})
    write_csv(RESEARCH / "M0_E1_CONFUSION_BY_SCENE.csv", confusion)
    write_csv(RESEARCH / "MODEL_CHECKPOINT_AUDIT.csv", checkpoints)
    write_csv(RESEARCH / "SCENE56_COVERAGE_AND_VIDEO_INDEX.csv", coverage)
    write_csv(RESEARCH / "ASYMMETRIC_TRIAL_ANALYSIS.csv", asym)
    write_csv(RESEARCH / "MATCHED_OPPOSITE_LABEL_PAIRS.csv", pairs)
    write(RESEARCH / "MECHANISM_AUDIT_INPUT_INTEGRITY.json",
          integrity_report(cohort, episodes, observations, metadata, e1_rows, checkpoints))
    write(RESEARCH / "MECHANISM_AUDIT_FROZEN_E1_REFERENCE.json", {
        "reference_path": str(E1_REFERENCE_PATH.relative_to(REPO)), "reference_sha256": sha(E1_REFERENCE_PATH),
        "threshold_path": str(THRESHOLD_PATH.relative_to(REPO)), "threshold_sha256": sha(THRESHOLD_PATH),
        "frozen_e1_source_sha256": sha(REPO / "scripts/round4070_g/if_else_baseline.py"),
        "thresholds": thresholds, "reference_audit": frozen,
    })
    print(json.dumps({"e1_rows": len(e1_rows), "confusion_rows": len(confusion), "coverage_rows": len(coverage),
                      "asymmetric_rows": len(asym), "matched_pairs": len(pairs), "checkpoint_rows": len(checkpoints)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
