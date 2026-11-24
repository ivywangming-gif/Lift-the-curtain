"""Evaluate frozen V2 M0-M6 checkpoints on legal prefixes from V3 telemetry.

This is an exploratory transfer diagnostic. It does not calibrate a V3
sequential stopping rule and does not run a model in the physics controller.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from run_sim5090_v1 import ROOT, read, sha, write
from sim5090_observation import e1_bilateral
from train_sim5090_screening_v2 import METHODS, TARGETS, model, predict
from if_else_baseline import Reference, load_thresholds
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER

V2 = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v2"
MODEL_RUN = V2 / "screening/screening400_v1"
COHORT = V2 / "screening400_cohort_v1.json"
REFERENCE = V2 / "e1_adapter_diagnostic01.json"
SEEDS = (40700, 40701, 40702, 40703, 40704)
TARGETS = ("left", "right", "overall")


def _prefix_observation(raw, start, end, names_expected=None, groups_expected=None):
    from collision_clearance import _rotations

    times = raw["physics_time_s"]
    first_time, end_time = float(times[start]), float(times[end])
    indices = np.flatnonzero((times >= max(first_time, end_time - 2.0) - 1e-9)
                             & (np.arange(len(times)) >= start)
                             & (np.arange(len(times)) <= end))
    if len(indices) < 4:
        return None
    rotation, _ = _rotations(raw["root"][start:start + 1, 3:], 1e-4)
    rotation = rotation[0]
    values, names, groups, masks = [], [], [], []

    def add(value, feature_names, group, valid=True):
        value = np.asarray(value, dtype=float)
        if value.ndim == 1:
            value = value[:, None]
        if value.shape != (len(indices), len(feature_names)) or not np.isfinite(value).all():
            raise ValueError("Invalid V2-compatible prefix field: " + group)
        values.append(value)
        names.extend(feature_names)
        groups.extend([group] * len(feature_names))
        masks.append(np.full(value.shape, valid, dtype=bool))

    for field, prefix in (("q", "q"), ("qdot", "qdot"), ("q_cmd", "q_cmd"),
                          ("pd_effort_proxy", "effort")):
        for lo, hi, group in ((0, 15, "body"), (15, 22, "left"), (22, 29, "right")):
            add(raw[field][indices, lo:hi],
                [prefix + "/" + name for name in OFFICIAL_POLICY_JOINT_ORDER[lo:hi]], group)
    for side, hand_index in (("left", 0), ("right", 1)):
        hand = raw["hand_pos"][indices, hand_index]
        add((hand - raw["root"][start, :3]) @ rotation,
            [side + "_hand_position_initial_b/" + axis for axis in "xyz"], side)
        add((hand - raw["hand_pos"][start, hand_index]) @ rotation,
            [side + "_hand_delta_initial_b/" + axis for axis in "xyz"], side)
        add(raw["hand_vel"][indices, hand_index] @ rotation,
            [side + "_hand_velocity_initial_b/" + axis for axis in "xyz"], side)
    add(raw["root"][indices, 3:], ["base_orientation/" + axis for axis in "wxyz"], "body")
    for field in ("base_ang_vel_b", "base_lin_vel_b", "projected_gravity_b"):
        add(raw[field][indices], [field + "/" + axis for axis in "xyz"], "body")
    add(np.zeros((len(indices), 3)), ["imu_linear_acceleration/" + axis for axis in "xyz"],
        "body", False)
    observation = {
        "observations": np.concatenate(values, axis=1).astype(np.float32),
        "validity": np.concatenate(masks, axis=1),
        "timestamps": times[indices].copy(),
        "source_indices": indices,
        "feature_names": np.asarray(names),
        "feature_groups": np.asarray(groups),
    }
    if names_expected is not None and not np.array_equal(observation["feature_names"], names_expected):
        raise ValueError("Reconstructed V2 observation feature order does not match its frozen cohort")
    if groups_expected is not None and not np.array_equal(observation["feature_groups"], groups_expected):
        raise ValueError("Reconstructed V2 feature groups do not match its frozen cohort")
    return observation


def _load_references():
    frozen = read(REFERENCE)
    for name, digest in frozen["reference_hashes"].items():
        path = V2 / "g1" / name / "synchronized_bilateral_diagnostic.npz"
        if sha(path) != digest:
            raise ValueError("Frozen E1 reference changed: " + name)
    refs = {side: Reference(side, tuple(frozen["reference_hashes"]), value["progress_m"],
        np.asarray(value["effort_mean"]), value["tracking_rms"])
        for side, value in frozen["references"].items()}
    thresholds = load_thresholds(ROOT / "configs/proprioceptive_thresholds.json")
    return frozen, refs, thresholds


def _load_feature_contract():
    cohort = read(COHORT)
    first = cohort["episodes"][0]
    observations_path = ROOT / first["metadata_path"]
    with np.load(observations_path.parent / "observations.npz", allow_pickle=False) as stored:
        names, groups = stored["feature_names"].copy(), stored["feature_groups"].copy()
    with np.load(MODEL_RUN / "train_only_normalization.npz", allow_pickle=False) as stored:
        mean, std = stored["mean"].copy(), stored["std"].copy()
    if mean.shape != std.shape or mean.shape != names.shape or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Frozen V2 normalization and feature contract disagree")
    return cohort, names, groups, mean, std


def _predict_one(method, seed, values, lengths, input_dim):
    folder = MODEL_RUN / f"{method}_left_right_body_{seed}"
    result = read(folder / "result.json")
    checkpoint = folder / "model.pt"
    expected_hash = result.get("artifact_sha256", {}).get("model.pt")
    if not expected_hash or sha(checkpoint) != expected_hash:
        raise ValueError(f"Frozen V2 checkpoint hash mismatch: {method}/{seed}")
    model_kind = "GRU" if method in ("M1", "M3", "M4") else "CNN"
    network = model(model_kind, input_dim)
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    lengths = np.asarray(lengths, dtype=np.int64)
    max_length = int(lengths.max())
    padded = np.zeros((len(values), max_length, input_dim), dtype=np.float32)
    for index, value in enumerate(values):
        padded[index, :len(value)] = value
    probabilities = predict(network, padded, lengths)
    del network
    torch.cuda.empty_cache()
    if probabilities.shape != (len(values), 3):
        raise ValueError(f"Unexpected frozen V2 output shape: {method}/{seed}: {probabilities.shape}")
    return probabilities, sha(checkpoint), result["training_manifest_sha256"]


def run(run_path: Path, output: Path):
    summary = read(run_path / "summary.json")
    config = read(run_path / "run_config.json")
    if summary.get("native_usd_reopen_status") != "REOPENED":
        raise ValueError("V3 Native USD reopen check is required before model transfer analysis")
    with np.load(run_path / "synchronized_bilateral_diagnostic.npz", allow_pickle=False) as archive:
        raw = {key: archive[key] for key in archive.files}
    steps = read(run_path / "steps.json")
    count = min(len(steps), len(raw["q"]))
    phases = np.asarray([row["phase"] for row in steps[:count]])
    probe = np.flatnonzero(phases == "bilateral_bounded_probe")
    if not len(probe):
        raise ValueError("No actual legal continuous probe samples")
    start, stop = int(probe[0]), int(probe[-1])
    sample_indices = np.unique(np.r_[np.arange(start, stop + 1, 20), stop]).astype(int)
    cohort, names_expected, groups_expected, mean, std = _load_feature_contract()
    observations = []
    for end in sample_indices:
        item = _prefix_observation(raw, start, int(end), names_expected, groups_expected)
        if item is not None:
            observations.append(item)
        else:
            observations.append(None)
    valid_items = [item for item in observations if item is not None]
    if len(valid_items) < 4:
        raise ValueError("Insufficient causal prefixes for a transfer diagnostic")
    model_features = []
    for item in valid_items:
        selected = np.isin(item["feature_groups"], ("left", "right", "body"))
        z = np.clip((item["observations"] - mean) / std, -10., 10.)
        features = np.concatenate((z[:, selected], item["validity"][:, selected].astype(np.float32)), axis=1)
        model_features.append(features.astype(np.float32))
    lengths = [len(value) for value in model_features]

    frozen_ref, refs, thresholds = _load_references()
    e1_rows = []
    for item in valid_items:
        decisions = e1_bilateral(item, refs, thresholds)
        e1_rows.append(decisions)

    method_outputs = {}
    checkpoint_hashes = {}
    frozen_manifest_hash = sha(MODEL_RUN / "training_manifest.json")
    for method in METHODS:
        if method == "M0":
            continue
        seeds = []
        for seed in SEEDS:
            probabilities, digest, manifest_hash = _predict_one(
                method, seed, model_features, lengths, model_features[0].shape[1])
            if manifest_hash != frozen_manifest_hash:
                raise ValueError(f"Checkpoint manifest mismatch: {method}/{seed}")
            seeds.append(probabilities)
            checkpoint_hashes[f"{method}_{seed}"] = digest
        stacked = np.stack(seeds)
        method_outputs[method] = (stacked.mean(axis=0), stacked.std(axis=0, ddof=1))

    labels_path = run_path / "episode_labels_paired_v1.json"
    labels = read(labels_path).get("labels") if labels_path.exists() else None
    output.mkdir(parents=True, exist_ok=False)
    csv_path = output / "causal_prefix_predictions.csv"
    fields = ["sample_index", "probe_elapsed_s", "M0_left", "M0_right", "M0_overall"]
    for method in METHODS[1:]:
        for target in TARGETS:
            fields.extend((f"{method}_{target}_mean", f"{method}_{target}_std"))
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        valid_position = 0
        for end, item in zip(sample_indices, observations):
            if item is None:
                continue
            row = {"sample_index": int(end),
                "probe_elapsed_s": float(raw["physics_time_s"][end] - raw["physics_time_s"][start])}
            for target in TARGETS:
                row[f"M0_{target}"] = e1_rows[valid_position][target]
            for method, (avg, spread) in method_outputs.items():
                for index, target in enumerate(TARGETS):
                    row[f"{method}_{target}_mean"] = float(avg[valid_position, index])
                    row[f"{method}_{target}_std"] = float(spread[valid_position, index])
            writer.writerow(row)
            valid_position += 1

    manifest = {
        "schema": "SIM5090_V3_V2_FROZEN_CHECKPOINT_CAUSAL_PREFIX_TRANSFER_V1",
        "status": "EXPLORATORY_TRANSFER_ONLY",
        "run_id": run_path.name,
        "scene_id": config.get("scene_id"),
        "sampled_prefix_count": len(valid_items),
        "prefix_sampling_hz": 10.0,
        "history": "Actual 200 Hz V3 probe samples; at each sampled decision use the most recent up to 2 s, with the original probe-entry frame retained for body-relative features.",
        "outcome_labels": labels,
        "labels_used_for_inference": False,
        "v2_training_manifest_sha256": frozen_manifest_hash,
        "v2_normalization_sha256": sha(MODEL_RUN / "train_only_normalization.npz"),
        "v2_cohort_sha256": sha(COHORT),
        "v2_e1_reference_manifest_sha256": sha(REFERENCE),
        "v2_frozen_e1_sha256": sha(ROOT / "scripts/round4070_g/if_else_baseline.py"),
        "v2_frozen_thresholds_sha256": sha(ROOT / "configs/proprioceptive_thresholds.json"),
        "v2_checkpoint_sha256": checkpoint_hashes,
        "v3_raw_sha256": sha(run_path / "synchronized_bilateral_diagnostic.npz"),
        "v3_steps_sha256": sha(run_path / "steps.json"),
        "prediction_csv_sha256": sha(csv_path),
        "old_calibration_thresholds_applied": False,
        "adaptive_stopping_validated": False,
        "physics_steps_called": 0,
        "scope": "Frozen V2 scores on legal V3 prefixes for diagnostics and video annotation only. The V2 policy, input distribution, calibration, and fixed-window task differ; these scores cannot trigger V3 STOP/PASS or establish V3 performance.",
    }
    write(output / "transfer_manifest.json", manifest)
    print("SIM5090_V3_V2_PREFIX_TRANSFER", run_path.name, len(valid_items), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.run.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
