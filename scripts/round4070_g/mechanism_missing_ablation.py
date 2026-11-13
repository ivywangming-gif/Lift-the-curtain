#!/usr/bin/env python3
"""Run the two missing registered M1 input-group ablations on frozen SIM5090 data."""

from __future__ import annotations

import json
import sys
import csv
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v2"
RESEARCH = ROOT / "research/round4070_comprehensive_traversability/sim5090_v2"
sys.path.insert(0, str(ROOT / "scripts/round4070_g"))
import mechanism_model_diagnostics as diagnostics  # noqa: E402
from run_sim5090_v1 import read, sha  # noqa: E402
from train_sim5090_screening_v2 import calibrate, fit, metrics, predict  # noqa: E402

SEEDS = (40700, 40701, 40702, 40703, 40704)
VARIANTS = ("remove_qdot", "add_cross_hand_fk_difference")


def add_cross_hand_differences(raw, valid, names, groups, lengths, train_ids):
    pairs = []
    for stem in ("hand_position_initial_b", "hand_delta_initial_b", "hand_velocity_initial_b"):
        for axis in ("x", "y", "z"):
            left_name = f"left_{stem}/{axis}"
            right_name = f"right_{stem}/{axis}"
            if left_name not in names or right_name not in names:
                raise RuntimeError(f"missing bilateral feature pair: {left_name}, {right_name}")
            pairs.append((left_name, right_name, f"{stem}_left_minus_right/{axis}"))
    raw_diff = np.zeros((len(raw), raw.shape[1], len(pairs)), dtype=np.float32)
    valid_diff = np.zeros(raw_diff.shape, dtype=bool)
    for j, (left_name, right_name, _) in enumerate(pairs):
        li, ri = int(np.flatnonzero(names == left_name)[0]), int(np.flatnonzero(names == right_name)[0])
        valid_diff[:, :, j] = valid[:, :, li] & valid[:, :, ri]
        raw_diff[:, :, j] = raw[:, :, li] - raw[:, :, ri]
    samples = []
    for j in range(len(pairs)):
        values = raw_diff[train_ids, :, j]
        mask = valid_diff[train_ids, :, j]
        selected = values[mask]
        if not selected.size:
            raise RuntimeError(f"no train-valid data for derived difference {pairs[j][2]}")
        samples.append((float(selected.mean()), max(float(selected.std()), 1e-6)))
    derived = np.zeros(raw_diff.shape, dtype=np.float32)
    for j, (mean, std) in enumerate(samples):
        mask = valid_diff[:, :, j]
        derived[:, :, j] = np.where(mask, np.clip((raw_diff[:, :, j] - mean) / std, -10, 10), 0.)
    return derived, valid_diff, [item[2] for item in pairs]


def metric_and_errors(cohort, y, probabilities, thresholds, roles):
    test_ids = roles["test"]
    decisions = np.where(probabilities[:, 2] >= thresholds[2]["high"], 1,
                         np.where(probabilities[:, 2] < thresholds[2]["low"], 0, -1))
    groups = [cohort["episodes"][i]["group"] for i in test_ids]
    score = diagnostics.grouped_interval(y[test_ids, 2], probabilities[test_ids, 2],
                                         thresholds[2], groups)
    errors = []
    for i in test_ids:
        if decisions[i] < 0:
            kind = "UNCERTAIN"
        elif y[i, 2] == 0 and decisions[i] == 1:
            kind = "FALSE_PASS"
        elif y[i, 2] == 1 and decisions[i] == 0:
            kind = "FALSE_REJECT"
        else:
            continue
        errors.append({"run_id": cohort["episodes"][i]["run_id"], "scene_id": cohort["episodes"][i]["scene_id"],
                       "physical_group": cohort["episodes"][i]["group"], "truth": int(y[i, 2]),
                       "prediction": int(decisions[i]), "error_type": kind,
                       "probability": float(probabilities[i, 2])})
    score["error_episodes"] = errors
    return score


def main():
    torch.set_num_threads(1)
    cohort, raw, valid, z, y, roles, observations, groups, mean, std, lengths, names = diagnostics.load_context()
    names = np.asarray(names).astype(str)
    all_input = np.concatenate([z, valid.astype(np.float32)], axis=-1)
    qdot_mask = np.asarray([name.startswith("qdot/") for name in names])
    if int(qdot_mask.sum()) != 29:
        raise RuntimeError(f"expected 29 qdot channels, got {int(qdot_mask.sum())}")
    qdot_x = diagnostics.build_x(raw, valid, mean, std, names, mask=qdot_mask)
    diff, diff_valid, diff_names = add_cross_hand_differences(raw, valid, names, groups, lengths, roles["train"])
    diff_x = np.concatenate([all_input, diff, diff_valid.astype(np.float32)], axis=-1)
    inputs = {
        "remove_qdot": (qdot_x, "Remove qdot channels and validity; all other channels unchanged"),
        "add_cross_hand_fk_difference": (diff_x, "All legal channels plus train-normalized left-minus-right hand position, delta and velocity (9 derived channels)"),
    }
    output_rows = []
    for variant in VARIANTS:
        x, description = inputs[variant]
        for seed in SEEDS:
            folder = OUT / "mechanism400_v1/feature_ablation" / variant / str(seed)
            folder.mkdir(parents=True, exist_ok=True)
            result_path = folder / "result.json"
            if result_path.exists():
                result = read(result_path)
                if (result.get("cohort_sha256") != sha(OUT / "screening400_cohort_v1.json")
                        or result.get("variant") != variant or result.get("seed") != seed
                        or sha(folder / "model.pt") != result.get("checkpoint_sha256")):
                    raise RuntimeError(f"existing ablation checkpoint/result mismatch: {folder}")
                result.update({
                    "input_channel_count": int(x.shape[-1]),
                    "base_training_source_sha256": read(OUT / "screening/screening400_v1/training_manifest.json")["source_sha256"],
                    "input_diagnostics_source_sha256": sha(Path(diagnostics.__file__)),
                    "runner_source_sha256_at_finalization": sha(Path(__file__)),
                })
                result_path.write_text(json.dumps(result, indent=2) + "\n")
            else:
                net, curve, seconds = fit("M1", x, y, roles, cohort, seed,
                                         folder / "unused_ssl_cache.pt", lengths)
                probabilities = predict(net, x, lengths)
                thresholds = [calibrate(y[roles["calibration"], j], probabilities[roles["calibration"], j])
                              for j in range(3)]
                score = metric_and_errors(cohort, y, probabilities, thresholds, roles)
                checkpoint = folder / "model.pt"
                torch.save({key: value.detach().cpu() for key, value in net.state_dict().items()}, checkpoint)
                (folder / "curves.json").write_text(json.dumps(curve, indent=2) + "\n")
                result = {
                    "schema": "round4070-g.sim5090.m1-input-ablation.v1", "method": "M1", "variant": variant,
                    "seed": seed, "status": "EXPLORATORY_EVALUATED", "description": description,
                    "added_difference_features": diff_names if variant == "add_cross_hand_fk_difference" else [],
                    "architecture": "same 1-layer GRU hidden=48, 80 supervised epochs max; AdamW lr=.001 wd=.01; clip=5; batch=16",
                    "input_channel_count": int(x.shape[-1]),
                    "cohort_sha256": sha(OUT / "screening400_cohort_v1.json"),
                    "training_manifest_sha256": sha(OUT / "screening/screening400_v1/training_manifest.json"),
                    "base_training_source_sha256": read(OUT / "screening/screening400_v1/training_manifest.json")["source_sha256"],
                    "input_diagnostics_source_sha256": sha(Path(diagnostics.__file__)),
                    "runner_source_sha256_at_finalization": sha(Path(__file__)),
                    "calibration": "per-target calibration split only; test never tunes thresholds",
                    "thresholds": thresholds, "supervised_training_seconds": seconds,
                    "balanced_accuracy_ci_unit": "whole physical configuration",
                    "test": score, "checkpoint_sha256": sha(checkpoint),
                }
                result_path.write_text(json.dumps(result, indent=2) + "\n")
                del net
                torch.cuda.empty_cache()
            score = result["test"]
            output_rows.append({"model": "M1", "variant": variant, "seed": seed, **{
                key: value for key, value in score.items() if key != "error_episodes"
            }, "source": "additional registered-config M1 input-group diagnostic"})
            print(json.dumps({"variant": variant, "seed": seed,
                              "test_ba": score["balanced_accuracy"], "test_coverage": score["coverage"],
                              "test_fp": score["fp"], "test_fn": score["fn"],
                              "test_uncertain": score["uncertain"]}), flush=True)

    ablation_path = RESEARCH / "FEATURE_GROUP_ABLATION.csv"
    with ablation_path.open(newline="", encoding="utf-8-sig") as stream:
        existing = list(csv.DictReader(stream))
    existing = [row for row in existing
                if not (row.get("variant") in VARIANTS and row.get("seed", "").isdigit())]
    diagnostics.write_csv(ablation_path, existing + output_rows)
    sensitivity_path = RESEARCH / "FEATURE_GROUP_SENSITIVITY.csv"
    with sensitivity_path.open(newline="", encoding="utf-8-sig") as stream:
        sensitivity = list(csv.DictReader(stream))
    sensitivity = [row for row in sensitivity if row.get("variant") != "remove_qdot"]
    for seed in SEEDS:
        result, state, _ = diagnostics.load_frozen("M1", seed)
        net = diagnostics.model("GRU", qdot_x.shape[-1])
        net.load_state_dict(state)
        net.eval()
        probabilities = predict(net, qdot_x, lengths)
        score = diagnostics.grouped_interval(y[roles["test"], 2], probabilities[roles["test"], 2],
                                             result["thresholds"][2],
                                             [cohort["episodes"][i]["group"] for i in roles["test"]])
        sensitivity.append({"model": "M1", "seed": seed, "variant": "remove_qdot", **score})
        del net
        torch.cuda.empty_cache()
    diagnostics.write_csv(sensitivity_path, sensitivity)
    (RESEARCH / "FEATURE_GROUP_ABLATION_ERROR_EPISODES.json").write_text(
        json.dumps({variant: [read(folder / "result.json")["test"]["error_episodes"]
                     for folder in sorted((OUT / "mechanism400_v1/feature_ablation" / variant).glob("*/"))
                     if (folder / "result.json").exists()]
                    for variant in VARIANTS}, indent=2) + "\n")
    print(json.dumps({"added_rows": len(output_rows), "variants": list(VARIANTS)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
