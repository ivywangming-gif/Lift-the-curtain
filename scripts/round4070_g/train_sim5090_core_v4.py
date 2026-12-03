"""CPU-only Core V4 training; no simulator, GPU, Test selection or side labels.

Dataset handoff contract (Sagan): {schema, protocol_versions, episodes: [
 {episode_id, split, physical_config_id, physical_family, label: 0|1|-1,
  history: {observations_path, observations_sha256, ...}, label_evidence}]}
Paths may be absolute, repo-relative, or cohort-directory-relative. Protocol
versions are a list of identifiers (a version->metadata mapping also works).
An optional episode protocol_revision/protocol_version or history protocol_version
must agree with that declaration. Disabled episodes are excluded; formal_eligible
must also be true when that optional field is supplied in formal mode.
Only explicit episode/history is_free_response=true or label_evidence
free_response=true qualifies for the frozen normal-response regression.

Formal V4 requires one explicitly selected/registered dock revision consistent
with SCOPE.json and SELECTED_PROTOCOL.json (protocol_revision, reference_protocol),
>=2 independent P/B families AND configs in Train, >=1 each in Validation.
Exploratory can use a small real
labeled old-protocol cohort, always reported as DEVELOPMENT_ONLY. Response
mode uses Train only, including U, and never uses classification labels.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
import csv
import fcntl
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sim5090_core_v4_models import (ABLATIONS, HORIZONS, MAIN_METHODS, METHODS,
                                   REGIONS, CoreV4Memory, make_model, response_layout)
from sim5090_predictive_memory import canonicalize, response_targets
from sim5090_predictive_memory_v5 import planned_response_mask
from sim5090_core_rules import CoreRules, DEFAULT as RULE_DEFAULT

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COHORT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/cohort.json"
V4_PROTOCOL_PATTERN = r"CORE_V4_DOCK_[0-9]+(?:_[A-Z0-9]+)*"
SEEDS = list(range(50900, 50905))
PREFIXES = (.5, 1., 2., 3., 5., 8., 12., 20., 30.)
SOURCE_NAMES = ("train_sim5090_core_v4.py", "sim5090_core_v4_models.py",
                "sim5090_core_models.py", "sim5090_predictive_memory.py",
                "sim5090_predictive_memory_v5.py", "sim5090_core_rules.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_torch(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def usable_episode(e, mode):
    return not e.get("disabled_reason") and (mode != "formal" or e.get("formal_eligible", True))


def validate_cohort(cohort, mode, selected_protocol=None, scope=None):
    if not cohort.get("schema") or not isinstance(cohort.get("episodes"), list):
        raise ValueError("CORE_V4_COHORT_SCHEMA_REQUIRED")
    declared = cohort.get("protocol_versions", [])
    if not isinstance(declared, (list, dict)) or not declared:
        raise ValueError("Explicit protocol_versions required")
    versions = set(declared)
    if not all(isinstance(v, str) and v for v in versions):
        raise ValueError("Protocol identifiers must be nonempty strings")
    ids, partitions = set(), {k: {} for k in ("physical_config_id", "physical_family", "observations_sha256")}
    for e in cohort["episodes"]:
        required = ("episode_id", "split", "physical_config_id", "physical_family", "label", "history", "label_evidence")
        if any(k not in e for k in required) or e["episode_id"] in ids:
            raise ValueError("Missing episode fields or duplicate episode_id")
        ids.add(e["episode_id"])
        if type(e["label"]) is not int or e["label"] not in (-1, 0, 1):
            raise ValueError("Obstacle label must be integer 0, 1 or -1")
        if e["split"] not in ("train", "validation", "calibration", "test", "confirmation"):
            raise ValueError("Unknown split")
        history = e["history"]
        if not isinstance(history, dict) or not history.get("observations_path") or not history.get("observations_sha256"):
            raise ValueError("A hash-pinned legal history is required")
        version = e.get("protocol_revision", e.get("protocol_version", history.get("protocol_version")))
        if version is not None and version not in versions:
            raise ValueError("Episode protocol differs from protocol_versions")
        for field, table in partitions.items():
            key = history[field] if field == "observations_sha256" else e[field]
            if not key or not isinstance(key, str):
                raise ValueError("Nonempty physical identities and history hashes required")
            if key in table and table[key] != e["split"]:
                raise ValueError("CORE_V4_PHYSICAL_FAMILY_OR_HISTORY_SPLIT_LEAKAGE")
            table[key] = e["split"]
    support = {s: {str(y): {key: len({e[key] for e in cohort["episodes"]
                                        if e["split"] == s and e["label"] == y and usable_episode(e, mode)})
                             for key in ("physical_config_id", "physical_family")}
                   for y in (0, 1)} for s in ("train", "validation")}
    if mode == "formal":
        if len(versions) != 1 or not all(re.fullmatch(V4_PROTOCOL_PATTERN, v) for v in versions):
            raise ValueError("FORMAL_REQUIRES_SINGLE_REGISTERED_V4_PROTOCOL")
        if selected_protocol is None or scope is None:
            raise ValueError("FORMAL_REQUIRES_EXPLICIT_SCOPE_AND_SELECTED_PROTOCOL")
        selected = selected_protocol.get("protocol_revision", selected_protocol.get("protocol_version", selected_protocol.get("selected_protocol")))
        if selected not in versions or selected_protocol.get("registered") is False:
            raise ValueError("FORMAL_PROTOCOL_NOT_EXPLICITLY_SELECTED")
        reference = scope.get("reference_protocol", {}).get("id")
        chosen_reference = selected_protocol.get("reference_protocol")
        if isinstance(chosen_reference, dict):
            chosen_reference = chosen_reference.get("id")
        if not reference or chosen_reference != reference:
            raise ValueError("SELECTED_PROTOCOL_SCOPE_REFERENCE_MISMATCH")
        references = set(cohort.get("reference_protocols", []))
        references.update(e["reference_protocol"] for e in cohort["episodes"] if e.get("reference_protocol"))
        if references != {reference}:
            raise ValueError("COHORT_SCOPE_REFERENCE_MISMATCH")
        for split, minimum in (("train", 2), ("validation", 1)):
            if any(n < minimum for cls in support[split].values() for n in cls.values()):
                raise ValueError("FORMAL_INSUFFICIENT_INDEPENDENT_P_B_GROUPS: " + json.dumps(support))
    return support


def resolve_history(path, cohort_path):
    p = Path(path)
    candidates = [p] if p.is_absolute() else [ROOT / p, cohort_path.parent / p]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(path)


def load_histories(cohort, cohort_path, mode):
    """Only Train/Validation NPZs are opened; Test/Calibration stay unopened."""
    data, schema = [], None
    splits = ("train",) if mode == "response" else ("train", "validation")
    legal_feature = re.compile(
        r"(?:(?:position|velocity|target|effort|tracking_error)/[a-z0-9_]+_joint"
        r"|(?:left|right)/(?:reference_progress/x|hand_fk/[xyz]|delta/[xyz]|velocity/[xyz])"
        r"|body/(?:(?:imu_angular_velocity|projected_gravity|odometry_velocity)_[xyz]|ankle_fk_height)"
        r"|action/(?:base_(?:forward|lateral|yaw_rate)|upper_reference_\d+)"
        r"|known_plan/(?:100ms|250ms|500ms)/upper_reference_\d+"
        r"|v5_phase/(?:STAND_SETTLE|ADVANCE|HOLD|RETRACT|REFERENCE_PASSAGE)"
        r"|candidate/(?:left|right)|observation/valid)")
    for e in cohort["episodes"]:
        if e["split"] not in splits or not usable_episode(e, mode):
            continue
        meta = e["history"]
        p = resolve_history(meta["observations_path"], cohort_path)
        if sha(p) != meta["observations_sha256"]:
            raise ValueError("CORE_V4_FROZEN_HISTORY_CHANGED: " + str(p))
        with np.load(p, allow_pickle=False) as a:
            names, groups = a["feature_names"].tolist(), a["feature_groups"].tolist()
            x, t, phase = a["observations"].copy(), a["timestamps"].copy(), a["phase"].copy()
        if schema is not None and schema != (names, groups):
            raise ValueError("CORE_V4_FEATURE_SCHEMA_DIFFERS")
        schema = names, groups
        if len(names) != len(set(names)) or not all(legal_feature.fullmatch(n) for n in names):
            raise ValueError("Only existing legal proprio/action features allowed")
        if set(groups) != {"left", "right", "body", "action"} or len(groups) != len(names):
            raise ValueError("Legal feature groups required")
        if x.ndim != 2 or x.shape != (len(t), len(names)) or phase.shape != t.shape or len(t) < 2:
            raise ValueError("Invalid legal history shape")
        if not np.isfinite(x).all() or not np.isfinite(t).all() or not np.allclose(np.diff(t), .05, atol=1e-6, rtol=0):
            raise ValueError("Expected finite continuous legal 20Hz observations")
        if not np.isin(phase, ["ADVANCE", "HOLD"]).all():
            raise ValueError("Post-cutoff/retraction/passage observations forbidden")
        candidates = [i for i, n in enumerate(names) if n.startswith("candidate/")]
        if candidates and np.any(x[:, candidates] != 0):
            raise ValueError("Future passage-side candidate hints forbidden in probe input")
        if "cutoff_s" in meta and t[-1] > float(meta["cutoff_s"]) + 1e-7:
            raise ValueError("History exceeds recorded causal cutoff")
        if mode == "formal" and (meta.get("truncated_technical") or meta.get("probe_complete") is False):
            raise ValueError("Technical/truncated history cannot enter a formal fit")
        data.append(dict(e=e, x=torch.tensor(x, dtype=torch.float32),
                         t=torch.tensor(t, dtype=torch.float64), phase=phase,
                         history_path=str(p)))
    if schema is None or not any(r["e"]["split"] == "train" for r in data):
        raise ValueError("No actual Train histories available")
    return data, *schema


def normalization(train, names, groups):
    x = torch.cat([canonicalize(r["x"], names, groups) for r in train])
    mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-4)
    left, right = ([i for i, g in enumerate(groups) if g == side] for side in ("left", "right"))
    if len(left) != len(right):
        raise ValueError("Unpaired legal arm features")
    pair = torch.cat((x[:, left], x[:, right]))
    mean[left] = mean[right] = pair.mean(0)
    std[left] = std[right] = pair.std(0, unbiased=False).clamp_min(1e-4)
    return mean, std


def prefix_indices(t):
    requested = t.new_tensor(PREFIXES) + t[0]
    ids = torch.searchsorted(t, requested, right=True) - 1
    return torch.unique(torch.cat((ids[(requested <= t[-1]) & (ids >= 0)], torch.tensor([len(t) - 1]))))


def responses(row, names, fields):
    """Preserve Core V1 target/phase/current-known-plan masking exactly."""
    target, mask = response_targets(row["x"], row["t"], fields)
    phase = torch.tensor([{"ADVANCE": 0, "HOLD": 1}.get(str(p), 2) for p in row["phase"]])
    mask = planned_response_mask(row["t"], phase, mask)
    commands = [i for i, n in enumerate(names) if n.startswith("action/upper_reference_")]
    if not commands:
        raise ValueError("Recorded current upper references required")
    for k, (dt, horizon) in enumerate(zip(HORIZONS, ("100ms", "250ms", "500ms"))):
        plan_names = ["known_plan/" + horizon + "/" + names[i].split("/", 1)[1] for i in commands]
        if not all(n in names for n in plan_names):
            raise ValueError("Current-known-plan channels missing")
        at = torch.searchsorted(row["t"], row["t"] + dt - 1e-7).clamp(max=len(row["x"]) - 1)
        known, executed = row["x"][:, [names.index(n) for n in plan_names]], row["x"][at][:, commands]
        mask[:, k] &= (known - executed).abs().max(-1).values <= .04
    return target, mask


def is_free_response(row):
    e = row["e"]
    return (e.get("is_free_response") is True or e["history"].get("is_free_response") is True
            or isinstance(e["label_evidence"], dict) and e["label_evidence"].get("free_response") is True)


def fit_normal_response(train, names, groups, fields):
    """One small frozen ridge regression; every fitted statistic is Train-free only."""
    free = [r for r in train if r["e"]["split"] == "train" and is_free_response(r)]
    if not free:
        return None
    mean, std = normalization(free, names, groups)
    records = [(r, *responses(r, names, fields)) for r in free]
    known = [target[mask] for _, target, mask in records if mask.any()]
    if not known:
        return None
    scale = torch.cat(known).std(0, unbiased=False).clamp_min(.001)
    weights = []
    for k in range(3):
        designs, targets = [], []
        for r, target, mask in records:
            z = ((canonicalize(r["x"], names, groups) - mean) / std).clamp(-10, 10)
            designs.append(torch.cat((z, torch.ones(len(z), 1)), -1)[mask[:, k]])
            targets.append((target[:, k] / scale)[mask[:, k]])
        a, b = torch.cat(designs).double(), torch.cat(targets).double()
        if not len(a):
            return None
        weights.append(torch.linalg.solve(a.T @ a + .01 * torch.eye(a.shape[1], dtype=torch.float64), a.T @ b).float())
    return dict(weights=torch.stack(weights), mean=mean, std=std, scale=scale,
                source_history_sha256=[r["e"]["history"]["observations_sha256"] for r in free],
                source_episode_ids=[r["e"]["episode_id"] for r in free],
                fitted_using="EXPLICIT_TRAIN_FREE_RESPONSES_ONLY", ridge=.01)


def normal_residual_features(row, normal, names, groups, layout):
    """At time t compare achieved delta with a prediction made at t-h, never t+h."""
    fields = [i for r in REGIONS for i in layout[r]]
    target, mask = responses(row, names, fields)
    z = ((canonicalize(row["x"], names, groups) - normal["mean"]) / normal["std"]).clamp(-10, 10)
    design = torch.cat((z, torch.ones(len(z), 1)), -1)
    features = torch.zeros(len(z), 18)
    for k, dt in enumerate(HORIZONS):
        at = torch.searchsorted(row["t"], row["t"] + dt - 1e-7)
        valid = mask[:, k]
        error = target[:, k] / normal["scale"] - design @ normal["weights"][k]
        start = 0
        for region_index, region in enumerate(REGIONS):
            width = len(layout[region])
            c = 2 * (k * 3 + region_index)
            features[at[valid], c] = error[valid, start:start + width].square().mean(-1).sqrt().clamp(max=10)
            features[at[valid], c + 1] = 1.
            start += width
    return features


def rule_baselines(data, names):
    """Frozen engineering candidates, with abstention instead of finalize's forced B."""
    runs = []
    for kind, window in (("E1", 0.), ("E2", .1), ("E2", .3), ("E2", .5)):
        rows = []
        for row in data:
            rule = CoreRules(names, kind, window, copy.deepcopy(RULE_DEFAULT))
            events = [rule.observe(float(t), x.numpy(), str(p)) for t, x, p in zip(row["t"], row["x"], row["phase"])]
            last = events[-1]
            complete = row["e"]["history"].get("probe_complete") is True
            pass_candidate = complete and any(v["admissible_at_full_budget"] for v in last["votes"].values())
            block_candidate = complete and all(v["state"] == "BLOCKED_EVIDENCE" for v in last["votes"].values())
            candidate = 1 if pass_candidate else 0 if block_candidate else None
            rows.append(dict(episode_id=row["e"]["episode_id"], split=row["e"]["split"],
                             label=row["e"]["label"], events=events,
                             obstacle_prefix_states=["RESPONSIVE_CONTINUE" if any(v["state"] == "RESPONSIVE_CONTINUE" for v in e["votes"].values())
                                                     else "HOLD_AND_REASSESS" for e in events],
                             budget_candidate=candidate, decision="UNCERTIFIED", certified=False))
        coverage = {}
        for split in ("train", "validation"):
            known = [r for r in rows if r["split"] == split and r["label"] >= 0]
            covered = [r for r in known if r["budget_candidate"] is not None]
            counts = {k: 0 for k in ("TP", "TN", "FP", "FN")}
            for r in covered:
                y, pred = r["label"], r["budget_candidate"]
                counts[("TP" if pred else "FN") if y else ("FP" if pred else "TN")] += 1
            coverage[split] = dict(labeled_histories=len(known), candidate_covered=len(covered),
                                   candidate_coverage=len(covered) / len(known) if known else None,
                                   candidate_confusion_on_covered_only=counts,
                                   certified_coverage=0. if known else None)
        runs.append(dict(kind=kind, window_s=window, rows=rows, coverage=coverage))
    return dict(settings=copy.deepcopy(RULE_DEFAULT), uncalibrated=True, thresholds_fitted=False,
                responsive_is_not_passable=True, uncertified_budget_is_not_blocked=True,
                test_and_confirmation_opened=False, results=runs)


def causal_check(model, row, residual=None, residual_builder=None):
    """Check this fitted checkpoint, including its response outputs, before saving."""
    model.eval()
    n = max(1, min(40, len(row["x"]) - 1))
    x = row["x"][None]
    changed = x.clone()
    changed[:, n:] += 3.
    rs = residual[None] if residual is not None else None
    short_rs = rs[:, :n] if rs is not None else None
    mutated_rs = rs
    if residual_builder is not None:
        short_row = dict(row, x=row["x"][:n], t=row["t"][:n], phase=row["phase"][:n])
        changed_row = dict(row, x=changed[0])
        short_rs = residual_builder(short_row)[None]
        mutated_rs = residual_builder(changed_row)[None]
    errors = {}
    with torch.no_grad():
        full = model(x, torch.tensor([x.shape[1]]), rs)
        short = model(x[:, :n], torch.tensor([n]), short_rs)
        mutated = model(changed, torch.tensor([x.shape[1]]), mutated_rs)
        if residual_builder is not None:
            errors["residual_prefix_max_error"] = float((rs[:, :n] - short_rs).abs().max())
            errors["residual_future_mutation_max_error"] = float((rs[:, :n] - mutated_rs[:, :n]).abs().max())
        keys = ["logit"] + (["response"] if "response" in full else [])
        for key in keys:
            errors[key + "_prefix_max_error"] = float((full[key][:, :n] - short[key]).abs().max())
            errors[key + "_future_mutation_max_error"] = float((full[key][:, :n] - mutated[key][:, :n]).abs().max())
        if isinstance(model, CoreV4Memory):
            state, stream = None, []
            for i in range(n):
                result, state = model.step(x[:, i], state, rs[:, i:i + 1] if rs is not None else None)
                stream.append(result)
            for key in keys:
                errors[key + "_streaming_max_error"] = float((short[key] - torch.cat([s[key] for s in stream], 1)).abs().max())
    if max(errors.values()) > 1e-5:
        raise ValueError("CORE_V4_CAUSAL_OR_STREAMING_MISMATCH: " + json.dumps(errors))
    return dict(episode_id=row["e"]["episode_id"], prefix_frames=n, errors=errors,
                residual_pipeline_recomputed=residual_builder is not None)


def diagnostic_metrics(rows):
    """Explicit diagnostic .5 threshold; report history and prefix denominators."""
    known = [r for r in rows if r["label"] >= 0]
    counts = {k: 0 for k in ("TP", "TN", "FP", "FN")}
    for r in known:
        y, pred = r["label"], r["diagnostic_prediction_0p5"]
        counts[("TP" if pred else "FN") if y else ("FP" if pred else "TN")] += 1
    histories = {}
    for r in known:
        histories.setdefault(r["episode_id"], []).append(r)
    average = lambda values: float(np.mean(values)) if values else None
    return dict(labeled_prefixes=len(known), labeled_histories=len(histories),
                unknown_histories=len({r["episode_id"] for r in rows if r["label"] < 0}),
                prefix_mean_log_loss=average([r["log_loss"] for r in known]),
                prefix_mean_brier=average([r["brier"] for r in known]),
                history_balanced_mean_log_loss=average([float(np.mean([r["log_loss"] for r in h])) for h in histories.values()]),
                history_balanced_mean_brier=average([float(np.mean([r["brier"] for r in h])) for h in histories.values()]),
                diagnostic_accuracy_0p5=average([r["diagnostic_prediction_0p5"] == r["label"] for r in known]),
                diagnostic_confusion_0p5=counts, threshold=.5,
                threshold_scope="DIAGNOSTIC_ONLY_NOT_RISK_CERTIFICATION",
                certified_decision_coverage=0.)


def write_selected_predictions(fit, data):
    """Reload this selected checkpoint and explicitly truncate every scored prefix.

    Labels/group identities are output metadata only. No Test, Calibration or
    Confirmation history is accepted, and these diagnostics never select a fit.
    """
    if any(r["e"]["split"] not in ("train", "validation") for r in data):
        raise ValueError("Predictions permit Train/Validation histories only")
    checkpoint = Path(fit["checkpoint"])
    if sha(checkpoint) != fit["checkpoint_sha256"]:
        raise ValueError("CORE_V4_PREDICTION_CHECKPOINT_CHANGED")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state["cohort_sha256"] != fit["cohort_sha256"] or state["method"] != fit["method"]
            or state["seed"] != fit["seed"]):
        raise ValueError("CORE_V4_PREDICTION_CHECKPOINT_IDENTITY_MISMATCH")
    if any(sha(Path(__file__).parent / name) != value for name, value in state["source_sha256"].items()):
        raise ValueError("CORE_V4_PREDICTION_SOURCE_CHANGED")
    names, groups = state["feature_names"], state["feature_groups"]
    response = any(k.startswith("heads.response_heads.") for k in state["model"])
    model = make_model(state["method"], names, groups, state["mean"], state["std"], response=response)
    model.load_state_dict(state["model"])
    model.eval()
    mode = state["mode"]
    scope = ("FORMAL_TRAIN_VALIDATION_DIAGNOSTICS_NOT_CERTIFIED" if mode == "formal" else
             "RESPONSE_ONLY_CLASSIFIER_NOT_SUPERVISED" if mode == "response" else
             "DEVELOPMENT_ONLY_NO_FORMAL_CLAIMS")
    normal = state.get("normal_response")
    residual = lambda r: normal_residual_features(r, normal, names, groups, state["response_layout"])[None] if normal is not None else None
    rows, prefix_error = [], 0.
    with torch.inference_mode():
        for r in data:
            e, x = r["e"], r["x"]
            full = model(x[None], torch.tensor([len(x)]), residual(r))["logit"][0]
            for ordinal, idx in enumerate(prefix_indices(r["t"]).tolist()):
                prefix = dict(r, x=x[:idx + 1], t=r["t"][:idx + 1], phase=r["phase"][:idx + 1])
                out = model(prefix["x"][None], torch.tensor([idx + 1]), residual(prefix))
                logit, probability = float(out["logit"][0, -1]), float(out["p_trav"][0, -1])
                prefix_error = max(prefix_error, abs(logit - float(full[idx])))
                y = e["label"]
                rows.append(dict(episode_id=e["episode_id"], split=e["split"], label=y,
                                 physical_config_id=e["physical_config_id"], physical_family=e["physical_family"],
                                 protocol_revision=e.get("protocol_revision", e.get("protocol_version")),
                                 method=fit["method"], seed=fit["seed"], lambda_response=fit["lambda_response"],
                                 mode=mode, evidence_scope=scope, development_mode=mode != "formal",
                                 classification_supervised=mode != "response", cohort_sha256=fit["cohort_sha256"],
                                 checkpoint=str(checkpoint), checkpoint_sha256=fit["checkpoint_sha256"],
                                 history_sha256=e["history"]["observations_sha256"],
                                 prefix_ordinal=ordinal, prefix_sample_index=idx,
                                 prefix_elapsed_s=float(r["t"][idx] - r["t"][0]), timestamp_s=float(r["t"][idx]),
                                 logit=logit, p_trav=probability, diagnostic_prediction_0p5=int(probability >= .5),
                                 log_loss=float(np.logaddexp(0., logit) - y * logit) if y >= 0 else None,
                                 brier=(probability - y) ** 2 if y >= 0 else None,
                                 threshold=.5, threshold_scope="DIAGNOSTIC_ONLY_NOT_RISK_CERTIFICATION",
                                 decision="UNCERTIFIED", certified=False))
    if prefix_error > 1e-5:
        raise ValueError("CORE_V4_SAVED_PREDICTION_PREFIX_MISMATCH")
    metrics = {}
    for split in ("train", "validation"):
        split_rows = [r for r in rows if r["split"] == split]
        last = {r["episode_id"]: r for r in split_rows}
        metrics[split] = dict(all_prefixes=diagnostic_metrics(split_rows),
                              final_prefix_per_history=diagnostic_metrics(list(last.values())))
    json_path, csv_path = checkpoint.parent / "selected_predictions.json", checkpoint.parent / "selected_predictions.csv"
    write_json(json_path, dict(schema="CORE_V4_SELECTED_CAUSAL_PREFIX_PREDICTIONS", rows=rows, metrics=metrics,
                              checkpoint_sha256=fit["checkpoint_sha256"], cohort_sha256=fit["cohort_sha256"],
                              mode=mode, evidence_scope=scope, selection_used_predictions=False,
                              prefix_method="EXPLICIT_INPUT_TRUNCATION_AND_RESIDUAL_RECONSTRUCTION",
                              full_vs_truncated_logit_max_abs_error=prefix_error,
                              test_calibration_confirmation_histories_opened=False,
                              metadata_never_supplied_to_model=["label", "physical_config_id", "physical_family", "protocol_revision"]))
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    return dict(json_path=str(json_path), json_sha256=sha(json_path), csv_path=str(csv_path), csv_sha256=sha(csv_path),
                actual_prefix_predictions=len(rows), metrics=metrics,
                full_vs_truncated_logit_max_abs_error=prefix_error,
                threshold_scope="DIAGNOSTIC_ONLY_NOT_RISK_CERTIFICATION")


def train(args):
    torch.set_num_threads(1)
    cohort_path = Path(args.cohort).resolve()
    raw = cohort_path.read_bytes()
    cohort, cohort_sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
    registration = {}
    if args.mode == "formal":
        for key, default_name in (("scope", "SCOPE.json"), ("selected_protocol", "SELECTED_PROTOCOL.json")):
            path = Path(getattr(args, key) or cohort_path.parent / default_name).resolve()
            registration[key] = dict(path=str(path), sha256=sha(path), record=json.loads(path.read_bytes()))
    support = validate_cohort(cohort, args.mode,
                              registration.get("selected_protocol", {}).get("record"),
                              registration.get("scope", {}).get("record"))
    data, names, groups = load_histories(cohort, cohort_path, args.mode)
    training = [r for r in data if r["e"]["split"] == "train"]
    validation = [r for r in data if r["e"]["split"] == "validation" and r["e"]["label"] >= 0]
    if args.mode != "response" and not any(r["e"]["label"] >= 0 for r in training):
        raise ValueError("Classification needs actual labeled Train data; use --mode response for Train U")
    if args.epochs < 1 or not args.seeds or len(set(args.seeds)) != len(args.seeds) or any(w <= 0 for w in args.lambda_response) or len(set(args.lambda_response)) != len(args.lambda_response):
        raise ValueError("Positive epochs/lambda and unique seeds required")
    methods = args.methods or (["R2-P", "R2"] if args.mode == "response" else list(MAIN_METHODS + ABLATIONS))
    if len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError("Unknown or duplicate methods")
    if args.mode == "response" and any(m in ("MLP-S", "MLP-H", "Causal-TCN") for m in methods):
        raise ValueError("Response mode requires recurrent response encoders")
    mean, std = normalization(training, names, groups)
    layout = response_layout(names, groups)
    fields = [i for r in REGIONS for i in layout[r]]
    targets = {r["e"]["episode_id"]: responses(r, names, fields) for r in training}
    known = [target[mask] for target, mask in targets.values() if mask.any()]
    scale = torch.cat(known).std(0, unbiased=False).clamp_min(.001) if known else None
    normal = fit_normal_response(training, names, groups, fields) if "R2_NORMAL_RESPONSE_RESIDUAL" in methods else None
    residuals = {r["e"]["episode_id"]: normal_residual_features(r, normal, names, groups, layout) for r in data} if normal is not None else {}
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(mode=args.mode, epochs=args.epochs, seeds=args.seeds, methods=methods,
                    lambda_response=args.lambda_response, learning_rate=.001, weight_decay=.01,
                    gradient_clip=5., sample_hz=20, horizons_s=list(HORIZONS), prefixes_s=list(PREFIXES),
                    binary_head=True, device="cpu")
    source_hashes = {n: sha(Path(__file__).parent / n) for n in SOURCE_NAMES}
    frozen = dict(schema="CORE_V4_FROZEN_TRAINING", cohort_path=str(cohort_path),
                  cohort_sha256=cohort_sha, cohort=cohort, settings=settings,
                  feature_names=names, feature_groups=groups, source_sha256=source_hashes,
                  formal_registration=registration)
    manifest = output / "frozen_training_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != frozen:
            raise ValueError("FROZEN_COHORT_SOURCE_OR_SETTINGS_CHANGED: choose a new output directory")
    elif any(output.iterdir()):
        raise ValueError("Nonempty output without matching V4 manifest; choose a new directory")
    else:
        write_json(manifest, frozen)
    with (output / "training.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode != "response":
            write_json(output / "rules_frozen_default.json", rule_baselines(data, names))
        selected, completed, skipped = [], [], []
        for method in methods:
            prediction = args.mode == "response" or method in ("R2-P", "R2", "R2_NORMAL_RESPONSE_RESIDUAL")
            valid_response_prefixes = any(mask[prefix_indices(r["t"])].any() for r in training
                                          for _, mask in [targets[r["e"]["episode_id"]]])
            no_response = scale is None or (args.mode != "response" and not valid_response_prefixes)
            if (prediction and no_response) or (method == "R2_NORMAL_RESPONSE_RESIDUAL" and normal is None):
                skipped.append(dict(method=method, status="NOT_TRAINED", reason="NO_VALID_TRAIN_RESPONSE_TARGETS" if no_response else "NO_EXPLICIT_TRAIN_FREE_RESPONSES"))
                continue
            for seed in args.seeds:
                choices = []
                for weight in args.lambda_response if prediction and args.mode != "response" else [1. if prediction else 0.]:
                    dest = output / f"{method}_seed{seed}_lambda{weight:g}"
                    dest.mkdir(exist_ok=True)
                    result_path, checkpoint = dest / "result.json", dest / "model.pt"
                    if result_path.exists():
                        result = json.loads(result_path.read_bytes())
                        if sha(checkpoint) != result["checkpoint_sha256"]:
                            raise ValueError("CORE_V4_SAVED_CHECKPOINT_CHANGED")
                        choices.append(result)
                        completed.append(result)
                        continue
                    torch.manual_seed(seed)
                    model = make_model(method, names, groups, mean, std, response=prediction)
                    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
                    curve, best_state, best, updates = [], None, float("inf"), dict(classification=0, response=0, optimizer=0)
                    resume_path = dest / "resume.pt"
                    if resume_path.exists():
                        state = torch.load(resume_path, map_location="cpu", weights_only=True)
                        model.load_state_dict(state["model"])
                        opt.load_state_dict(state["optimizer"])
                        curve, best_state, best, updates = state["curve"], state["best_state"], state["best"], state["updates"]
                    for epoch in range(len(curve), args.epochs):
                        model.train()
                        cls_losses, response_losses, total_losses = [], [], []
                        for j in np.random.default_rng(seed + epoch).permutation(len(training)):
                            row = training[j]
                            label, eid = row["e"]["label"], row["e"]["episode_id"]
                            if label < 0 and not prediction:
                                continue
                            ids = prefix_indices(row["t"])
                            residual = residuals[eid][None] if method == "R2_NORMAL_RESPONSE_RESIDUAL" else None
                            out = model(row["x"][None], torch.tensor([len(row["x"])]), residual)
                            terms = []
                            if args.mode != "response" and label >= 0:
                                loss_c = F.binary_cross_entropy_with_logits(out["logit"][0, ids], torch.full((len(ids),), float(label)))
                                terms.append(loss_c)
                                cls_losses.append(float(loss_c.detach()))
                                updates["classification"] += 1
                            if prediction:
                                target, mask = targets[eid]
                                response_ids = torch.arange(len(row["x"])) if args.mode == "response" else ids
                                valid = mask[response_ids]
                                if valid.any():
                                    loss_d = F.smooth_l1_loss(out["response"][0, response_ids][valid], (target[response_ids] / scale)[valid])
                                    terms.append(weight * loss_d)
                                    response_losses.append(float(loss_d.detach()))
                                    updates["response"] += 1
                            if not terms:
                                continue
                            loss = sum(terms)
                            if not torch.isfinite(loss):
                                raise ValueError("Nonfinite Core V4 loss")
                            opt.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                            opt.step()
                            updates["optimizer"] += 1
                            total_losses.append(float(loss.detach()))
                        if not total_losses:
                            raise ValueError("No actual training updates")
                        model.eval()
                        val_losses = []
                        with torch.no_grad():
                            for row in validation:
                                eid = row["e"]["episode_id"]
                                residual = residuals[eid][None] if method == "R2_NORMAL_RESPONSE_RESIDUAL" else None
                                z = model(row["x"][None], torch.tensor([len(row["x"])]), residual)["logit"][0, prefix_indices(row["t"])]
                                val_losses.append(float(F.binary_cross_entropy_with_logits(z, torch.full_like(z, float(row["e"]["label"])))))
                        score = float(np.mean(val_losses)) if val_losses else None
                        # No Validation: last epoch only, no Train-score model selection.
                        if score is None or score < best:
                            best_state = copy.deepcopy(model.state_dict())
                            if score is not None:
                                best = score
                        avg = lambda values: float(np.mean(values)) if values else None
                        curve.append(dict(epoch=epoch + 1, classification_loss=avg(cls_losses), response_loss=avg(response_losses),
                                          combined_loss=avg(total_losses), validation_classification_loss=score))
                        save_torch(resume_path, dict(model=model.state_dict(), optimizer=opt.state_dict(), curve=curve,
                                                    best_state=best_state, best=best, updates=updates))
                        write_json(output / "training_status.json", dict(status="RUNNING", mode=args.mode, method=method,
                                                                        seed=seed, lambda_response=weight, epoch=epoch + 1, cohort_sha256=cohort_sha))
                    model.load_state_dict(best_state)
                    check_row = training[0]
                    res = residuals[check_row["e"]["episode_id"]] if method == "R2_NORMAL_RESPONSE_RESIDUAL" else None
                    builder = (lambda row: normal_residual_features(row, normal, names, groups, layout)) if res is not None else None
                    checks = causal_check(model, check_row, res, builder)
                    payload = dict(schema="CORE_V4_BINARY_CHECKPOINT", model=model.state_dict(), method=method, seed=seed,
                                   mean=mean, std=std, response_scale=scale, response_layout=layout,
                                   normal_response=normal if method == "R2_NORMAL_RESPONSE_RESIDUAL" else None,
                                   feature_names=names, feature_groups=groups, cohort_sha256=cohort_sha,
                                   source_sha256=source_hashes, settings=settings, lambda_response=weight,
                                   train_history_sha256=[r["e"]["history"]["observations_sha256"] for r in training],
                                   mode=args.mode, formal_claim=args.mode == "formal")
                    save_torch(checkpoint, payload)
                    result = dict(method=method, seed=seed, lambda_response=weight, mode=args.mode, cohort_sha256=cohort_sha,
                                  checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint), curve=curve, actual_updates=updates,
                                  best_validation_loss=best if validation else None,
                                  selection="VALIDATION_CLASSIFICATION_ONLY" if validation else "LAST_EPOCH_NO_VALIDATION",
                                  causal_checks=checks, test_used_for_selection=False, certified_decision_coverage=0.,
                                  checkpoint_parameters=sum(p.numel() for p in model.parameters()))
                    write_json(result_path, result)
                    choices.append(result)
                    completed.append(result)
                winner = min(choices, key=lambda r: r["best_validation_loss"]) if validation else choices[0]
                winner["prediction_artifacts"] = write_selected_predictions(winner, data)
                write_json(Path(winner["checkpoint"]).parent / "result.json", winner)
                selected.append(winner)
        best_single = []
        if validation:
            for seed in args.seeds:
                singles = [r for r in selected if r["seed"] == seed and r["method"] in ("R1_LEFT_ONLY", "R1_RIGHT_ONLY")]
                if len(singles) == 2:
                    best_single.append(min(singles, key=lambda r: r["best_validation_loss"]))
        summary = dict(schema="CORE_V4_TRAINING_RESULTS", status="NOT_TRAINED_NO_VALID_TARGETS" if not completed else "COMPLETED_AVAILABLE_METHODS" if skipped else "COMPLETED",
                       evidence_scope="FORMAL_PROTOCOL_FITS_NOT_A_CERTIFIED_POLICY" if args.mode == "formal" else "RESPONSE_ONLY_TRAIN" if args.mode == "response" else "DEVELOPMENT_ONLY_NO_FORMAL_CLAIMS",
                       cohort_sha256=cohort_sha, protocol_versions=cohort["protocol_versions"], mode=args.mode,
                       actual_completed_fits=len(completed), selected=selected, best_single_by_validation=best_single,
                       best_single_selection_status="VALIDATION_ONLY" if best_single else "UNAVAILABLE_NO_BOTH_SINGLES_OR_NO_VALIDATION",
                       best_single_architecture="R1: matched shared encoders and common body/actions; side chosen only on Validation",
                       skipped_methods=skipped, group_support=support, train_histories=len(training), validation_labeled_histories=len(validation),
                       response_targets_at_prefixes=[int(sum(int(mask[prefix_indices(r["t"]), k].sum()) for r in training
                                                            for _, mask in [targets[r["e"]["episode_id"]]])) for k in range(3)],
                       normal_response_train_free_episode_ids=normal["source_episode_ids"] if normal else [],
                       test_calibration_confirmation_histories_opened=False, device="cpu", certified_decision_coverage=0.)
        write_json(output / "results.json", summary)
        write_json(output / "training_status.json", {k: summary[k] for k in ("status", "mode", "evidence_scope", "actual_completed_fits", "cohort_sha256")})
        return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cohort", default=str(DEFAULT_COHORT))
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=("exploratory", "formal", "response"), default="exploratory")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--methods", nargs="+", choices=METHODS)
    p.add_argument("--lambda-response", type=float, nargs="+", default=[.1])
    p.add_argument("--scope", help="Formal registration; default cohort sibling SCOPE.json")
    p.add_argument("--selected-protocol", help="Formal selection; default cohort sibling SELECTED_PROTOCOL.json")
    return p


if __name__ == "__main__":
    result = train(parser().parse_args())
    print(json.dumps({k: result[k] for k in ("status", "evidence_scope", "actual_completed_fits", "cohort_sha256")}))
