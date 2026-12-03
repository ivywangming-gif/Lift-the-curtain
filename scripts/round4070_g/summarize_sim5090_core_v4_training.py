"""Audit completed CPU Core V4 fits; write only the two research training indices.

Never trains, modifies snapshots/checkpoints, or opens held-out histories. All
normalization, prefix and candidate checks open Train/Validation through the
trainer's hash-pinned loader. Checkpoint replay uses CPU inference only.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
import train_sim5090_core_v4 as trainer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORE = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4"
DEFAULT_REPORT = ROOT / "research/round4070_comprehensive_traversability/sim5090_core_v1"
COMPLETED = {"COMPLETED", "COMPLETED_AVAILABLE_METHODS"}


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    p = Path(path).resolve()
    return dict(path=str(p), sha256=sha(p))


def tensor_hash(state):
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        h.update(json.dumps([key, str(tensor.dtype), list(tensor.shape)]).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def close(a, b, tol=1e-7):
    return a is b if a is None or b is None else abs(a - b) <= tol


def inspect_histories(manifest, check):
    cohort = manifest["cohort"]
    data, names, groups = trainer.load_histories(cohort, Path(manifest["cohort_path"]), manifest["settings"]["mode"])
    train = [r for r in data if r["e"]["split"] == "train"]
    mean, std = trainer.normalization(train, names, groups)
    fields = [i for region in trainer.REGIONS for i in trainer.response_layout(names, groups)[region]]
    targets = {r["e"]["episode_id"]: trainer.responses(r, names, fields) for r in train}
    known = [y[m] for y, m in targets.values() if m.any()]
    scale = torch.cat(known).std(0, unbiased=False).clamp_min(.001) if known else None
    target_counts = [sum(int(targets[r["e"]["episode_id"]][1][trainer.prefix_indices(r["t"]), k].sum()) for r in train) for k in range(3)]
    candidates, unknowns = [], []
    for r in data:
        e, x, t = r["e"], r["x"], r["t"]
        values = torch.unique(x[:, [names.index("candidate/left"), names.index("candidate/right")]], dim=0).tolist()
        check(values == [[0., 0.]], "nonzero candidate: " + e["episode_id"])
        candidates.append(dict(episode_id=e["episode_id"], split=e["split"], role=e.get("role"),
                               history=ref(r["history_path"]), frames=len(x), channels=len(names), candidate_pairs=values))
        if e["label"] != -1:
            continue
        ids = trainer.prefix_indices(t)
        _, mask = trainer.responses(r, names, fields)
        horizons = []
        for k, dt in enumerate(trainer.HORIZONS):
            valid = ids[mask[ids, k]]
            endpoint = float((t[valid] + dt).max()) if len(valid) else None
            check(endpoint is None or endpoint <= float(t[-1]) + 1e-7, "U response exceeds cutoff")
            horizons.append(dict(horizon_s=dt, valid_prefix_indices=valid.tolist(), latest_target_endpoint_s=endpoint))
        failure_path = Path(e["run"]) / "cloth_skill_result.json"
        failure = read(failure_path) if failure_path.exists() else {}
        sample = failure.get("failure_sample") or {}
        failure_time = sample.get("time_s")
        before_failure = None if failure_time is None else float(t[-1]) < failure_time
        check(before_failure is not False, "U observation reaches native failure")
        unknowns.append(dict(episode_id=e["episode_id"], label=-1, reason=e["label_evidence"].get("reason"),
                             observation_start_s=float(t[0]), observation_end_s=float(t[-1]),
                             cutoff_step=e["history"].get("cutoff_step"), probe_complete=e["history"].get("probe_complete"),
                             truncated_technical=e["history"].get("truncated_technical"),
                             prefix_indices=ids.tolist(), prefix_times_s=t[ids].tolist(), response_targets=horizons,
                             failure_source=ref(failure_path) if failure_path.exists() else None,
                             native_failure_time_s=failure_time, native_failure_step=sample.get("completed_physics_step"),
                             physical_error=failure.get("physical_error"), observation_precedes_failure=before_failure,
                             classification_loss_mask="label >= 0; U excluded", auxiliary_train_normalization_and_response_scale=True,
                             formal_incomplete_prefix_rejected=True))
    return data, names, groups, mean, std, scale, target_counts, candidates, unknowns


def inspect_predictions(fit, episodes, histories, check):
    artifact = fit["prediction_artifacts"]
    jp, cp = Path(artifact["json_path"]), Path(artifact["csv_path"])
    check(sha(jp) == artifact["json_sha256"], "prediction JSON hash")
    check(sha(cp) == artifact["csv_sha256"], "prediction CSV hash")
    pred = read(jp)
    check(pred["checkpoint_sha256"] == fit["checkpoint_sha256"], "prediction checkpoint binding")
    check(pred["cohort_sha256"] == fit["cohort_sha256"], "prediction cohort binding")
    check(pred["selection_used_predictions"] is False, "prediction selection leakage")
    check(pred["test_calibration_confirmation_histories_opened"] is False, "prediction held-out flag")
    rows = pred["rows"]
    with cp.open(newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    check(len(rows) == len(csv_rows) == artifact["actual_prefix_predictions"], "prediction row count")
    for row, csv_row in zip(rows, csv_rows):
        e = episodes[row["episode_id"]]
        history = histories[row["episode_id"]]
        prefix = row["prefix_sample_index"]
        check(prefix in trainer.prefix_indices(history["t"]).tolist(), "prediction prefix index")
        check(close(row["timestamp_s"], float(history["t"][prefix])), "prediction actual timestamp")
        check(row["split"] in ("train", "validation") and row["split"] == e["split"], "prediction split")
        check(row["label"] == e["label"] and row["history_sha256"] == e["history"]["observations_sha256"], "prediction label/history")
        check(row["checkpoint_sha256"] == fit["checkpoint_sha256"] and row["method"] == fit["method"] and row["seed"] == fit["seed"], "prediction fit identity")
        check(row["timestamp_s"] <= e["history"]["cutoff_s"] + 1e-7, "prediction after cutoff")
        z, p, y = row["logit"], row["p_trav"], row["label"]
        probability = math.exp(-max(-z, 0)) / (1 + math.exp(-abs(z)))
        check(close(p, probability), "sigmoid probability")
        loss = max(z, 0) - y * z + math.log1p(math.exp(-abs(z))) if y >= 0 else None
        check(close(row["log_loss"], loss) and close(row["brier"], (p-y)**2 if y >= 0 else None), "prediction log-loss/Brier")
        check(row["threshold"] == .5 and row["certified"] is False and row["decision"] == "UNCERTIFIED", "diagnostic certification")
        check(all(str(value) == csv_row[key] or (value is None and csv_row[key] == "") for key, value in row.items()), "CSV/JSON row mismatch")
    for split in ("train", "validation"):
        split_rows = [r for r in rows if r["split"] == split]
        final = list({r["episode_id"]: r for r in split_rows}.values())
        for key, subset in (("all_prefixes", split_rows), ("final_prefix_per_history", final)):
            metrics = trainer.diagnostic_metrics(subset)
            check(metrics == pred["metrics"][split][key], "recomputed diagnostic metrics")
    error = pred["full_vs_truncated_logit_max_abs_error"]
    check(error <= 1e-5, "recorded explicit prefix error")
    compact_metrics = {split:{key:{k:v for k,v in metrics.items() if k in (
        "labeled_prefixes", "labeled_histories", "unknown_histories", "prefix_mean_log_loss", "prefix_mean_brier",
        "history_balanced_mean_log_loss", "history_balanced_mean_brier", "diagnostic_accuracy_0p5")}
        for key, metrics in values.items()} for split, values in pred["metrics"].items() if any(r["split"] == split for r in rows)}
    return dict(json=ref(jp), csv=ref(cp), rows=len(rows), unknown_rows=sum(r["label"] < 0 for r in rows),
                unknown_row_classification_supervised_flags=sorted({r["classification_supervised"] for r in rows if r["label"] < 0}),
                metrics=compact_metrics, threshold=.5, threshold_scope="DIAGNOSTIC_ONLY_NOT_RISK_CERTIFICATION",
                recorded_full_vs_truncated_logit_max_abs_error=error), rows


def label_checks(cohort, check):
    episodes = {e["episode_id"]: e for e in cohort["episodes"]}
    transfers, blocked, scenes = [], [], []
    for e in episodes.values():
        if e["split"] not in ("train", "validation"):
            continue
        ev = e["label_evidence"]
        binding = ev.get("scene_binding")
        if binding:
            declared = read(binding["declared_scene"]["path"])
            declared = declared.get("scene_config", declared)
            actual = read(binding["effective_scene"]["path"])["asset"]["scene_config"]
            physical = lambda s: {k:v for k,v in s.items() if k not in {"scene_id", "physical_config_id", "bimanual_metadata", "core_protocol_asset"}}
            actual_sha = hashlib.sha256(json.dumps(physical(actual), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            same = physical(actual) == physical(declared)
            check(actual_sha == binding["actual_physical_scene_sha256"], "actual physical scene hash")
            check(same, "declared/actual physical scene differs: " + e["episode_id"])
            scenes.append(dict(episode_id=e["episode_id"], actual_physical_scene_sha256=actual_sha, declared_equals_actual=same))
        for donor in ev.get("transfer", {}).get("donors", []):
            p = episodes[donor["episode_id"]]
            same = all(e[k] == p[k] for k in ("protocol_revision", "reference_protocol", "split", "physical_config_id", "physical_family"))
            same &= ev["scene_binding"]["actual_physical_scene_sha256"] == p["label_evidence"]["scene_binding"]["actual_physical_scene_sha256"]
            same &= p["label_evidence"]["reason"] == "INDEPENDENT_FULL_BODY_POINTGOAL_RELEASE" and not p.get("disabled_reason")
            check(same, "P transfer donor mismatch")
            transfers.append(dict(recipient=e["episode_id"], donor=p["episode_id"], exact_scene_protocol_split_family_match=same))
        if e["label"] == 0:
            interaction = ev["effective_physical_interaction"]
            valid = ev["independent_wall_coverage"]["valid"] and interaction["valid"]
            check(valid and interaction["global_reported_contact_points_used"] is False and interaction["motor_hold_used_as_interaction"] is False, "B evidence validity")
            blocked.append(dict(episode_id=e["episode_id"], independent_wall_coverage_valid=ev["independent_wall_coverage"]["valid"],
                                cloth_interaction_valid=interaction["valid"], global_callbacks_used=False,
                                direct_rigid_contact_certified=interaction["direct_rigid_contact_certified"]))
    return dict(actual_scene_bindings=scenes, P_transfers=transfers, B_evidence=blocked,
                collector_limitations=["scene_binding checks IDs and hashes actual physical parameters, but does not itself compare all declared parameters; actual labeled scenes compared in this audit",
                                       "collector cached-history validation lacks a candidate-zero guard; trainer rejects nonzero candidate channels",
                                       "cloth near-hand evidence is a contact proxy, not a direct rigid-contact certificate"])


def audit_batch(directory, replay=False):
    problems = []
    def check(ok, message):
        if not ok and message not in problems:
            problems.append(message)
    rp, mp = directory / "results.json", directory / "frozen_training_manifest.json"
    result, manifest = read(rp), read(mp)
    check(result["cohort_sha256"] == manifest["cohort_sha256"] == sha(manifest["cohort_path"]), "frozen cohort hash")
    check(read(manifest["cohort_path"]) == manifest["cohort"], "embedded frozen cohort")
    source_match = {name: sha(Path(__file__).parent / name) == digest for name, digest in manifest["source_sha256"].items()}
    check(all(source_match.values()), "current source differs; replay would use different source")
    if not all(source_match.values()):
        raise ValueError(f"{directory}: source drift; cannot replay current code as frozen implementation")
    data, names, groups, mean, std, scale, targets, candidates, unknowns = inspect_histories(manifest, check)
    check(targets == result["response_targets_at_prefixes"], "response target count")
    episodes = {e["episode_id"]:e for e in manifest["cohort"]["episodes"]}
    histories = {r["e"]["episode_id"]:r for r in data}
    fields = [i for region in trainer.REGIONS for i in trainer.response_layout(names, groups)[region]]
    eligibility = []
    for row in data:
        if row["e"]["split"] != "train":
            continue
        _, mask = trainer.responses(row, names, fields)
        valid = mask if result["mode"] == "response" else mask[trainer.prefix_indices(row["t"])]
        eligibility.append((result["mode"] != "response" and row["e"]["label"] >= 0, bool(valid.any())))
    selected = {str(Path(s["checkpoint"]).resolve()):s for s in result["selected"]}
    fits = []
    replayed = set()
    for fp in sorted(directory.glob("*/result.json")):
        fit = read(fp)
        checkpoint = Path(fit["checkpoint"])
        check(sha(checkpoint) == fit["checkpoint_sha256"], "checkpoint hash: " + str(checkpoint))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        resume_path = checkpoint.parent / "resume.pt"
        resume = torch.load(resume_path, map_location="cpu", weights_only=True)
        for key in ("method", "seed", "lambda_response", "cohort_sha256", "mode"):
            check(payload[key] == fit[key], "checkpoint identity " + key)
        check(payload["source_sha256"] == manifest["source_sha256"] and payload["settings"] == manifest["settings"], "checkpoint frozen sources/settings")
        check(payload["feature_names"] == names and payload["feature_groups"] == groups, "checkpoint feature schema")
        check(torch.equal(payload["mean"], mean) and torch.equal(payload["std"], std), "Train-only normalization")
        check((scale is None and payload["response_scale"] is None) or (scale is not None and torch.equal(payload["response_scale"], scale)), "Train-only response scale")
        check(payload["train_history_sha256"] == [r["e"]["history"]["observations_sha256"] for r in data if r["e"]["split"] == "train"], "checkpoint Train history hashes")
        response = any(k.startswith("heads.response_heads.") for k in payload["model"])
        model = trainer.make_model(fit["method"], names, groups, mean, std, response=response)
        model.load_state_dict(payload["model"])
        model.eval()
        check(not any("joint_head" in k for k in payload["model"]), "four-state checkpoint head")
        check((model.heads.trav if hasattr(model, "heads") else model.trav).out_features == 1, "binary head")
        update = fit["actual_updates"]
        check(update == resume["updates"] and fit["curve"] == resume["curve"], "resume update/curve binding")
        check(len(fit["curve"]) == manifest["settings"]["epochs"], "completed epoch count")
        c, r, o = (update[k] for k in ("classification", "response", "optimizer"))
        epochs = manifest["settings"]["epochs"]
        expected = dict(classification=epochs*sum(c for c,r in eligibility),
                        response=epochs*sum(r for c,r in eligibility) if response else 0,
                        optimizer=epochs*sum(c or (response and r) for c,r in eligibility))
        check(update == expected, "updates vs actual labeled/response-eligible Train histories")
        check(max(c,r) <= o <= c+r, "joint update inclusion-exclusion")
        param_ids = [i for group in resume["optimizer"]["param_groups"] for i in group["params"]]
        parameters = list(model.named_parameters())
        check(len(param_ids) == len(parameters), "optimizer parameter identity")
        steps = {"classification_head":set(), "response_heads":set(), "shared_encoders":set()}
        for (name, _), pid in zip(parameters, param_ids):
            state = resume["optimizer"]["state"].get(pid, {})
            step = int(state.get("step", 0))
            category = "response_heads" if name.startswith("heads.response_heads.") else "classification_head" if name.startswith(("heads.trav.", "trav.")) else "shared_encoders"
            steps[category].add(step)
        check(steps["classification_head"] == {c}, "Adam classification steps vs U mask")
        if response:
            check(steps["response_heads"] == {r}, "Adam response steps")
        weights_sha = tensor_hash(payload["model"])
        check(weights_sha == tensor_hash(resume["best_state"]), "selected weights vs resume best_state")
        if fit["selection"] == "LAST_EPOCH_NO_VALIDATION":
            check(weights_sha == tensor_hash(resume["model"]), "selected last epoch")
        recorded_errors = fit["causal_checks"]["errors"]
        check(all(v <= 1e-5 for v in recorded_errors.values()), "recorded causal check")
        item = dict(method=fit["method"], seed=fit["seed"], lambda_response=fit["lambda_response"],
                    checkpoint=ref(checkpoint), tensor_state_sha256=weights_sha, result=ref(fp), resume=ref(resume_path),
                    actual_updates=update, joint_updates=c+r-o, response_only_updates=o-c, classification_only_updates=o-r,
                    adam_parameter_steps={k:sorted(v) for k,v in steps.items()}, selection=fit["selection"],
                    recorded_causal_errors=recorded_errors, parameter_count=fit["checkpoint_parameters"], response_heads=response)
        if str(checkpoint.resolve()) in selected:
            check(fit == selected[str(checkpoint.resolve())], "selected result differs from per-fit result")
            pred, rows = inspect_predictions(fit, episodes, histories, check)
            item["predictions"] = pred
            if replay and response and fit["method"] not in replayed and payload["normal_response"] is None:
                replayed.add(fit["method"])
                error = 0.
                with torch.inference_mode():
                    for row in rows:
                        history = next(d for d in data if d["e"]["episode_id"] == row["episode_id"])
                        end = row["prefix_sample_index"] + 1
                        output = model(history["x"][None, :end], torch.tensor([end]))
                        error = max(error, abs(float(output["logit"][0,-1]) - row["logit"]))
                check(error <= 1e-5, "replayed saved prediction")
                causal = trainer.causal_check(model, data[0])
                check(all(v <= 1e-5 for v in causal["errors"].values()), "recomputed causal check")
                item["recomputed_cpu_checks"] = dict(saved_prefix_logits=len(rows), saved_logit_max_abs_error=error, causal_check=causal)
        fits.append(item)
    check(len(fits) == result["actual_completed_fits"], "completed fit count")
    hashes = [f["checkpoint"]["sha256"] for f in fits]
    tensor_hashes = [f["tensor_state_sha256"] for f in fits]
    check(len(hashes) == len(set(hashes)) == len(set(tensor_hashes)), "independent checkpoint/tensor hashes")
    for method in ("R1_LEFT_ONLY", "R1_RIGHT_ONLY"):
        single = trainer.make_model(method, names, groups, mean, std)
        keep = single.input_keep.tolist()
        check(all(keep[i] for i,g in enumerate(groups) if g in ("action", "body")), "single-hand retained action/body")
    rules_path = directory / "rules_frozen_default.json"
    rules = read(rules_path) if rules_path.exists() else None
    if rules:
        check(rules["settings"] == trainer.RULE_DEFAULT and rules["responsive_is_not_passable"] and rules["uncertified_budget_is_not_blocked"], "frozen rule semantics")
    counts = {split:{str(y):sum(e["split"] == split and e["label"] == y and trainer.usable_episode(e, result["mode"]) for e in episodes.values()) for y in (1,0,-1)} for split in ("train", "validation")}
    return dict(batch_id=directory.name, output=str(directory.resolve()), results=ref(rp), frozen_manifest=ref(mp),
                frozen_cohort=ref(manifest["cohort_path"]), source_sha256=manifest["source_sha256"], current_sources_match=source_match,
                status=result["status"], evidence_scope=result["evidence_scope"], mode=result["mode"], settings=manifest["settings"],
                actual_completed_fits=len(fits), selected_checkpoints=len(selected), label_counts=counts,
                train_histories=result["train_histories"], validation_labeled_histories=result["validation_labeled_histories"],
                protocol_versions=result["protocol_versions"], group_support=result["group_support"], response_targets_at_prefixes=targets,
                skipped_methods=result["skipped_methods"], best_single_selection_status=result["best_single_selection_status"],
                all_checkpoint_hashes_distinct=len(set(hashes)) == len(fits), all_tensor_hashes_distinct=len(set(tensor_hashes)) == len(fits),
                candidate_history_checks=candidates, unknown_prefix_audit=unknowns, label_evidence_audit=label_checks(manifest["cohort"], check),
                rule_baseline=ref(rules_path) if rules else None, fits=fits, checks_passed=not problems, problems=problems)


def write(path, value):
    # Only these two destinations are ever written. Existing training snapshots
    # and their results/prediction artifacts remain untouched.
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-root", type=Path, default=DEFAULT_CORE)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    pointer_path = args.core_root / "LATEST_TRAINING.json"
    pointer_ref, pointer = ref(pointer_path), read(pointer_path)
    batches, excluded = [], []
    for directory in sorted((args.core_root / "training").iterdir()):
        if not directory.is_dir():
            continue
        rp = directory / "results.json"
        if not rp.exists() or read(rp).get("status") not in COMPLETED:
            excluded.append(dict(output=str(directory.resolve()), reason="NO_COMPLETED_RESULTS", results=ref(rp) if rp.exists() else None))
            continue
        batches.append(audit_batch(directory, replay=directory.resolve() == Path(pointer["output"]).resolve()))
    latest = next(b for b in batches if b["output"] == str(Path(pointer["output"]).resolve()))
    if (latest["results"]["sha256"] != pointer["results_sha256"] or latest["frozen_cohort"]["sha256"] != pointer["cohort_sha256"] or sha(pointer_path) != pointer_ref["sha256"]):
        raise ValueError("LATEST_TRAINING changed or hash mismatch; rerun on a consistent pointer")
    status_path = args.report_dir / "CORE_V4_METHODS_ACTUAL_STATUS.json"
    previous = None
    if status_path.exists():
        old = read(status_path)
        previous = dict(source=ref(status_path), train_histories=old.get("train_histories"), results_source_sha256=old.get("results_source_sha256"),
                        was_stale=old.get("results_source_sha256") != latest["results"]["sha256"])
    batch_index_path = args.report_dir / "CORE_V4_TRAINING_BATCH_INDEX.json"
    if batch_index_path.exists() and previous and not previous["was_stale"]:
        # Retain the first measured stale-index evidence on repeat refreshes.
        previous = read(batch_index_path).get("previous_methods_index", previous)
    methods = []
    for name in sorted({f["method"] for f in latest["fits"]}):
        fits = [f for f in latest["fits"] if f["method"] == name]
        methods.append(dict(method=name, seeds=[f["seed"] for f in fits], actual_completed_fits=len(fits), fits=fits))
    all_fits = [f for b in batches for f in b["fits"]]
    all_hashes = [f["tensor_state_sha256"] for f in all_fits]
    shared = dict(generated_utc=datetime.now(timezone.utc).isoformat(), summarizer=ref(__file__), latest_pointer=pointer_ref,
                  latest_batch_id=latest["batch_id"], cpu_only=True, test_calibration_confirmation_histories_opened=False,
                  scientific_scope="DEVELOPMENT_ONLY; no held-out selection, generalization ranking or risk certification",
                  single_hand_interpretation="Sensor ablation under a frozen bimanual protocol, retaining body plus both executed/planned arm actions. Other-hand motor HOLD can be conveyed through legal actions; not an independent single-hand exploration policy.",
                  actual_objectives="R1/R2-M: classification only in saved default fits. R2-P/R2: classification plus response on labeled Train; response only on U. No separate response-only smoke counted as a joint fit.",
                  unknown_prediction_metadata_caveat="classification_supervised is a fit-mode flag and is true even on U prediction rows. U loss masking is label>=0; verify saved Adam classification step counts, not this row flag.",
                  audit_limitations=["Saved counters/Adam steps plus matching source establish update accounting; individual historical gradients were not persisted",
                                     "Two latest response-method seeds replayed on all saved prefixes; other predictions hash-bound and metrics recomputed",
                                     "Constant candidates do not establish absence of every possible protocol-role confound; legal action/body differences remain",
                                     "No Test, Calibration or Confirmation histories opened; Train metrics are diagnostics at threshold 0.5 only"],
                  checks_passed=all(b["checks_passed"] for b in batches))
    status = dict(shared, schema="CORE_V4_METHODS_ACTUAL_STATUS_V2", status=latest["status"], evidence_scope=latest["evidence_scope"],
                  actual_completed_fits=latest["actual_completed_fits"], total_completed_fits_all_batches=len(all_fits),
                  train_histories=latest["train_histories"], validation_labeled_histories=latest["validation_labeled_histories"],
                  label_counts=latest["label_counts"], group_support=latest["group_support"], skipped_methods=latest["skipped_methods"],
                  response_targets_at_prefixes=latest["response_targets_at_prefixes"], methods=methods,
                  all_checkpoint_hashes_distinct=latest["all_checkpoint_hashes_distinct"], all_tensor_hashes_distinct=latest["all_tensor_hashes_distinct"],
                  training_manifest=latest["frozen_manifest"], results_source_sha256=latest["results"]["sha256"],
                  candidate_history_checks=latest["candidate_history_checks"], unknown_prefix_audit=latest["unknown_prefix_audit"],
                  label_evidence_audit=latest["label_evidence_audit"], uncertified_probabilities_not_an_online_policy=True,
                  certified_decision_coverage=0., problems=latest["problems"])
    index = dict(shared, schema="CORE_V4_TRAINING_BATCH_INDEX_V1", completed_batches=len(batches),
                 actual_completed_fits=len(all_fits), all_batches_tensor_hashes_distinct=len(set(all_hashes)) == len(all_hashes),
                 previous_methods_index=previous, excluded_directories=excluded, old_training_snapshots_preserved=True, batches=batches)
    write(args.report_dir / "CORE_V4_TRAINING_BATCH_INDEX.json", index)
    write(status_path, status)
    print(json.dumps(dict(completed_batches=len(batches), completed_fits=len(all_fits), latest_batch=latest["batch_id"],
                          latest_train_histories=latest["train_histories"], checks_passed=shared["checks_passed"],
                          outputs=[str(status_path), str(args.report_dir / "CORE_V4_TRAINING_BATCH_INDEX.json")]), indent=2))
    if not shared["checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
