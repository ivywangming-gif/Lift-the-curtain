"""Evaluate LATEST_TRAINING checkpoints on Validation, using CPU inference only.

Defaults: latest core_v4/cohort.json; output is a NEW frozen_validation/
<full-training-manifest-sha256>_<full-evaluation-cohort-sha256> directory.
No optimizer, fitting, threshold selection, or existing artifact writes. Use
--check-only to verify all checkpoint identities without opening any histories.
"""
import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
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
import torch.nn.functional as F
import train_sim5090_core_v4 as trainer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORE = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4"
TOLERANCE = 1e-5
THRESHOLD = .5
SCOPE = "FROZEN_VALIDATION_DIAGNOSTICS_ONLY_NOT_RISK_CERTIFICATION"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def source(path, raw=None):
    return dict(path=str(Path(path).resolve()), sha256=sha(path) if raw is None else digest(raw))


def tensor_digest(tensors):
    h = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        tensor = tensor.detach().cpu().contiguous()
        h.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def counts(episodes):
    return dict(histories=len(episodes), configurations=len({e["physical_config_id"] for e in episodes}),
                families=len({e["physical_family"] for e in episodes}),
                by_label={str(y):dict(histories=sum(e["label"] == y for e in episodes),
                                     configurations=len({e["physical_config_id"] for e in episodes if e["label"] == y}),
                                     families=len({e["physical_family"] for e in episodes if e["label"] == y})) for y in (1,0,-1)},
                label_group_counts_are_nonexclusive=True)


def validation_episodes(cohort, training_manifest):
    # Metadata only: does not open any episode history.
    trainer.validate_cohort(cohort, "exploratory")
    frozen = training_manifest["cohort"]
    require(set(cohort["protocol_versions"]) == set(frozen["protocol_versions"]), "EVALUATION_PROTOCOL_DIFFERS_FROM_FROZEN_TRAINING")
    require(set(cohort.get("reference_protocols", [])) == set(frozen.get("reference_protocols", [])), "EVALUATION_REFERENCE_PROTOCOL_DIFFERS")
    versions = set(frozen["protocol_versions"])
    require(len(versions) == 1, "FROZEN_VALIDATION_REQUIRES_ONE_PROTOCOL")
    selected = [e for e in cohort["episodes"] if e["split"] == "validation" and trainer.usable_episode(e, "exploratory")]
    train = [e for e in frozen["episodes"] if e["split"] == "train" and trainer.usable_episode(e, training_manifest["settings"]["mode"])]
    for e in selected:
        version = e.get("protocol_revision", e.get("protocol_version", e["history"].get("protocol_version")))
        require(version in versions, "VALIDATION_EPISODE_PROTOCOL_MISSING_OR_MISMATCH")
        for field in ("episode_id", "physical_config_id", "physical_family"):
            require(e[field] not in {t[field] for t in train}, "VALIDATION_OVERLAPS_FROZEN_TRAIN_" + field)
        require(e["history"]["observations_sha256"] not in {t["history"]["observations_sha256"] for t in train}, "VALIDATION_HISTORY_OVERLAPS_FROZEN_TRAIN")
    return selected


def load_validation_histories(episodes, cohort_path):
    """Reuse the unchanged legal loader without opening a real Train history.

    Its guard requires Train, so a copied Validation-only subset is temporarily
    aliased to Train in memory. Restore original metadata immediately afterward.
    'response' here is solely the loader's Train-only read filter, not fitting.
    """
    require(episodes and all(e["split"] == "validation" for e in episodes), "VALIDATION_ONLY_LOADER_REQUIRED")
    originals = {e["episode_id"]:e for e in episodes}
    require(len(originals) == len(episodes), "DUPLICATE_VALIDATION_EPISODE")
    adapted = [dict(copy.deepcopy(e), split="train") for e in episodes]
    data, names, groups = trainer.load_histories(dict(episodes=adapted), cohort_path, "response")
    require(len(data) == len(episodes), "VALIDATION_LOADER_DROPPED_HISTORY")
    for row in data:
        row["e"] = originals[row["e"]["episode_id"]]
        meta = row["e"]["history"]
        if meta.get("cutoff_step") is not None:
            require(float(row["t"][-1]) <= meta["cutoff_step"] * .005 + 1e-7, "VALIDATION_EXCEEDS_NATIVE_CUTOFF")
    return data, names, groups


def restore_checkpoint(fit, manifest):
    path = Path(fit["checkpoint"])
    raw = path.read_bytes()
    require(digest(raw) == fit["checkpoint_sha256"], "CHECKPOINT_HASH_CHANGED: " + str(path))
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    require(state["schema"] == "CORE_V4_BINARY_CHECKPOINT", "CHECKPOINT_SCHEMA")
    for field in ("method", "seed", "lambda_response", "cohort_sha256", "mode"):
        require(state[field] == fit[field], "CHECKPOINT_FIT_IDENTITY_" + field)
    require(state["cohort_sha256"] == manifest["cohort_sha256"], "CHECKPOINT_FROZEN_COHORT_MISMATCH")
    require(state["settings"] == manifest["settings"] and state["source_sha256"] == manifest["source_sha256"], "CHECKPOINT_SOURCE_OR_SETTINGS_MISMATCH")
    names, groups = state["feature_names"], state["feature_groups"]
    require(names == manifest["feature_names"] and groups == manifest["feature_groups"], "CHECKPOINT_FEATURE_SCHEMA")
    train_hashes = [e["history"]["observations_sha256"] for e in manifest["cohort"]["episodes"]
                    if e["split"] == "train" and trainer.usable_episode(e, state["mode"])]
    require(state["train_history_sha256"] == train_hashes, "CHECKPOINT_TRAIN_HISTORY_PROVENANCE")
    require(state["mean"].shape == state["std"].shape == (len(names),), "CHECKPOINT_NORMALIZATION_SHAPE")
    require(torch.isfinite(state["mean"]).all() and torch.isfinite(state["std"]).all() and (state["std"] > 0).all(), "CHECKPOINT_NORMALIZATION_INVALID")
    require(state["response_layout"] == trainer.response_layout(names, groups), "CHECKPOINT_RESPONSE_LAYOUT")
    response = any(k.startswith("heads.response_heads.") for k in state["model"])
    if response:
        scale = state["response_scale"]
        require(scale is not None and torch.isfinite(scale).all() and (scale > 0).all(), "CHECKPOINT_RESPONSE_SCALE_INVALID")
    model = trainer.make_model(state["method"], names, groups, state["mean"], state["std"], response=response)
    model.load_state_dict(state["model"], strict=True)
    require(torch.equal(model.mean, state["mean"]) and torch.equal(model.std, state["std"]), "CHECKPOINT_NORMALIZATION_BUFFER_MISMATCH")
    require(not any("joint_head" in name for name in state["model"]), "FOUR_STATE_HEAD_FORBIDDEN")
    require((model.heads.trav if hasattr(model, "heads") else model.trav).out_features == 1, "BINARY_HEAD_REQUIRED")
    model.eval()
    model.requires_grad_(False)
    return model, state


def residual(row, state):
    normal = state.get("normal_response")
    if normal is None:
        return None
    return trainer.normal_residual_features(row, normal, state["feature_names"], state["feature_groups"], state["response_layout"])


def infer(model, state, row):
    features = residual(row, state)
    return model(row["x"][None], torch.tensor([len(row["x"])]), features[None] if features is not None else None)


def prefix_row(row, index):
    return dict(row, x=row["x"][:index+1], t=row["t"][:index+1], phase=row["phase"][:index+1])


def response_errors(output, target, mask, index, state):
    if "response" not in output:
        return None, []
    predicted = output["response"][0,-1]
    scale = state["response_scale"]
    valid = mask[index]
    normalized_target = target[index] / scale
    loss = float(F.smooth_l1_loss(predicted[valid], normalized_target[valid])) if valid.any() else None
    details = []
    for k, horizon in enumerate(trainer.HORIZONS):
        if not bool(valid[k]):
            continue
        start = 0
        regions = {}
        for region in trainer.REGIONS:
            width = len(state["response_layout"][region])
            difference = (predicted[k,start:start+width] * scale[start:start+width] - target[index,k,start:start+width]).abs()
            regions[region] = dict(mean_absolute_error=float(difference.mean()), channels=width)
            start += width
        details.append(dict(horizon_s=horizon, regions=regions))
    return loss, details


def score_history(model, state, row, fit, cohort_sha):
    """Future observations are used only for offline response errors, never infer."""
    e = row["e"]
    require(e["split"] == "validation", "SCORING_NON_VALIDATION_FORBIDDEN")
    full = infer(model, state, row)
    fields = [i for region in trainer.REGIONS for i in state["response_layout"][region]]
    target, mask = trainer.responses(row, state["feature_names"], fields) if "response" in full else (None,None)
    rows, max_errors = [], {key:0. for key in ("logit", "response") if key in full}
    for ordinal, index in enumerate(trainer.prefix_indices(row["t"]).tolist()):
        output = infer(model, state, prefix_row(row,index))
        for key in max_errors:
            max_errors[key] = max(max_errors[key], float((output[key][0,-1] - full[key][0,index]).abs().max()))
        z, p, y = float(output["logit"][0,-1]), float(output["p_trav"][0,-1]), e["label"]
        require(math.isfinite(z) and math.isfinite(p), "NONFINITE_FROZEN_PREDICTION")
        predicted = int(p >= THRESHOLD)
        response_loss, details = response_errors(output,target,mask,index,state)
        rows.append(dict(episode_id=e["episode_id"], split="validation", role=e.get("role"), label=y,
                         physical_config_id=e["physical_config_id"], physical_family=e["physical_family"],
                         protocol_revision=e.get("protocol_revision"), history_sha256=e["history"]["observations_sha256"],
                         method=fit["method"], seed=fit["seed"], lambda_response=fit["lambda_response"],
                         checkpoint_sha256=fit["checkpoint_sha256"], training_cohort_sha256=fit["cohort_sha256"],
                         evaluation_cohort_sha256=cohort_sha, prefix_ordinal=ordinal, prefix_sample_index=index,
                         timestamp_s=float(row["t"][index]), prefix_elapsed_s=float(row["t"][index]-row["t"][0]),
                         logit=z, p_trav=p, diagnostic_prediction_0p5=predicted, classification_label_available=y >= 0,
                         error_0p5=(predicted != y) if y >= 0 else None,
                         log_loss=max(z,0)-y*z+math.log1p(math.exp(-abs(z))) if y >= 0 else None,
                         brier=(p-y)**2 if y >= 0 else None, response_huber_normalized=response_loss,
                         response_errors=details, threshold=THRESHOLD, threshold_scope=SCOPE,
                         decision="UNCERTIFIED", certified=False))
    require(max(max_errors.values()) <= TOLERANCE, "FULL_VS_TRUNCATED_PREFIX_MISMATCH")
    return rows, max_errors


def metrics(rows, episodes):
    final = list({r["episode_id"]:r for r in rows}.values())
    groups = {}
    for row in final:
        if row["label"] >= 0:
            groups.setdefault(row["physical_config_id"], []).append(row)
    balanced = {key:(sum(sum(r[key] for r in group)/len(group) for group in groups.values())/len(groups) if groups else None)
                for key in ("log_loss", "brier")}
    support = counts(episodes)
    insufficient = min(support["by_label"][str(y)]["configurations"] for y in (0,1)) < 2
    return dict(all_prefixes=trainer.diagnostic_metrics(rows), final_prefix_per_history=trainer.diagnostic_metrics(final),
                final_prefix_configuration_balanced=balanced, configuration_counts=support,
                ci95=None, ci_status="NOT_ESTIMATED_INSUFFICIENT_INDEPENDENT_P_B_CONFIGURATIONS" if insufficient else "NOT_COMPUTED_NO_REGISTERED_CLUSTER_CI_METHOD",
                ci_note="Repeated prefixes, paired reference/probe episodes and seeds are not independent configurations. Two configurations per class would not establish adequate CI precision or risk certification.",
                winner_selection_performed=False, certified_decision_coverage=0.)


def evaluate_fit(fit, manifest, data, cohort_sha):
    model, state = restore_checkpoint(fit,manifest)
    require((state["feature_names"],state["feature_groups"]) == (data[0]["names"],data[0]["groups"]), "VALIDATION_CHECKPOINT_SCHEMA_DIFFERS")
    rows, prefix_checks = [], []
    with torch.inference_mode():
        for row in data:
            predictions, errors = score_history(model,state,row,fit,cohort_sha)
            rows.extend(predictions)
            prefix_checks.append(dict(episode_id=row["e"]["episode_id"], full_vs_truncated_max_abs_error=errors))
        first = data[0]
        first_residual = residual(first,state)
        builder = (lambda r: residual(r,state)) if first_residual is not None else None
        causal = trainer.causal_check(model,first,first_residual,builder)
        # Independently reload this very checkpoint and replay one actual prefix.
        replay_model, replay_state = restore_checkpoint(fit,manifest)
        scored = rows[0]
        replay = infer(replay_model,replay_state,prefix_row(first,scored["prefix_sample_index"]))
        replay_error = abs(float(replay["logit"][0,-1])-scored["logit"])
        require(replay_error <= TOLERANCE, "RELOADED_CHECKPOINT_PREFIX_REPLAY_FAILED")
    audit = dict(checkpoint=source(fit["checkpoint"]), tensor_state_sha256=tensor_digest(state["model"]),
                 normalization_sha256=tensor_digest(dict(mean=state["mean"],std=state["std"])),
                 response_scale_sha256=tensor_digest(dict(response_scale=state["response_scale"])) if state["response_scale"] is not None else None,
                 model_class=type(model).__name__, response_heads=bool(getattr(getattr(model,"heads",None),"response_heads",{})),
                 method=fit["method"], seed=fit["seed"], lambda_response=fit["lambda_response"],
                 frozen_training_mode=state["mode"], evaluation_status=SCOPE,
                 metrics=metrics(rows,[r["e"] for r in data]), explicit_prefix_checks=prefix_checks,
                 future_mutation_and_streaming_check=causal,
                 reloaded_prefix_replay=dict(episode_id=scored["episode_id"], prefix_sample_index=scored["prefix_sample_index"],
                                             original_logit=scored["logit"], replay_logit=float(replay["logit"][0,-1]),
                                             logit_max_abs_error=replay_error),
                 unknown_labels_excluded_from_classification=True, no_optimizer_or_updates=True,
                 response_future_targets_used_for_errors_only=True)
    return audit, rows


def write_new_json(path, value):
    with path.open("x",encoding="utf-8") as handle:
        json.dump(value,handle,indent=2,allow_nan=False)
        handle.write("\n")


def run(args):
    torch.set_num_threads(1)
    core = args.core_root.resolve()
    cohort_path = (args.cohort or core/"cohort.json").resolve()
    cohort_raw = cohort_path.read_bytes()
    cohort = json.loads(cohort_raw)
    pointer_path = core/"LATEST_TRAINING.json"
    pointer_raw = pointer_path.read_bytes()
    pointer = json.loads(pointer_raw)
    training = Path(pointer["output"])
    result_path, manifest_path = training/"results.json", training/"frozen_training_manifest.json"
    result_raw, manifest_raw = result_path.read_bytes(), manifest_path.read_bytes()
    result, manifest = json.loads(result_raw), json.loads(manifest_raw)
    require(digest(result_raw) == pointer["results_sha256"], "LATEST_RESULTS_HASH_MISMATCH")
    require(result["status"] in ("COMPLETED", "COMPLETED_AVAILABLE_METHODS"), "LATEST_TRAINING_NOT_COMPLETED")
    require(result["cohort_sha256"] == manifest["cohort_sha256"] == pointer["cohort_sha256"], "LATEST_COHORT_IDENTITY_MISMATCH")
    training_cohort_raw = Path(manifest["cohort_path"]).read_bytes()
    require(digest(training_cohort_raw) == manifest["cohort_sha256"] and json.loads(training_cohort_raw) == manifest["cohort"], "FROZEN_TRAINING_COHORT_CHANGED")
    for name, value in manifest["source_sha256"].items():
        require(sha(Path(__file__).parent/name) == value, "FROZEN_SOURCE_CHANGED: " + name)
    fits = result["selected"]
    require(len(fits) == args.expected_checkpoints == result["actual_completed_fits"], "INCOMPLETE_FROZEN_CHECKPOINT_SET")
    require(len({(f["method"],f["seed"],f["lambda_response"]) for f in fits}) == len(fits), "DUPLICATE_FROZEN_FIT_IDENTITY")
    require(len({f["checkpoint_sha256"] for f in fits}) == len(fits), "DUPLICATE_FROZEN_CHECKPOINT_HASH")
    episodes = validation_episodes(cohort,manifest)
    key = digest(manifest_raw)+"_"+digest(cohort_raw)
    output = core/"frozen_validation"/key
    # Preflight restores all models but opens no history of any split.
    if args.check_only:
        for fit in fits:
            restore_checkpoint(fit,manifest)
        return dict(status="READY" if episodes else "WAITING_FOR_VALIDATION_HISTORIES", checkpoints_verified=len(fits),
                    validation_counts=counts(episodes), output=str(output), histories_opened=0, files_written=0)
    require(episodes, "NO_VALIDATION_HISTORIES_YET; use --check-only; no output written")
    require(not output.exists(), "EVALUATION_DIRECTORY_EXISTS_PRESERVED: " + str(output))
    data, names, groups = load_validation_histories(episodes,cohort_path)
    for row in data:
        row.update(names=names,groups=groups)
    evaluated = [evaluate_fit(fit,manifest,data,digest(cohort_raw)) for fit in fits]
    # All computations and integrity checks finish before creating any outputs.
    for name, value in manifest["source_sha256"].items():
        require(sha(Path(__file__).parent/name) == value, "SOURCE_CHANGED_DURING_EVALUATION: " + name)
    for fit in fits:
        require(sha(fit["checkpoint"]) == fit["checkpoint_sha256"], "CHECKPOINT_CHANGED_DURING_EVALUATION")
    for row in data:
        require(sha(row["history_path"]) == row["e"]["history"]["observations_sha256"], "VALIDATION_HISTORY_CHANGED_DURING_EVALUATION")
    require(sha(manifest_path) == digest(manifest_raw) and sha(result_path) == digest(result_raw), "FROZEN_TRAINING_METADATA_CHANGED")
    output.mkdir(parents=True,exist_ok=False)
    cohort_snapshot = output/"evaluation_cohort.json"
    with cohort_snapshot.open("xb") as handle:
        handle.write(cohort_raw)
    provenance = dict(schema="CORE_V4_FROZEN_VALIDATION_MANIFEST_V1", generated_utc=datetime.now(timezone.utc).isoformat(),
                      evaluator=source(__file__), latest_training_pointer=source(pointer_path,pointer_raw), pointer_snapshot=pointer,
                      training_results=source(result_path,result_raw), training_manifest=source(manifest_path,manifest_raw),
                      frozen_training_cohort=source(manifest["cohort_path"],training_cohort_raw),
                      evaluation_cohort=source(cohort_path,cohort_raw), evaluation_cohort_snapshot=source(cohort_snapshot),
                      training_source_sha256=manifest["source_sha256"], protocol_versions=cohort["protocol_versions"],
                      reference_protocols=cohort.get("reference_protocols",[]), validation_counts=counts(episodes),
                      validation_histories=[dict(episode_id=r["e"]["episode_id"],history=source(r["history_path"]),
                                                 candidate_pairs=torch.unique(r["x"][:,[names.index("candidate/left"),names.index("candidate/right")]],dim=0).tolist()) for r in data],
                      excluded_validation_episodes=[dict(episode_id=e["episode_id"],disabled_reason=e.get("disabled_reason")) for e in cohort["episodes"] if e["split"]=="validation" and e.get("disabled_reason")],
                      loader_adapter="Validation-only copies temporarily aliased to Train for unchanged legal-loader guard, then original Validation metadata restored; no actual Train histories opened",
                      checkpoint_count=len(fits), device="cpu", threshold=THRESHOLD, threshold_scope=SCOPE,
                      fitting_performed=False, normalization_refit=False, threshold_selection=False,
                      winner_selection_performed=False, train_metrics_used_for_selection=False,
                      train_histories_opened=False, test_calibration_confirmation_histories_opened=False,
                      model_inputs="Hash-pinned legal observations only; episode IDs, labels, roles, family/config and truth geometry are metadata, never inputs",
                      single_hand_interpretation="Sensor ablation under frozen bimanual protocol; retains body and both executed/planned arm actions, including indirect other-hand HOLD information",
                      scientific_scope="Frozen exploratory checkpoints evaluated on available Validation; no formal fit claim or certified online decision",
                      old_training_and_prediction_artifacts_modified=False, checkpoint_selection="All previously selected checkpoints; no new winner")
    write_new_json(output/"evaluation_manifest.json",provenance)
    summaries = []
    for audit, rows in evaluated:
        dest = output/f"{audit['method']}_seed{audit['seed']}_lambda{audit['lambda_response']:g}"
        dest.mkdir()
        jp, cp = dest/"predictions.json", dest/"predictions.csv"
        write_new_json(jp,dict(schema="CORE_V4_FROZEN_VALIDATION_PREDICTIONS_V1",rows=rows))
        with cp.open("x",newline="",encoding="utf-8") as handle:
            writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)
        audit["predictions"] = dict(json=source(jp),csv=source(cp),prefix_rows=len(rows))
        write_new_json(dest/"evaluation.json",audit)
        summaries.append(dict(method=audit["method"],seed=audit["seed"],lambda_response=audit["lambda_response"],
                              checkpoint=audit["checkpoint"],evaluation=source(dest/"evaluation.json"),
                              metrics=audit["metrics"],prefix_rows=len(rows)))
    result = dict(schema="CORE_V4_FROZEN_VALIDATION_RESULTS_V1",status="COMPLETED",manifest=source(output/"evaluation_manifest.json"),
                  checkpoint_count=len(fits),validation_counts=counts(episodes),methods=summaries,threshold=THRESHOLD,
                  threshold_scope=SCOPE,decision="UNCERTIFIED",certified_decision_coverage=0.,
                  test_calibration_confirmation_histories_opened=False,train_histories_opened=False,
                  winner_selection_performed=False,normalization_refit=False,old_artifacts_modified=False)
    write_new_json(output/"results.json",result)
    trainer.write_json(core/"LATEST_FROZEN_VALIDATION.json",dict(
        output=str(output), cohort_sha256=digest(cohort_raw),
        training_manifest_path=str(manifest_path.resolve()), training_manifest_sha256=digest(manifest_raw),
        summary_path=str((output/"results.json").resolve()), summary_sha256=sha(output/"results.json"),
        scope=SCOPE, test_calibration_confirmation_histories_opened=False))
    return dict(status="COMPLETED",output=str(output),checkpoints=len(fits),validation_histories=len(data),
                actual_prefix_predictions=sum(len(rows) for _,rows in evaluated),test_calibration_confirmation_histories_opened=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-root",type=Path,default=DEFAULT_CORE)
    parser.add_argument("--cohort",type=Path)
    parser.add_argument("--expected-checkpoints",type=int,default=55)
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
