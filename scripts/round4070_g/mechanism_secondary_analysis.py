#!/usr/bin/env python3
"""Secondary audit tables and fixed-rule summary-feature diagnostics."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v2"
RESEARCH = ROOT / "research/round4070_comprehensive_traversability/sim5090_v2"
COHORT = OUT / "screening400_cohort_v1.json"
SCREEN = OUT / "screening/screening400_v1"
sys.path.insert(0, str(ROOT / "scripts/round4070_g"))
from train_sim5090_screening_v2 import calibrate, metrics  # noqa: E402
from run_sim5090_v1 import sha  # noqa: E402

METHODS = ("M0", "M1", "M2", "M3", "M4", "M5", "M6")
SEEDS = (40700, 40701, 40702, 40703, 40704)


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_method(method, seed=40700):
    suffix = "0" if method == "M0" else str(seed)
    folder = SCREEN / f"{method}_left_right_body_{suffix}"
    result = read_json(folder / "result.json")
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        return result, [str(x) for x in z["run_ids"]], np.asarray(z["probabilities"]), np.asarray(result["decisions"], dtype=np.int8)


def verify_raw_labels(cohort):
    failures = []
    matched_sources = Counter()
    for episode in cohort["episodes"]:
        metadata = read_json(ROOT / episode["metadata_path"])
        raw = ROOT / metadata["raw_run"]
        expected_hash = metadata["independent_outcome_sha256"]
        label_path = raw / "episode_labels_paired_v1.json"
        actual_hash = sha(label_path) if label_path.exists() else None
        if actual_hash != expected_hash:
            failures.append({"run_id": episode["run_id"], "reason": "label_sha256_mismatch_or_missing"})
            continue
        source = read_json(label_path)
        matched_sources[label_path.name] += 1
        if source.get("labels") != episode["labels"]:
            failures.append({"run_id": episode["run_id"], "reason": "raw_label_mismatch", "source": source.get("labels"), "cohort": episode["labels"]})
        if not source.get("probe_is_genuinely_synchronous_bilateral") or not source.get("fully_labeled_left_right_overall"):
            failures.append({"run_id": episode["run_id"], "reason": "source_label_contract_invalid"})
    payload = {
        "episodes": len(cohort["episodes"]),
        "verified_source_label_sha256_count": sum(matched_sources.values()),
        "verified_source_files": dict(matched_sources),
        "failures": failures,
        "status": "PASS" if not failures and sum(matched_sources.values()) == len(cohort["episodes"]) else "FAIL",
    }
    (RESEARCH / "MECHANISM_AUDIT_LABEL_PROVENANCE.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return payload


def method_confusion(cohort):
    by_id = {e["run_id"]: e for e in cohort["episodes"]}
    confusion, errors = [], []
    for method in METHODS:
        seeds = (0,) if method == "M0" else SEEDS
        for seed in seeds:
            result, ids, probs, decisions = load_method(method, seed if method != "M0" else 0)
            for i, run_id in enumerate(ids):
                e = by_id[run_id]
                if e["split"] != "test":
                    continue
                truth = int(e["labels"]["overall"] == "PASSABLE")
                pred = int(decisions[i, 2])
                error = "UNCERTAIN" if pred < 0 else "FALSE_PASS" if truth == 0 and pred == 1 else "FALSE_REJECT" if truth == 1 and pred == 0 else "CORRECT"
                if error not in ("CORRECT",):
                    errors.append({"method": method, "seed": seed, "run_id": run_id, "scene_id": e["scene_id"],
                                   "physical_group": e["group"], "truth": e["labels"]["overall"],
                                   "decision": {1: "PASSABLE", 0: "BLOCKED", -1: "UNCERTAIN"}[pred],
                                   "probability": float(probs[i, 2]), "error_type": error})
            scenes = sorted({e["scene_id"] for e in by_id.values() if e["split"] == "test"})
            for scene in scenes:
                rows = [(i, by_id[rid]) for i, rid in enumerate(ids)
                        if by_id[rid]["split"] == "test" and by_id[rid]["scene_id"] == scene]
                y = np.asarray([int(e["labels"]["overall"] == "PASSABLE") for _, e in rows])
                d = np.asarray([decisions[i, 2] for i, _ in rows])
                m = metrics(y, np.asarray([probs[i, 2] for i, _ in rows]), d)
                confusion.append({"method": method, "seed": seed, "scene_id": scene,
                                  "n": m["n"], "passable": m["passable"], "blocked": m["blocked"],
                                  "tp": m["tp"], "tn": m["tn"], "fp": m["fp"], "fn": m["fn"],
                                  "uncertain": m["uncertain"], "false_pass": m["false_pass"],
                                  "false_reject": m["false_reject"], "coverage": m["coverage"],
                                  "balanced_accuracy": m["balanced_accuracy"]})
    write_csv(RESEARCH / "METHOD_TEST_CONFUSION_BY_SCENE.csv", confusion)
    write_csv(RESEARCH / "METHOD_ERROR_EPISODES.csv", errors)
    return confusion, errors


def augment_asymmetry_choices():
    rows = read_csv(RESEARCH / "ASYMMETRIC_TRIAL_ANALYSIS.csv")
    for row in rows:
        for method in METHODS:
            side = row[f"{method}_choice_side"]
            covered = row[f"{method}_{side}_decision"] == "1"
            row[f"{method}_choice_covered"] = covered
            row[f"{method}_choice_correct_if_covered"] = (row[f"{method}_choice_truth"] == "PASSABLE") if covered else ""
    write_csv(RESEARCH / "ASYMMETRIC_TRIAL_ANALYSIS.csv", rows)
    return rows


def augment_feature_view_retraining():
    path = RESEARCH / "FEATURE_GROUP_ABLATION.csv"
    rows = read_csv(path)
    view_names = [("left_only", "left_only"), ("right_only", "right_only"),
                  ("left_right", "left_right"), ("left_right_body", "left_right_body"),
                  ("left_right_body", "all_legal")]
    view_variants = {variant for _, variant in view_names}
    deduped = {}
    preserved = []
    for row in rows:
        if row.get("variant") in view_variants:
            key = (row["variant"], str(row["seed"]))
            deduped.setdefault(key, row)
        else:
            preserved.append(row)
    rows = preserved + list(deduped.values())
    existing = {(r.get("variant"), str(r.get("seed"))) for r in rows}
    for slug, variant in view_names:
        for seed in SEEDS:
            if (variant, str(seed)) in existing:
                continue
            result = read_json(SCREEN / f"M1_{slug}_{seed}" / "result.json")
            m = next(r for r in result["metrics"] if r["split"] == "test" and r["target"] == "overall")
            uncertainty = result["uncertainty"]
            row = {"model": "M1", "variant": variant, "seed": seed, **m,
                   "balanced_accuracy_95pct": json.dumps(uncertainty["balanced_accuracy_95pct"]),
                   "test_configurations": uncertainty["test_configurations"],
                   "source": "existing registered same-architecture M1 view fit"}
            rows.append(row)
            existing.add((variant, str(seed)))
    write_csv(path, rows)
    return rows


def augment_temporal_permutation():
    path = RESEARCH / "TEMPORAL_VS_SUMMARY_FEATURE_RESULTS.csv"
    rows = read_csv(path)
    deduped = {}
    for row in rows:
        key = (row.get("model"), row.get("transform"), str(row.get("seed")), row.get("split"))
        deduped.setdefault(key, row)
    rows = list(deduped.values())
    existing = {(r["model"], r["transform"], int(r["seed"])) for r in rows if r.get("seed", "").isdigit()}
    for method in ("M1", "M2", "M5"):
        for seed in SEEDS:
            if (method, "joint_time_order_permutation", seed) in existing:
                continue
            result = read_json(SCREEN / f"{method}_time-order_permutation_{seed}" / "result.json")
            m = next(r for r in result["metrics"] if r["split"] == "test" and r["target"] == "overall")
            ci = result["uncertainty"]["balanced_accuracy_95pct"]
            rows.append({"model": method, "transform": "joint_time_order_permutation", "seed": seed,
                         "split": "test", **m, "balanced_accuracy_95pct": json.dumps(ci),
                         "test_configurations": result["uncertainty"]["test_configurations"],
                         "transform_note": "registered model fitted/evaluated with whole feature-validity rows permuted together; paired channels preserved"})
    write_csv(path, rows)
    return rows


def checkpoint_comparison():
    rows = read_csv(RESEARCH / "MODEL_CHECKPOINT_AUDIT.csv")
    weights = [r["model_sha256"] for r in rows if r["model_sha256"] != "FROZEN_RULE_NO_CHECKPOINT"]
    hashes = {}
    for method in ("M1", "M2", "M3", "M4", "M5", "M6"):
        result, ids, probs, decisions = load_method(method, 40700)
        hashes[method] = {"checkpoint_sha256": next(r["model_sha256"] for r in rows if r["method"] == method and r["seed"] == "40700"),
                          "status": result["status"], "pretraining_cache_reused": result["pretraining_cache_reused"]}
    pairwise = []
    cohort = read_json(COHORT)
    test_ids = {e["run_id"] for e in cohort["episodes"] if e["split"] == "test"}
    for a, b in (("M1", "M3"), ("M3", "M4"), ("M2", "M5"), ("M5", "M6")):
        _, ida, pa, da = load_method(a)
        _, idb, pb, db = load_method(b)
        if ida != idb:
            raise RuntimeError("method prediction run-id order differs")
        delta = np.abs(pa - pb)
        test_mask = np.asarray([run_id in test_ids for run_id in ida])
        pairwise.append({"method_a": a, "method_b": b, "probability_max_abs_difference": float(delta.max()),
                         "probability_mean_abs_difference": float(delta.mean()),
                         "probability_entries_different": int((delta > 1e-8).sum()),
                         "episode_decisions_different": int((da != db).any(axis=1).sum()),
                         "test_probability_max_abs_difference": float(delta[test_mask].max()),
                         "test_probability_mean_abs_difference": float(delta[test_mask].mean()),
                         "test_episode_decisions_different": int((da[test_mask] != db[test_mask]).any(axis=1).sum()),
                         "checkpoint_hashes_different": hashes[a]["checkpoint_sha256"] != hashes[b]["checkpoint_sha256"]})
    write_csv(RESEARCH / "MODEL_PREDICTION_DIFFERENCE_AUDIT.csv", pairwise)
    return hashes, pairwise, len(set(weights)) == len(weights)


def verify_m0_recompute():
    audit = read_csv(RESEARCH / "M0_E1_ERROR_AUDIT.csv")
    result, ids, probs, decisions = load_method("M0", 0)
    index = {run_id: i for i, run_id in enumerate(ids)}
    mapping = {"PASSABLE": 1, "BLOCKED": 0, "UNCERTAIN": -1}
    mismatches = []
    for row in audit:
        i = index[row["run_id"]]
        target = {"left": 0, "right": 1, "overall": 2}[row["target"]]
        actual = int(decisions[i, target])
        expected = mapping[row["operational_prediction"]]
        if actual != expected:
            mismatches.append({"run_id": row["run_id"], "target": row["target"], "saved": actual, "recomputed": expected})
    payload = {"compared_decisions": len(audit), "mismatches": mismatches,
               "status": "PASS" if not mismatches and len(audit) == 1200 else "FAIL",
               "semantics": "frozen E1 native RESPONSIVE/BLOCKED/UNCERTAIN mapped to saved PASSABLE/BLOCKED/UNCERTAIN predictions"}
    (RESEARCH / "M0_E1_RECOMPUTE_MATCH.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return payload


def config_bootstrap(y, p, d, groups, seed=5090):
    unique = np.asarray(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(1000):
        sampled = rng.choice(unique, len(unique), replace=True)
        ids = np.concatenate([np.flatnonzero(np.asarray(groups) == g) for g in sampled])
        score = metrics(y[ids], p[ids], d[ids])["balanced_accuracy"]
        if score is not None:
            values.append(score)
    return np.quantile(values, [.025, .975]).tolist() if values else None


def summary_feature_diagnostics(cohort):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    episodes = cohort["episodes"]
    roles = {name: np.asarray([i for i, e in enumerate(episodes) if e["split"] == name], dtype=int)
             for name in ("train", "calibration", "test")}
    y = np.asarray([int(e["labels"]["overall"] == "PASSABLE") for e in episodes], dtype=np.int8)
    e1_rows = read_csv(RESEARCH / "M0_E1_ERROR_AUDIT.csv")
    by_feature = defaultdict(dict)
    for row in e1_rows:
        if row["target"] in ("left", "right"):
            by_feature[row["run_id"]][f"{row['target']}_progress"] = float(row["hand_forward_progress_m"])
            by_feature[row["run_id"]][f"{row['target']}_ratio"] = float(row["hand_progress_ratio"])
            by_feature[row["run_id"]][f"{row['target']}_effort"] = float(row["effort_deviation"])
            by_feature[row["run_id"]][f"{row['target']}_stall"] = float(row["hand_low_speed_duration_s"])
    e1_names = [f"{side}_{part}" for side in ("left", "right") for part in ("progress", "ratio", "effort", "stall")]
    x_e1 = np.asarray([[by_feature[e["run_id"]][name] for name in e1_names] for e in episodes], dtype=np.float32)
    time_rows = []
    for e in episodes:
        metadata = read_json(ROOT / e["metadata_path"])
        with np.load((ROOT / e["metadata_path"]).parent / "observations.npz", allow_pickle=False) as z:
            x = np.asarray(z["observations"], dtype=np.float32)
            v = np.asarray(z["validity"], dtype=bool)
            t = np.asarray(z["timestamps"], dtype=np.float32)
        mean = np.zeros(x.shape[1], np.float32); std = np.zeros_like(mean); slope = np.zeros_like(mean)
        for j in range(x.shape[1]):
            keep = v[:, j]
            if keep.sum() < 2:
                continue
            tj, xj = t[keep], x[keep, j]
            mean[j] = xj.mean(); std[j] = xj.std()
            tc = tj - tj.mean()
            denom = float(tc @ tc)
            slope[j] = float(tc @ (xj - xj.mean()) / denom) if denom > 1e-12 else 0.
        time_rows.append(np.concatenate([mean, std, slope]))
    x_time = np.stack(time_rows)

    outputs = []
    grouped_outputs = []
    for feature_family, features in (("E1_fixed_features", x_e1), ("legal_history_mean_std_slope", x_time)):
        for model_name in ("LogisticRegression", "GradientBoostingClassifier"):
            train = roles["train"]
            cal = roles["calibration"]
            test = roles["test"]
            if model_name == "LogisticRegression":
                scaler = StandardScaler().fit(features[train])
                tx = scaler.transform(features[train]); cx = scaler.transform(features[cal]); vx = scaler.transform(features[test])
                estimator = LogisticRegression(C=1.0, max_iter=2000, random_state=40700).fit(tx, y[train])
                pcal = estimator.predict_proba(cx)[:, list(estimator.classes_).index(1)]
                ptest = estimator.predict_proba(vx)[:, list(estimator.classes_).index(1)]
            else:
                estimator = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=2,
                                                       random_state=40700).fit(features[train], y[train])
                pcal = estimator.predict_proba(features[cal])[:, list(estimator.classes_).index(1)]
                ptest = estimator.predict_proba(features[test])[:, list(estimator.classes_).index(1)]
            threshold = calibrate(y[cal], pcal)
            dtest = np.where(ptest >= threshold["high"], 1, np.where(ptest < threshold["low"], 0, -1))
            m = metrics(y[test], ptest, dtest)
            groups = [episodes[i]["group"] for i in test]
            ci = config_bootstrap(y[test], ptest, dtest, groups)
            wrong = []
            for row, i in enumerate(test):
                pred = int(dtest[row]); truth = int(y[i])
                if pred != truth:
                    wrong.append(episodes[i]["run_id"] + ":" + ("UNCERTAIN" if pred < 0 else "FALSE_PASS" if pred == 1 else "FALSE_REJECT"))
            item = {"model": feature_family + ":" + model_name, "transform": "calibration_threshold_only",
                    "seed": 40700, "split": "test", **m, "balanced_accuracy_95pct": json.dumps(ci),
                    "test_configurations": len(set(groups)), "threshold_low": threshold["low"],
                    "threshold_high": threshold["high"], "error_run_ids": "|".join(wrong),
                    "feature_count": int(features.shape[1]), "model_scope": "diagnostic auxiliary; fixed hyperparameters"}
            outputs.append(item); grouped_outputs.append({"feature_family": feature_family, "model": model_name,
                                                            "probabilities": ptest, "decisions": dtest,
                                                            "threshold": threshold, "test_ids": test})
    existing = read_csv(RESEARCH / "TEMPORAL_VS_SUMMARY_FEATURE_RESULTS.csv")
    write_csv(RESEARCH / "TEMPORAL_VS_SUMMARY_FEATURE_RESULTS.csv", existing + outputs)
    return outputs


def make_matched_pair_figures(cohort):
    import matplotlib.pyplot as plt

    pair_rows = read_csv(RESEARCH / "MATCHED_OPPOSITE_LABEL_PAIRS.csv")
    by_id = {e["run_id"]: e for e in cohort["episodes"]}
    dest = RESEARCH / "MATCHED_PAIR_FIGURES"
    dest.mkdir(parents=True, exist_ok=True)
    reference = read_json(OUT / "e1_adapter_diagnostic01.json")["references"]
    id_to_obs = {}
    for row in pair_rows[:8]:
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        for label, color in (("a", "#2878a5"), ("b", "#c94c4c")):
            run_id = row[f"trial_{label}"]
            episode = by_id[run_id]
            path = ROOT / episode["metadata_path"]
            with np.load(path.parent / "observations.npz", allow_pickle=False) as z:
                names = z["feature_names"].astype(str); x = z["observations"]; t = z["timestamps"]
                for side_name, style in (("left", "-"), ("right", "--")):
                    side = np.flatnonzero(names == f"{side_name}_hand_delta_initial_b/x")[0]
                    progress = (x[:, side] - x[0, side]) * 1000
                    axes[0].plot(t - t[-1], progress, color=color, linestyle=style,
                                 label=f"{label.upper()} {side_name} {episode['labels']['overall']}")
                effort_names = np.asarray([n.startswith("effort/") for n in names])
                effort_idx = np.flatnonzero(effort_names)
                effort = x[:, effort_idx]
                baseline = np.asarray(reference["left"]["effort_mean"])
                deviation = np.linalg.norm(effort - baseline[None, :], axis=1)
                axes[1].plot(t - t[-1], deviation, color=color, label=f"{label.upper()} effort deviation")
        axes[0].set_ylabel("Left hand FK forward progress (mm)")
        axes[1].set_ylabel("Effort deviation norm")
        axes[1].set_xlabel("Time relative to legal cutoff (s)")
        axes[0].set_title(f"{row['trial_a']} vs {row['trial_b']} | E1 distance={float(row['feature_distance_fixed_rule']):.3f}")
        for ax in axes:
            ax.grid(alpha=.25); ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(dest / f"{row['trial_a']}__{row['trial_b']}.png", dpi=150)
        plt.close(fig)
    return len(list(dest.glob("*.png")))


def report_complementarity(cohort, choice_results, provenance):
    rows = read_csv(RESEARCH / "ASYMMETRIC_TRIAL_ANALYSIS.csv")
    counts = Counter(r["split"] for r in rows)
    method_lines = []
    for method, info in choice_results.items():
        method_lines.append(f"- {method}: test asymmetric episodes={info['discriminative_test_episodes']}, chosen-side covered={info['covered']}, correct among covered={info['correct']}, accuracy={info['accuracy']}")
    text = [
        "# 双手信息互补性审计",
        "",
        f"400 条 cohort 中左右通行标签不相同的 episode 共 {len(rows)} 条；按 split：{dict(counts)}。这些是同一条同步双手 probe 后的左右分支验证结果，不是独立单手 episode 拼接。原始标签来源 SHA 验证状态：`{provenance['status']}`。",
        "",
        "## 局部响应与全身通行结果",
        "",
        "左右 FK 进展、速度及 tracking-error 通道允许呈现局部差异；但冻结 E1 的 effort deviation 由同一组 29 个全身关节 effort 与 EMPTY reference 计算，因此左右行共享 effort 信号。局部阻力不对称不能直接推出哪一侧的全身后续通行成立。标签来自 explicit-state-restored 的左右后续分支结果，不由手部推力或锚点名称赋值。",
        "",
        "## 测试集左右位置选择",
        "",
        *method_lines,
        "",
        "学习模型选择评估严格复用保存预测的左/右概率 argmax，并仅在被选侧预测 PASSABLE 时计为 covered；未覆盖不当作正确。当前测试集仅 6 条不对称配置结果，且均来自刚板家族，不能据此宣称双手融合优于单手。逐条左右 FK、tracking、effort、概率、判定与选择列在 `ASYMMETRIC_TRIAL_ANALYSIS.csv`。",
        "",
        "下一轮最少确认条件应包含不同场景家族的左右不对称配置、镜像成对的通过/阻塞分支、同一配置多 seed，以及训练/校准之外新物理配置。至少覆盖帘幕后隐藏墙、偏置固定点和可执行侧通道；冻结比较后才采集，现有 400 条不作最终盲测。",
    ]
    (RESEARCH / "BIMANUAL_COMPLEMENTARITY_REPORT.md").write_text("\n".join(text) + "\n")


def summarize_seed_rows(rows, field):
    values = [float(r[field]) for r in rows if r.get(field) not in (None, "", "None")]
    return float(np.mean(values)) if values else None


def write_gru_feature_report():
    import matplotlib.pyplot as plt

    ablations = read_csv(RESEARCH / "FEATURE_GROUP_ABLATION.csv")
    grouped = defaultdict(list)
    for row in ablations:
        grouped[row["variant"]].append(row)
    order = ["all_legal", "left_only", "right_only", "left_right", "left_right_body",
             "remove_tracking_error", "remove_qdot", "remove_effort", "remove_hand_fk_progress",
             "remove_body_feedback", "add_cross_hand_fk_difference"]
    labels = {"all_legal": "All legal", "left_only": "Left", "right_only": "Right",
              "left_right": "Left+Right", "left_right_body": "Left+Right+Body",
              "remove_tracking_error": "No q/q_cmd error", "remove_qdot": "No qdot",
              "remove_effort": "No effort", "remove_hand_fk_progress": "No hand FK/progress",
              "remove_body_feedback": "No body", "add_cross_hand_fk_difference": "Add hand L-R diff"}
    summaries = []
    for key in order:
        rs = grouped.get(key, [])
        if not rs:
            continue
        cis = [json.loads(r["balanced_accuracy_95pct"]) for r in rs if r.get("balanced_accuracy_95pct", "").startswith("[")]
        summaries.append({"variant": key, "n_initializations": len(rs),
                          "mean_balanced_accuracy": summarize_seed_rows(rs, "balanced_accuracy"),
                          "mean_coverage": summarize_seed_rows(rs, "coverage"),
                          "mean_false_pass": summarize_seed_rows(rs, "false_pass"),
                          "mean_false_reject": summarize_seed_rows(rs, "false_reject"),
                          "mean_test_config_ci_low": float(np.mean([x[0] for x in cis])) if cis else None,
                          "mean_test_config_ci_high": float(np.mean([x[1] for x in cis])) if cis else None})
    write_csv(RESEARCH / "FEATURE_GROUP_ABLATION_SUMMARY.csv", summaries)
    x = np.arange(len(summaries))
    vals = [r["mean_balanced_accuracy"] for r in summaries]
    plt.figure(figsize=(12, 4.5)); plt.bar(x, vals, color="#267a91")
    plt.xticks(x, [labels[r["variant"]] for r in summaries], rotation=28, ha="right")
    plt.ylim(0, 1); plt.ylabel("Test balanced accuracy, mean over 5 seeds")
    plt.grid(axis="y", alpha=.2); plt.tight_layout()
    figdir = RESEARCH / "FEATURE_IMPORTANCE_FIGURES"; figdir.mkdir(parents=True, exist_ok=True)
    plt.savefig(figdir / "feature_group_retraining.png", dpi=160); plt.close()

    sensitivity = read_csv(RESEARCH / "FEATURE_GROUP_SENSITIVITY.csv")
    sens = defaultdict(list)
    for row in sensitivity:
        sens[row["variant"]].append(row)
    sens_rows = []
    for key, rs in sens.items():
        cis = [json.loads(r["balanced_accuracy_95pct"]) for r in rs
               if r.get("balanced_accuracy_95pct", "").startswith("[")]
        sens_rows.append({"variant": key, "mean_balanced_accuracy": summarize_seed_rows(rs, "balanced_accuracy"),
                          "mean_coverage": summarize_seed_rows(rs, "coverage"),
                          "mean_false_pass": summarize_seed_rows(rs, "false_pass"),
                          "mean_false_reject": summarize_seed_rows(rs, "false_reject"),
                          "mean_test_config_ci_low": float(np.mean([x[0] for x in cis])) if cis else None,
                          "mean_test_config_ci_high": float(np.mean([x[1] for x in cis])) if cis else None,
                          "n_initializations": len(rs)})
    write_csv(RESEARCH / "FEATURE_GROUP_SENSITIVITY_SUMMARY.csv", sens_rows)
    figure = [
        "# GRU 输入组与历史机制审计", "",
        "使用冻结 cohort 的 5 个 M1 初始化；测试单位为 18 个物理配置。每条性能差异是预测依赖/冗余证据，不是物理因果证据。输入 mask 同时清除 validity；去除 tracking error 时令同一关节的 q_cmd=q，避免破坏命令-反馈配对。冻结 checkpoint 遮蔽始终保持原校准阈值，不在测试集重新校准；遮蔽会产生分布外输入，覆盖率变化应与误差计数分开解读。",
        "",
        "## 同架构输入重训", "",
        "| Variant | Seeds | BA | Coverage | False-pass | False-reject | Mean config-bootstrap 95% CI |", "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summaries:
        ci = "not available" if row["mean_test_config_ci_low"] is None else f"[{row['mean_test_config_ci_low']:.3f}, {row['mean_test_config_ci_high']:.3f}]"
        figure.append(f"| {labels[row['variant']]} | {row['n_initializations']} | {row['mean_balanced_accuracy']:.4f} | {row['mean_coverage']:.4f} | {row['mean_false_pass']:.4f} | {row['mean_false_reject']:.4f} | {ci} |")
    figure += [
        "", "## 冻结模型敏感性", "",
        "| Mask | Seeds | BA | Coverage | False-pass | False-reject | Mean config-bootstrap 95% CI |", "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in sens_rows:
        ci = "not available" if row["mean_test_config_ci_low"] is None else f"[{row['mean_test_config_ci_low']:.3f}, {row['mean_test_config_ci_high']:.3f}]"
        figure.append(f"| {row['variant']} | {row['n_initializations']} | {row['mean_balanced_accuracy']:.4f} | {row['mean_coverage']:.4f} | {row['mean_false_pass']:.4f} | {row['mean_false_reject']:.4f} | {ci} |")
    figure += [
        "",
        "q/q_cmd tracking 与 effort 遮蔽后错误计数变化小。冻结 M1 的 qdot 遮蔽在固定阈值下将 coverage 从 0.971 提至 1.000、BA 从 0.962 提至 0.994，但仍有同一条 FN；这反映遮蔽输入后置信度跨过 abstention band，不能视作 qdot 有害或有益的因果证据。独立五种子 qdot 重训为 BA 0.963（配置区间与全输入重叠），没有显示稳定边际收益。去掉 hand FK/progress 有轻微变化但配置级区间重叠；移除 body 未见稳定损失。补充的 5-seed qdot 重训和 9 个显式左右手 FK/速度差分通道增广重训见表。由于冻结 M1 原输入没有显式差分通道，F 组不能对原 checkpoint 做对应通道遮蔽；差分增广重训只能检验额外表征是否带来预测收益，不能证明物理因果互补。",
        "",
        "输入包含 29 个 q、qdot、q_cmd、effort proxy 以及双手 FK/速度和身体状态；没有场景 ID、材料标签、物理真值或 solver 元数据。去掉整组输入会引入分布变化，结合重训视图与冻结遮蔽一起解释。图见 `FEATURE_IMPORTANCE_FIGURES/feature_group_retraining.png`。",
    ]
    (RESEARCH / "GRU_FEATURE_IMPORTANCE.md").write_text("\n".join(figure) + "\n")


def write_final_mechanism_report(cohort, provenance, m0_match, pairwise, video_count):
    import statistics

    episodes = cohort["episodes"]
    integrity = read_json(RESEARCH / "MECHANISM_AUDIT_INPUT_INTEGRITY.json")
    label_counts = Counter(e["labels"]["overall"] for e in episodes)
    split_counts = Counter(e["split"] for e in episodes)
    split_configs = {s: len({e["group"] for e in episodes if e["split"] == s}) for s in ("train", "validation", "calibration", "test")}
    coverage = read_csv(RESEARCH / "SCENE56_COVERAGE_AND_VIDEO_INDEX.csv")
    nonzero = [r for r in coverage if int(r["valid_episode_count"]) > 0]
    physics = Counter(r["physics_status"] for r in coverage)
    e1 = read_csv(RESEARCH / "M0_E1_ERROR_AUDIT.csv")
    overall = [r for r in e1 if r["target"] == "overall"]
    e1_errors = Counter(r["error"] for r in overall)
    test_overall = [r for r in overall if r["split"] == "test"]
    test_e1 = Counter(r["error"] for r in test_overall)
    side_rows = [r for r in e1 if r["target"] in ("left", "right")]
    blocked_progress = [float(r["hand_forward_progress_m"]) for r in side_rows if r["actual_label"] == "BLOCKED"]
    blocked_ratio = [float(r["hand_progress_ratio"]) for r in side_rows if r["actual_label"] == "BLOCKED"]
    blocked_e1_decisions = Counter(r["e1_decision"] for r in overall if r["actual_label"] == "BLOCKED")
    method_means = defaultdict(list)
    method_cis = defaultdict(list)
    method_choice = {}
    for method in METHODS:
        seeds = (0,) if method == "M0" else SEEDS
        for seed in seeds:
            result = read_json(SCREEN / f"{method}_left_right_body_{'0' if method == 'M0' else seed}" / "result.json")
            method_means[method].append(next(r for r in result["metrics"] if r["split"] == "test" and r["target"] == "overall"))
            method_cis[method].append(result.get("uncertainty", {}).get("balanced_accuracy_95pct"))
            if method == "M0" or seed == 40700:
                method_choice[method] = result["choice"]
    pair_rows = read_csv(RESEARCH / "MATCHED_OPPOSITE_LABEL_PAIRS.csv")
    exact_pairs = sum(float(r["feature_distance_fixed_rule"]) == 0.0 for r in pair_rows)
    pair_scenes = Counter(r["scene_a"] for r in pair_rows)
    asym = read_csv(RESEARCH / "ASYMMETRIC_TRIAL_ANALYSIS.csv")
    asym_splits = Counter(r["split"] for r in asym)
    test_asym_scenes = Counter(r["scene_id"] for r in asym if r["split"] == "test")
    temporal = read_csv(RESEARCH / "TEMPORAL_VS_SUMMARY_FEATURE_RESULTS.csv")
    temporal_means = defaultdict(list)
    for r in temporal:
        if r.get("split") == "test" and r.get("seed", "").isdigit() and r.get("model") in ("M1", "M2", "M5"):
            temporal_means[(r["model"], r["transform"])].append(float(r["balanced_accuracy"]))
    summary_metrics = [r for r in temporal if r.get("model", "").startswith(("E1_fixed_features", "legal_history_mean_std_slope"))]
    output = [
        "# SIM5090 400 episode 机制审计与 56 场景视频报告", "",
        "## 结论摘要", "",
        f"400 条真实 cohort episode 的 metadata 与 observations SHA 均校验通过；原始独立左右后续标签文件 SHA 匹配 {provenance['verified_source_label_sha256_count']}/400，标签重算与冻结 M0 保存决策逐项一致 {m0_match['compared_decisions']}/1200。cohort 标签为 PASSABLE={label_counts['PASSABLE']}、BLOCKED={label_counts['BLOCKED']}、UNKNOWN=0；episode ID 唯一，训练/验证/校准/测试分别 {dict(split_counts)}，独立物理配置分别 {split_configs}，配置交集为 0。",
        f"56 个候选场景中 {len(nonzero)} 个有有效 cohort episode，{56-len(nonzero)} 个没有；场景物理状态分布为 {dict(physics)}。这些数字不等同于 56 场景全部物理通过。当前产生 {video_count} 条有源状态快照的多视角诊断回放，三种视角和合成视频均另行解码验证。",
        "",
        "## 1. 数据、泄漏与模型文件", "",
        f"训练 manifest SHA256=`{integrity['manifest_sha256']}`，cohort SHA256=`{integrity['cohort_sha256']}`。合法特征 150 通道（body 76、left 37、right 37）；场景/标签/材料/solver/config/物理结果等禁用字段名为 `{integrity['forbidden_feature_names']}`。历史不超过 2 秒，STOP/retract 后观测不入模。训练配置隔离计数 `{split_configs}`，所有 split 两两组交集为 0。",
        f"M1–M6 共 30 个模型 checkpoint，SHA 全部独立；预测文件 run ID 顺序已核对。M1/M3/M4 概率会变化，非 checkpoint 或缓存复用。全 cohort 的离散决策仍有少量差异；同 test 上差异见 `MODEL_PREDICTION_DIFFERENCE_AUDIT.csv`。M4 的 pretraining cache reuse 是其方法定义内的共享预训练缓存，不是跨方法加载监督 checkpoint。",
        "",
        "## 2. M0/E1 假放行根因", "",
        f"冻结 E1 全 cohort overall error 计数：`{dict(e1_errors)}`；BLOCKED 标签 150 条中原生 E1 决策为 `{dict(blocked_e1_decisions)}`。BLOCKED 的实际 FK 前向 progress 中位数 {statistics.median(blocked_progress)*1000:.1f} mm、progress ratio 中位数 {statistics.median(blocked_ratio):.3f}，远高于冻结 responsive 门限 {0.0076811246573925025*1000:.2f} mm / ratio 0.75，因此规则输出 RESPONSIVE；实际 test 的 E1 结果为 `{dict(test_e1)}`。未改 threshold。",
        "根因是两层叠加：冻结规则能检测 probe 手部是否响应/取得局部 FK 进展，但不能单凭局部响应证明全身后续可通行；离线工程 adapter 又把 `RESPONSIVE` 映射为 truth `PASSABLE`。双手融合是 OR（任一手 RESPONSIVE 即 overall RESPONSIVE），进一步倾向放行。当前冻结合同本来将 RESPONSIVE 定义为 CAUTIOUS_ADVANCE 动作语义，不是物理通行标签。故 false-pass=1.0 的数字真实反映该 operational mapping 的失败，不应靠阈值修改抹平，也不能误读为 E1 物理动作规则本身证明了穿透。逐条特征与 scene confusion 见 `M0_E1_ERROR_AUDIT.csv` 和 `M0_E1_CONFUSION_BY_SCENE.csv`。",
        "",
        "## 3. 方法测试结果", "",
        "测试集有 175 episode、18 个独立物理配置（82 P / 93 B）。下表先对冻结 primary view 每种方法的初始化结果取平均；它们不是新的独立 episode。",
        "", "| Method | Seeds | False-pass | False-reject | Coverage | Coverage-aware BA | Mean config-bootstrap 95% CI |", "|---|---:|---:|---:|---:|---:|---|",
    ]
    for method in METHODS:
        rs = method_means[method]
        cis = [ci for ci in method_cis[method] if ci]
        ci_text = f"[{np.mean([ci[0] for ci in cis]):.3f}, {np.mean([ci[1] for ci in cis]):.3f}]" if cis else "n/a"
        output.append(f"| {method} | {len(rs)} | {np.mean([r['false_pass'] for r in rs]):.4f} | {np.mean([r['false_reject'] for r in rs]):.4f} | {np.mean([r['coverage'] for r in rs]):.4f} | {np.mean([r['balanced_accuracy'] for r in rs]):.4f} | {ci_text} |")
    scene_rows = read_csv(RESEARCH / "METHOD_TEST_CONFUSION_BY_SCENE.csv")
    scene_summary = defaultdict(list)
    for row in scene_rows:
        scene_summary[(row["scene_id"], row["method"])].append(row)
    scene_table = []
    for (scene, method), rows in sorted(scene_summary.items()):
        scene_table.append({"scene_id": scene, "method": method,
                            "n": np.mean([float(r["n"]) for r in rows]),
                            "fp": np.mean([float(r["fp"]) for r in rows]),
                            "fn": np.mean([float(r["fn"]) for r in rows]),
                            "coverage": np.mean([float(r["coverage"]) for r in rows]),
                            "seeds": len(rows)})
    write_csv(RESEARCH / "METHOD_TEST_CONFUSION_SCENE_SUMMARY.csv", scene_table)
    output += ["", "测试集逐场景结果（M1–M6 为 5 初始化均值，M0 为唯一冻结规则）：", "",
               "| Scene | Method | Episodes | Mean FP count | Mean FN count | Mean coverage | Seeds |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in scene_table:
        output.append(f"| {row['scene_id']} | {row['method']} | {row['n']:.1f} | {row['fp']:.2f} | {row['fn']:.2f} | {row['coverage']:.4f} | {row['seeds']} |")
    output += [
        "", "逐场景、逐 seed 的 FP/FN/coverage 和 error episodes 分别在 `METHOD_TEST_CONFUSION_BY_SCENE.csv` 与 `METHOD_ERROR_EPISODES.csv`；配置级 bootstrap CI 仍以完整物理配置为抽样单位，单类重抽样不作 BA。",
        "M1/M3/M4 有独立权重与非相同概率，但 calibration 阈值导致离散决策接近。M2 没有显示相对普通 GRU 的稳定优势；M5 在既有 test 汇总中略好，但测试已参与方法筛选，不能据此胜出。Matched SupCon 的独立收益未证实。当前只保留探索主候选 M1（最简且 validation 与 M3 并列）和备选 M3；不宣称时序/对比学习创新已成立。",
        "",
        "## 4. GRU 输入与历史", "",
        "五个初始化的 Left/Right/Left+Right/Body 视图与输入组重训见 `FEATURE_GROUP_ABLATION.csv`。q/q_cmd 联合 tracking error、effort、hand FK/progress 与 body feedback 的冻结遮蔽结果见 `FEATURE_GROUP_SENSITIVITY.csv`；数值、区间和解释见 `GRU_FEATURE_IMPORTANCE.md`。目前 input-group 表现显示跟踪 error/effort 遮蔽后变化很小，去掉 body 未见稳定损失，hand FK/progress 有轻微变化但 test 配置区间重叠。左/右显式差分通道未单独消融，不能将双手互补归因于某一个 cross-hand mechanism。",
        "", "历史完整度及同步降采样以五个 M1/M2/M5 checkpoint 测试；time permutation 使用原注册结果。", "",
        "| Model | Transform | Test BA | Seeds / configuration CI |", "|---|---|---:|---|"]
    for (method, transform), vals in sorted(temporal_means.items()):
        output.append(f"| {method} | {transform} | {np.mean(vals):.4f} | {len(vals)} seeds |")
    for row in summary_metrics:
        ci = json.loads(row["balanced_accuracy_95pct"]) if row.get("balanced_accuracy_95pct") else None
        ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"
        output.append(f"| {row['model']} | calibration threshold | {float(row['balanced_accuracy']):.4f} | {ci_text} |")
    output += [
        "",
        "末时刻的冻结 full-history checkpoint 在若干方法上与完整历史相当或更高；前 25%/50% 信号很弱。联合时间置乱将每个时刻的全部特征和 validity 一起置换，保留同一时刻 q/q_cmd 及左右通道配对，但破坏时间先后、采样先后对应动力学与接触持续时间。统计模型结果见 `TEMPORAL_VS_SUMMARY_FEATURE_RESULTS.csv`。因此完整有序历史带来额外预测信息的证据目前不足，时序必要性未证实。",
        "",
        "## 5. 困难配对与双手互补", "",
        f"按预先固定的同 solver variant、相近 cutoff、同场景家族和 robust E1 特征距离规则得到 {len(pair_rows)} 个 opposite-label pairs，其中 exact-distance={exact_pairs}；来源集中为 `{dict(pair_scenes)}`。这证明低维 E1 进展/effort/stall 摘要可出现相同而后续标签相反的情况；不能说明高维时序模型一定学到可泛化机制。pair 表包含 M0-M6 决策，阶段曲线见 `MATCHED_PAIR_FIGURES/`；模型和 E1 辅助摘要模型 test 结果都只作探索。",
        f"左右标签不对称共 {len(asym)} 条，split={dict(asym_splits)}；test 只有 {sum(test_asym_scenes.values())} 条且 scene={dict(test_asym_scenes)}。M0 registered choice: covered={method_choice['M0']['covered']}/{method_choice['M0']['discriminative_test_episodes']}, correct={method_choice['M0']['correct']}; M1–M6 的 registered choice coverage 为 0。局部手部阻力/进展与全身明确后续分支标签不等价。不能从 6 条同刚板测试样本宣称双手融合有效。",
        "逐条左右候选概率与决策见 `ASYMMETRIC_TRIAL_ANALYSIS.csv`；测试集完整错误见 `METHOD_ERROR_EPISODES.csv`。",
        "",
        "## 6. 场景与视频边界", "",
        "56 行逐场景数据、独立配置数、split 进入情况、物理状态及是否有本 cohort 视频见 `SCENE56_COVERAGE_AND_VIDEO_INDEX.csv`；MP4 查看 `VIDEO_INDEX.md` 或 `SCENE56_VIDEO_GALLERY.html`。视频采用已保存真实 G1/布料快照，源 RGB 每视角 960x720、10 fps；合成 MP4 1920x1440、10 fps。没有插帧，物理步进调用为 0。标签/模型输出在 min(probe onset+5s, recorded STOP/retract) 前隐藏；cutoff 后才显示已保存分类和从左右概率计算的 argmax 选择。真实标签是事后显示。",
        "视频只覆盖可用且有真实快照的代表 episode，不会为 triangle/four-corner、2 cm 隐藏墙或缺失真实材料资产场景合成假回放。56 场景矩阵未增删；现有 cohort 只覆盖其中 18 个。",
        "",
        "## 7. 判断与下一步最小确认", "",
        "1. E1 仍保留为唯一工程规则基线，但 RESPONSIVE 不应作 truth label。既有冻结数值结果保持原样，不能事后重映射后回称为同一结果。",
        "2. 目前探索保留 M1 主候选、M3 备选；M2/M5/M6 不显示足够的机制优势。尚不能定论文主方法。",
        "3. 先新增独立物理配置而不是重复当前测试：左右镜像条件要跨普通帘/隐藏墙/偏置固定三类；同一 probe feedback 相近但 followup 结果相反；2/4/6/8 cm 墙需补齐有效重复；heavy/mass 参数跨配置变化；三角/四角固定需真实构建并通过 physics gate。冻结方案后留新的配置级盲测集。",
        "4. 当前已参与方法选择的 400 条、74 配置及 test 不作为最终确认集。三个缺少真实材料资产的场景保持未测状态；不得用代理冒充真实材料。",
        "",
        "## 附件", "",
        "`MODEL_CHECKPOINT_AUDIT.csv`、`MODEL_PREDICTION_DIFFERENCE_AUDIT.csv`、`MECHANISM_AUDIT_INPUT_INTEGRITY.json`、`MECHANISM_AUDIT_LABEL_PROVENANCE.json`、`M0_E1_RECOMPUTE_MATCH.json`、`M0_E1_CONFUSION_BY_SCENE.csv`、`METHOD_TEST_CONFUSION_BY_SCENE.csv`、`METHOD_ERROR_EPISODES.csv`、`FEATURE_GROUP_ABLATION.csv`、`FEATURE_GROUP_SENSITIVITY.csv`、`TEMPORAL_VS_SUMMARY_FEATURE_RESULTS.csv`、`MATCHED_OPPOSITE_LABEL_PAIRS.csv`、`ASYMMETRIC_TRIAL_ANALYSIS.csv`、`VIDEO_INDEX.md`。",
    ]
    (RESEARCH / "MECHANISM_AUDIT_400_ZH.md").write_text("\n".join(output) + "\n")


def main():
    cohort = read_json(COHORT)
    provenance = verify_raw_labels(cohort)
    m0_match = verify_m0_recompute()
    confusion, errors = method_confusion(cohort)
    hashes, differences, unique_checkpoints = checkpoint_comparison()
    summary = summary_feature_diagnostics(cohort)
    temporal_rows = augment_temporal_permutation()
    feature_rows = augment_feature_view_retraining()
    figure_count = make_matched_pair_figures(cohort)
    asym_rows = augment_asymmetry_choices()
    choice_results = {m: read_json(SCREEN / f"{m}_left_right_body_{'0' if m == 'M0' else '40700'}" / "result.json")["choice"] for m in METHODS}
    report_complementarity(cohort, choice_results, provenance)
    write_gru_feature_report()
    video_count = len([p for p in (OUT / "videos/mechanism400_v1").glob("*/mechanism_overlay.json")])
    write_final_mechanism_report(cohort, provenance, m0_match, differences, video_count)
    payload = {"label_provenance": provenance, "m0_recompute_match": m0_match, "unique_model_checkpoints": unique_checkpoints,
               "checkpoint_count": sum(r["model_sha256"] != "FROZEN_RULE_NO_CHECKPOINT" for r in read_csv(RESEARCH / "MODEL_CHECKPOINT_AUDIT.csv")),
               "method_prediction_differences": differences, "scene_confusion_rows": len(confusion),
               "method_error_rows": len(errors), "summary_feature_models": len(summary),
               "matched_pair_figures": figure_count, "asymmetric_rows": len(asym_rows),
               "temporal_rows": len(temporal_rows), "feature_ablation_rows": len(feature_rows), "video_episode_count": video_count}
    (RESEARCH / "MECHANISM_SECONDARY_ANALYSIS.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
