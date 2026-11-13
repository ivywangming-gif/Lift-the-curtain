"""Frozen-model sensitivity, input ablations, and history diagnostics for SIM5090."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/round4070_comprehensive_traversability/sim5090_v2"
RESEARCH = REPO / "research/round4070_comprehensive_traversability/sim5090_v2"
MECH_OUT = OUT / "mechanism400_v1"
sys.path.insert(0, str(REPO / "scripts/round4070_g"))
from train_sim5090_screening_v2 import (  # noqa: E402
    calibrate, fit, load_data, metrics, model, predict, selected_inputs,
)
from run_sim5090_v1 import read, sha  # noqa: E402

SEEDS = (40700, 40701, 40702, 40703, 40704)
METHODS = ("M1", "M2", "M5")
VIEW = "Left+Right+Body"
TARGET = 2


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def decision(p, threshold):
    return np.where(p >= threshold["high"], 1, np.where(p < threshold["low"], 0, -1))


def grouped_interval(y, p, thresholds, groups, seed=5090):
    d = decision(p, thresholds)
    base = metrics(y, p, d)
    unique = sorted(set(groups))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(500):
        selected = rng.choice(unique, len(unique), replace=True)
        ids = np.concatenate([np.flatnonzero(np.asarray(groups) == group) for group in selected])
        value = metrics(y[ids], p[ids], d[ids])["balanced_accuracy"]
        if value is not None:
            values.append(value)
    base["balanced_accuracy_95pct"] = np.quantile(values, [.025, .975]).tolist() if values else None
    base["test_configurations"] = len(unique)
    return base


def load_context():
    cohort = read(OUT / "screening400_cohort_v1.json")
    x, valid, z, y, roles, observations, groups, mean, std, lengths = load_data(cohort)
    names = np.asarray(observations[0]["feature_names"]).astype(str)
    return cohort, x, valid, z, y, roles, observations, groups, mean, std, lengths, names


def build_x(raw, valid, mean, std, names, mask=None, raw_override=None):
    values = np.array(raw, copy=True)
    validity = np.array(valid, copy=True)
    if raw_override:
        for dest, source in raw_override.items():
            values[:, :, np.flatnonzero(names == dest)[0]] = values[:, :, np.flatnonzero(names == source)[0]]
    if mask is not None:
        values[:, :, mask] = 0.0
        validity[:, :, mask] = False
    normalized = np.where(validity, np.clip((values - mean) / std, -10, 10), 0.0).astype(np.float32)
    return np.concatenate([normalized, validity.astype(np.float32)], axis=-1)


def load_frozen(method, seed):
    slug = "left_right_body"
    folder = OUT / "screening/screening400_v1" / f"{method}_{slug}_{seed}"
    result = read(folder / "result.json")
    state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    return result, state, folder


def metric_row(model_name, transform, seed, split, result):
    return {
        "model": model_name, "transform": transform, "seed": seed, "split": split,
        "n": result["n"], "tp": result["tp"], "tn": result["tn"], "fp": result["fp"],
        "fn": result["fn"], "uncertain": result["uncertain"], "false_pass": result["false_pass"],
        "false_reject": result["false_reject"], "coverage": result["coverage"],
        "balanced_accuracy": result["balanced_accuracy"],
        "balanced_accuracy_95pct": result.get("balanced_accuracy_95pct"),
        "test_configurations": result.get("test_configurations"),
    }


def history_transform(xx, lengths, kind):
    out = np.zeros_like(xx)
    new_lengths = np.ones_like(lengths)
    for i, length in enumerate(lengths):
        n = int(length)
        if kind == "full":
            idx = np.arange(n); take = n
        elif kind.startswith("prefix_"):
            take = max(1, int(np.ceil(n * float(kind.split("_")[1]) / 100.)))
            idx = np.arange(take)
        elif kind == "last_timestep":
            idx = np.array([n - 1]); take = 1
        elif kind.startswith("downsample_"):
            factor = int(kind.split("_")[1])
            take = max(1, int(np.ceil(n / factor)))
            idx = np.linspace(0, n - 1, take).round().astype(int)
        else:
            raise ValueError(kind)
        out[i, :take] = xx[i, idx]
        new_lengths[i] = take
    return out, new_lengths


def primary_thresholds(method, seed):
    return read(OUT / "screening/screening400_v1" / f"{method}_left_right_body_{seed}/result.json")["thresholds"]


def run_history(cohort, x, y, roles, groups, lengths, rows):
    for method in METHODS:
        for seed in SEEDS:
            result, state, _ = load_frozen(method, seed)
            net = model("GRU" if method == "M1" else "CNN", x.shape[-1])
            net.load_state_dict(state); net.eval()
            thresholds = result["thresholds"]
            transforms = ("full", "prefix_25", "prefix_50", "prefix_75", "last_timestep", "downsample_2", "downsample_4")
            for transform in transforms:
                xx, ll = history_transform(x, lengths, transform)
                p = predict(net, xx, ll)[:, TARGET]
                score = grouped_interval(y[:, TARGET][roles["test"]], p[roles["test"]], thresholds[TARGET],
                                         [cohort["episodes"][i]["group"] for i in roles["test"]])
                rows.append(metric_row(method, transform, seed, "test", score))
            del net; torch.cuda.empty_cache()


def run_frozen_occlusion(cohort, raw, valid, mean, std, z, names, y, roles, groups, lengths, rows):
    all_names = np.ones(len(names), dtype=bool)
    masks = {
        "remove_effort": np.array([n.startswith("effort/") for n in names]),
        "remove_hand_fk_progress": np.array(["_hand_" in n for n in names]),
        "remove_body_feedback": np.array([n.startswith(("base_", "projected_gravity", "imu_")) for n in names]),
        "remove_q_qcmd_tracking": np.array([n.startswith(("q/", "q_cmd/")) for n in names]),
    }
    variants = {"all_legal": (all_names, {})}
    for name, mask in masks.items(): variants[name] = (mask, {})
    for method in ("M1",):
        for seed in SEEDS:
            result, state, _ = load_frozen(method, seed)
            net = model("GRU", len(names) * 2); net.load_state_dict(state); net.eval()
            for variant, (mask, override) in variants.items():
                if variant == "all_legal":
                    xx = np.concatenate([z, valid.astype(np.float32)], axis=-1)
                elif variant == "remove_q_qcmd_tracking":
                    q = {n[2:]: n for n in names if n.startswith("q/")}
                    qcmd = {n[5:]: n for n in names if n.startswith("q_cmd/")}
                    overrides = {qcmd[k]: q[k] for k in q if k in qcmd}
                    xx = build_x(raw, valid, mean, std, names, mask=None, raw_override=overrides)
                else:
                    xx = build_x(raw, valid, mean, std, names, mask=mask)
                p = predict(net, xx, lengths)[:, TARGET]
                score = grouped_interval(y[:, TARGET][roles["test"]], p[roles["test"]], result["thresholds"][TARGET],
                                         [cohort["episodes"][i]["group"] for i in roles["test"]])
                rows.append({"model": "M1", "seed": seed, "variant": variant, **score,
                             "delta_balanced_accuracy": score["balanced_accuracy"]})
            del net; torch.cuda.empty_cache()


def run_input_retraining(cohort, raw, valid, mean, std, z, names, y, roles, groups, lengths, rows):
    variants = {
        "all_legal": None,
        "remove_tracking_error": "tracking",
        "remove_effort": "effort",
        "remove_hand_fk_progress": "hands",
        "remove_body_feedback": "body",
    }
    for variant, mode in variants.items():
        if variant == "all_legal":
            continue  # The frozen all-legal M1 results are the registered comparison.
        mask = np.zeros(len(names), dtype=bool)
        if mode == "effort": mask = np.array([n.startswith("effort/") for n in names])
        if mode == "hands": mask = np.array(["_hand_" in n for n in names])
        if mode == "body": mask = np.array([n.startswith(("base_", "projected_gravity", "imu_")) for n in names])
        if mode == "tracking":
            q = {n[2:]: n for n in names if n.startswith("q/")}
            qcmd = {n[5:]: n for n in names if n.startswith("q_cmd/")}
            overrides = {qcmd[k]: q[k] for k in q if k in qcmd}
        else:
            overrides = {}
        xx = build_x(raw, valid, mean, std, names, mask=mask if mode != "tracking" else None, raw_override=overrides)
        out = MECH_OUT / "feature_ablation" / variant
        out.mkdir(parents=True, exist_ok=True)
        for seed in SEEDS:
            net, curve, seconds = fit("M1", xx, y, roles, cohort, seed, out / f"unused_cache_{seed}.pt", lengths)
            p = predict(net, xx, lengths)
            thresholds = [calibrate(y[roles["calibration"], j], p[roles["calibration"], j]) for j in range(3)]
            score = grouped_interval(y[:, TARGET][roles["test"]], p[roles["test"], TARGET], thresholds[TARGET],
                                     [cohort["episodes"][i]["group"] for i in roles["test"]])
            folder = out / str(seed); folder.mkdir(exist_ok=True)
            torch.save(net.state_dict(), folder / "model.pt")
            json_write(folder / "run.json", {"variant": variant, "seed": seed, "seconds": seconds,
                                              "thresholds": thresholds, "curve": curve, "source_cohort_sha256": sha(OUT/'screening400_cohort_v1.json')})
            rows.append({"model": "M1", "variant": variant, "seed": seed, **score})
            del net; torch.cuda.empty_cache()


def plot_importance(rows):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    grouped = {}
    for row in rows:
        if row.get("variant") in ("all_legal", "remove_effort", "remove_hand_fk_progress", "remove_body_feedback", "remove_q_qcmd_tracking"):
            grouped.setdefault(row["variant"], []).append(float(row["balanced_accuracy"]))
    names = list(grouped); values = [np.mean(grouped[k]) for k in names]
    plt.figure(figsize=(9, 4)); plt.bar(names, values, color="#2f6f95"); plt.ylim(0, 1)
    plt.ylabel("Test balanced accuracy"); plt.xticks(rotation=25, ha="right"); plt.tight_layout()
    path = RESEARCH / "FEATURE_IMPORTANCE_FIGURES/input_ablation_balanced_accuracy.png"
    path.parent.mkdir(parents=True, exist_ok=True); plt.savefig(path, dpi=160); plt.close()


def main():
    torch.set_num_threads(1)
    cohort, raw, valid, z, y, roles, observations, groups, mean, std, lengths, names = load_context()
    history_rows = []
    run_history(cohort, np.concatenate([z, valid.astype(np.float32)], axis=-1), y, roles, groups, lengths, history_rows)
    # Frozen time-order results are already in the registered output; add them with the same schema.
    write_csv(RESEARCH / "TEMPORAL_VS_SUMMARY_FEATURE_RESULTS.csv", history_rows)
    occlusion_rows = []
    run_frozen_occlusion(cohort, raw, valid, mean, std, z, names, y, roles, groups, lengths, occlusion_rows)
    retrain_rows = []
    run_input_retraining(cohort, raw, valid, mean, std, z, names, y, roles, groups, lengths, retrain_rows)
    write_csv(RESEARCH / "FEATURE_GROUP_SENSITIVITY.csv", occlusion_rows)
    write_csv(RESEARCH / "FEATURE_GROUP_ABLATION.csv", retrain_rows)
    plot_importance(occlusion_rows + retrain_rows)
    json_write(MECH_OUT / "diagnostic_manifest.json", {
        "schema": "round4070-g.sim5090.mechanism-model-diagnostics.v1",
        "cohort_sha256": sha(OUT / "screening400_cohort_v1.json"),
        "training_manifest_sha256": sha(OUT / "screening/screening400_v1/training_manifest.json"),
        "frozen_models": METHODS, "seeds": list(SEEDS), "test_thresholds": "calibration-only; no test tuning",
        "observation_adapter_sha256": sha(REPO / "scripts/round4070_g/sim5090_observation.py"),
    })
    report = RESEARCH / "GRU_FEATURE_IMPORTANCE.md"
    report.write_text("""# GRU 输入与历史机制审计\n\n"
"本文件只分析冻结 `sim5090_v2` cohort 和模型。输入消融的阈值只在 calibration 配置上确定；测试配置只用于一次评价。\n\n"
"`FEATURE_GROUP_SENSITIVITY.csv` 是冻结 M1 的物理一致遮蔽结果。去掉 tracking error 时令每个 `q_cmd` 与对应实际 `q` 相等，保留两者的同步关系；没有独立置乱命令和反馈。其他遮蔽同时清零数值并撤销相应 validity mask。\n\n"
"`FEATURE_GROUP_ABLATION.csv` 是同一 GRU 架构的输入消融重训，使用 5 个原有初始化；它们是机制诊断模型，不替换 M0-M6 冻结 checkpoint。`TEMPORAL_VS_SUMMARY_FEATURE_RESULTS.csv` 记录 M1、M2、M5 的完整历史、前缀、末时刻和同步降采样结果。时间顺序置乱沿用已登记结果，明确破坏了跨时刻动力学关系。\n\n"
"性能差异只能说明预测依赖关系，不能单独证明物理因果。若末时刻或时间统计量接近完整历史，时序必要性仍未得到支持。\n""", encoding="utf-8")
    print(json.dumps({"history_rows": len(history_rows), "occlusion_rows": len(occlusion_rows),
                      "retraining_rows": len(retrain_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
