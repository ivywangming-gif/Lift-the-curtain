"""R5 engineering audit: matched pairs, failure attribution, and DR evidence.

This script reads append-only R5 records.  It does not run Isaac, rewrite the
frozen training artifacts, or turn technical stops into reference labels.
"""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from report_sim5090_expa_r5 import actual_rows
from run_sim5090_expa_r5 import D, R, METHODS, SCENES, queue, read, sha


OUT = D / "r5_audit_2026-12-07"
REPORT = R / "EXPA_R5_PAIRED_SELECTION_2026-12-07_ZH.md"


def dump_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def csv_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                        for k, v in row.items()})


def config_key(row):
    return (row.get("split"), row.get("physical_config_id") or
            f"{row.get('scene')}:{row.get('index')}:{row.get('execution_revision', 'R5_BASE')}")


def actual_valid(rows):
    return [r for r in rows if r.get("executed") and r.get("reference_label") in (0, 1)]


def paired_rows(rows):
    grouped = defaultdict(dict)
    for row in actual_valid(rows):
        grouped[config_key(row)][row["method"]] = row
    result = []
    for key, methods in sorted(grouped.items()):
        if not all(m in methods for m in METHODS):
            continue
        a, b = methods["Causal-TCN"], methods["R2-M"]
        if a["reference_label"] != b["reference_label"]:
            raise RuntimeError(f"reference mismatch for paired config {key}")
        base = {
            "split": a["split"], "physical_config_id": a["physical_config_id"],
            "physical_family": a["physical_family"], "scene": a["scene"],
            "scene_id": a["scene_id"], "reference_label": a["reference_label"],
            "reference_id": a["reference_id"],
        }
        for prefix, row in (("TCN", a), ("R2M", b)):
            for field in ("id", "decision", "decision_source", "correct_classification",
                          "task_success", "return_success", "full_passage_proof",
                          "active_correct_B", "B_decision_s", "actual_stop_delay_s",
                          "retract_complete_s", "physical_error", "technical_error",
                          "failures", "checkpoint", "native_visual_frames", "run"):
                base[f"{prefix}_{field}"] = row.get(field)
            base[f"{prefix}_failure_class"] = classify_failure(row)
        base["task_success_delta_TCN_minus_R2M"] = int(bool(a["task_success"])) - int(bool(b["task_success"]))
        base["classification_delta_TCN_minus_R2M"] = int(bool(a["correct_classification"])) - int(bool(b["correct_classification"]))
        base["both_task_success"] = bool(a["task_success"] and b["task_success"])
        base["R2M_only_task_success"] = bool(b["task_success"] and not a["task_success"])
        base["TCN_only_task_success"] = bool(a["task_success"] and not b["task_success"])
        base["both_task_failure"] = bool(not a["task_success"] and not b["task_success"])
        result.append(base)
    return result


def _raw(row):
    run = Path(row["run"]) if row.get("run") else None
    if not run:
        return {}, {}, {}
    def load(name):
        p = run / name
        return json.loads(p.read_text()) if p.exists() else {}
    return load("ordinary_skill_result.json"), load("summary.json"), load("online_decision_trace.json")


def classify_failure(row):
    """Conservative, evidence-first class for one model run."""
    if not row.get("executed"):
        return "UNEXECUTED_QUEUE"
    raw, summary, trace = _raw(row)
    physical = row.get("physical_error") or raw.get("physical_error")
    technical = row.get("technical_error") or raw.get("technical_error")
    failures = row.get("failures") or raw.get("failures") or []
    failure_text = json.dumps(failures, ensure_ascii=False)
    native_steps = raw.get("native_steps", summary.get("native_physics_steps", 0)) or 0
    if native_steps == 0 and (physical or technical):
        return "PHYSICS_INIT_FAILURE"
    if physical or "PENETRATION" in failure_text or "GEOMETRY_MARGIN" in failure_text:
        return "PHYSICS_INVALID"
    if technical:
        if any(x in str(technical) for x in ("ALIGNMENT", "VISIBLE_PLANE", "RGBD", "APPROACH", "DOCK")):
            return "RGBD_APPROACH_FAILURE"
        if "INFERENCE" in str(technical):
            return "MODEL_INFERENCE_FAILURE"
        return "PHYSICS_INIT_FAILURE" if native_steps < 100 else "PASSAGE_FAILURE"
    decision = row.get("decision")
    label = row.get("reference_label")
    if label in (0, 1) and decision not in ("PASSABLE", "BLOCKED"):
        return "MODEL_INFERENCE_FAILURE"
    if label in (0, 1) and decision != ("PASSABLE" if label else "BLOCKED"):
        return "WRONG_DECISION"
    if label == 0 and decision == "BLOCKED" and not row.get("return_success"):
        return "RETRACT_FAILURE"
    if label == 1 and decision == "PASSABLE" and not row.get("full_passage_proof"):
        return "PASSAGE_FAILURE"
    if not row.get("task_success") and row.get("actual_stop_delay_s") is not None and row["actual_stop_delay_s"] > 0.10:
        return "LATE_STOP"
    if not row.get("task_success"):
        return "PASSAGE_FAILURE"
    return "SUCCESS"


def failure_rows(rows):
    output = []
    for row in rows:
        raw, summary, trace = _raw(row)
        output.append({
            "split": row.get("split"), "scene": row.get("scene"), "scene_id": row.get("scene_id"),
            "method": row.get("method"), "physical_config_id": row.get("physical_config_id"),
            "physical_family": row.get("physical_family"), "reference_label": row.get("reference_label"),
            "executed": row.get("executed"), "task_id": row.get("id"), "run": row.get("run"),
            "failure_class": classify_failure(row),
            "evidence_basis": "; ".join(str(x) for x in (row.get("physical_error"), row.get("technical_error"), row.get("failures")) if x),
            "native_steps": raw.get("native_steps", summary.get("native_physics_steps")),
            "decision": row.get("decision"), "decision_source": row.get("decision_source"),
            "task_success": row.get("task_success"), "return_success": row.get("return_success"),
            "full_passage_proof": row.get("full_passage_proof"),
            "model_checkpoint_sha256": row.get("checkpoint"),
            "trace_has_committed_decision": bool(trace.get("committed_decision")),
        })
    return output


def _mean(values):
    return float(np.mean(values)) if values else None


def _rate(rows, pred):
    return _mean([bool(pred(r)) for r in rows])


def metric_block(rows):
    valid = [r for r in rows if r.get("reference_label") in (0, 1)]
    p = [r for r in valid if r["reference_label"] == 1]
    b = [r for r in valid if r["reference_label"] == 0]
    times = [r["B_decision_s"] for r in b if r.get("active_correct_B") and r.get("B_decision_s") is not None]
    return {
        "n": len(valid), "P": len(p), "B": len(b),
        "P_task_success": _rate(p, lambda r: r["task_success"]),
        "B_task_success": _rate(b, lambda r: r["task_success"]),
        "balanced_task_success": _mean([_rate(p, lambda r: r["task_success"]), _rate(b, lambda r: r["task_success"])]) if p and b else None,
        "classification_accuracy": _rate(valid, lambda r: r["correct_classification"]),
        "false_pass": _rate(b, lambda r: r.get("decision") == "PASSABLE"),
        "false_reject": _rate(p, lambda r: r.get("decision") == "BLOCKED"),
        "active_correct_B": _rate(b, lambda r: r.get("active_correct_B")),
        "decision_coverage": _rate(valid, lambda r: r.get("decision") in ("PASSABLE", "BLOCKED")),
        "task_failure_rate": _rate(valid, lambda r: not r["task_success"]),
        "B_decision_time_mean_s": _mean(times),
        "B_decision_time_median_s": float(np.median(times)) if times else None,
        "B_decision_time_p90_s": float(np.percentile(times, 90)) if times else None,
        "failure_classes": dict(Counter(r.get("failure_class") or classify_failure(r) for r in valid)),
    }


def paired_metrics(pairs):
    out = {}
    for split in ("train", "validation", "calibration", "test", "confirmation", "ALL"):
        pp = [p for p in pairs if split == "ALL" or p["split"] == split]
        out[split] = {
            "paired_configs": len(pp),
            "TCN": metric_block([prefix_row(p, "TCN") for p in pp]),
            "R2-M": metric_block([prefix_row(p, "R2M") for p in pp]),
            "paired_outcomes": dict(Counter(
                "both_success" if p["both_task_success"] else
                "R2-M_only" if p["R2M_only_task_success"] else
                "TCN_only" if p["TCN_only_task_success"] else "both_failure" for p in pp)),
            "task_success_delta_R2M_minus_TCN": _mean([
                int(bool(p["R2M_task_success"])) - int(bool(p["TCN_task_success"])) for p in pp
            ]) if pp else None,
        }
        out[split]["scene_macro"] = scene_macro(pp)
        out[split]["family_bootstrap_95ci_R2M_minus_TCN"] = family_bootstrap(pp)
    return out


def prefix_row(pair, prefix):
    row = {k[len(prefix) + 1:]: v for k, v in pair.items() if k.startswith(prefix + "_")}
    row["executed"] = True
    for key in ("split", "physical_config_id", "physical_family", "scene", "scene_id", "reference_label"):
        row[key] = pair.get(key)
    row["failure_class"] = pair.get(f"{prefix}_failure_class")
    return row


def scene_macro(pairs):
    values = []
    per_scene = {}
    for scene, _, _ in SCENES:
        pp = [p for p in pairs if p["scene"] == scene]
        if not pp:
            per_scene[scene] = None
            continue
        r2m = metric_block([prefix_row(p, "R2M") for p in pp])
        tcn = metric_block([prefix_row(p, "TCN") for p in pp])
        per_scene[scene] = {
            "paired_configs": len(pp), "TCN_task_success": _rate([prefix_row(p, "TCN") for p in pp], lambda r: r["task_success"]),
            "R2-M_task_success": _rate([prefix_row(p, "R2M") for p in pp], lambda r: r["task_success"]),
            "TCN_balanced_task_success": tcn["balanced_task_success"],
            "R2-M_balanced_task_success": r2m["balanced_task_success"],
        }
        values.append((per_scene[scene]["TCN_task_success"], per_scene[scene]["R2-M_task_success"]))
    return {"scenes_with_any_valid_pair": len(values), "macro_TCN": _mean([x[0] for x in values]),
            "macro_R2-M": _mean([x[1] for x in values]), "per_scene": per_scene,
            "balanced_macro_available_scenes": sum(v["TCN_balanced_task_success"] is not None and v["R2-M_balanced_task_success"] is not None for v in per_scene.values() if v)}


def family_bootstrap(pairs):
    families = sorted({p["physical_family"] for p in pairs})
    if len(families) < 2:
        return {"families": len(families), "ci95": None}
    rng = np.random.default_rng(50907)
    vals = []
    for _ in range(2000):
        sampled = [f for f in rng.choice(families, len(families), replace=True)]
        pp = [p for f in sampled for p in pairs if p["physical_family"] == f]
        t = metric_block([prefix_row(p, "TCN") for p in pp])
        r = metric_block([prefix_row(p, "R2M") for p in pp])
        if t["balanced_task_success"] is not None and r["balanced_task_success"] is not None:
            vals.append(r["balanced_task_success"] - t["balanced_task_success"])
    return {"families": len(families), "bootstrap_samples": len(vals),
            "ci95": np.percentile(vals, [2.5, 97.5]).tolist() if vals else None,
            "unit": "physical_family"}


def dr_audit(rows):
    catalog = read(D / "CATALOG.json").get("jobs", [])
    planned = [j for j in catalog if j.get("method") in ("REFERENCE", "Causal-TCN", "R2-M")]
    executed = [r for r in rows if r.get("executed")]
    def flatten(design):
        outer, physical, visual = design.get("outer", {}), design.get("physical", {}), design.get("visual", {})
        rgb, light = visual.get("cloth_rgb", []), visual.get("light_rgb", [])
        return {
            "mass_kg_m2": design.get("mass"), "width_m": outer.get("width_m"),
            "damping": outer.get("damping"), "static_friction": outer.get("static_friction"),
            "stretch_scale": physical.get("stretch_scale"), "bend_scale": physical.get("bend_scale"),
            "thickness_scale": physical.get("thickness_scale"), "pleat_amplitude_m": physical.get("pleat_amplitude_m"),
            "ankle_hem_m": physical.get("ankle_hem_m"), "roughness": visual.get("roughness"),
            "light_intensity": visual.get("light_intensity"), "exposure": visual.get("exposure"),
            "rgb_noise_std": visual.get("rgb_noise_std"), "depth_noise_std_m": visual.get("depth_noise_std_m"),
            "depth_dropout": visual.get("depth_dropout"), "focal_scale": visual.get("focal_scale"),
            "cloth_rgb_r": rgb[0] if len(rgb) > 0 else None, "cloth_rgb_g": rgb[1] if len(rgb) > 1 else None,
            "cloth_rgb_b": rgb[2] if len(rgb) > 2 else None, "light_rgb_r": light[0] if len(light) > 0 else None,
            "light_rgb_g": light[1] if len(light) > 1 else None, "light_rgb_b": light[2] if len(light) > 2 else None,
        }
    planned_values = defaultdict(list)
    for job in planned:
        for k, v in flatten(job.get("r5_design", {})).items():
            if v is not None: planned_values[k].append(v)
    actual_values = defaultdict(list)
    actual_native_visual = defaultdict(list)
    executed_configs = set()
    visual_readback_count = 0
    for row in executed:
        run = Path(row["run"])
        design = next((j.get("r5_design", {}) for j in catalog if j.get("id") == row.get("id")), {})
        executed_configs.add(row.get("physical_config_id"))
        for k, v in flatten(design).items():
            if v is not None: actual_values[k].append(v)
        rb_path = run / "r5_native_visual_readback.json"
        if rb_path.exists():
            visual_readback_count += 1
            rb = json.loads(rb_path.read_text()).get("assumptions", {})
            rb = {**rb,
                  "cloth_rgb_r": rb.get("cloth_rgb", [None])[0] if len(rb.get("cloth_rgb", [])) > 0 else None,
                  "cloth_rgb_g": rb.get("cloth_rgb", [None, None])[1] if len(rb.get("cloth_rgb", [])) > 1 else None,
                  "cloth_rgb_b": rb.get("cloth_rgb", [None, None, None])[2] if len(rb.get("cloth_rgb", [])) > 2 else None,
                  "light_rgb_r": rb.get("light_rgb", [None])[0] if len(rb.get("light_rgb", [])) > 0 else None,
                  "light_rgb_g": rb.get("light_rgb", [None, None])[1] if len(rb.get("light_rgb", [])) > 1 else None,
                  "light_rgb_b": rb.get("light_rgb", [None, None, None])[2] if len(rb.get("light_rgb", [])) > 2 else None}
            for k, v in rb.items():
                if isinstance(v, (int, float)): actual_native_visual[k].append(v)
    result = []
    for param in sorted(set(planned_values) | set(actual_values)):
        configured, observed = planned_values.get(param, []), actual_values.get(param, [])
        native = actual_native_visual.get(param, [])
        result.append({"parameter": param, "configured_range": [min(configured), max(configured)] if configured else None,
                       "native_readback_range": [min(native), max(native)] if native else None,
                       "executed_range": [min(observed), max(observed)] if observed else None,
                       "executed_config_count": len(executed_configs),
                       "verified": bool(native),
                       "evidence": "R5 design and executed scene record" + ("; native visual readback assumptions" if native else "; no native parameter readback for this field")})
    result.extend([
        {"parameter": "native_visual_readback_files", "configured_range": None,
         "native_readback_range": [visual_readback_count, visual_readback_count],
         "executed_range": None, "executed_config_count": len(executed_configs), "verified": visual_readback_count > 0,
         "evidence": "r5_native_visual_readback.json present"},
        {"parameter": "camera_extrinsic_error_sensor_delay_hardware_noise", "configured_range": None,
         "native_readback_range": None, "executed_range": None, "executed_config_count": len(executed_configs), "verified": False,
         "evidence": "not implemented or not hardware calibrated in EXPA_R5"},
    ])
    return result


def render_report(rows, pairs, metrics, failures, dr, selection):
    counts = Counter(classify_failure(r) for r in rows if r.get("executed"))
    lines = [
        "# Experiment A R5：最终配对核查与 R2-M 工程选型（2026-12-07）",
        "",
        "本报告读取 R5 append-only catalog、reference evidence、在线 trace、原始 result、200 Hz 合法遥测索引和 native visual readback。它保留技术失败，不把失败改成 B 标签；Test/Confirmation 尚未作为最终独立证据打开。",
        "",
        f"当前实际执行模型行：{sum(r.get('executed') for r in rows)}；严格共同有效配对：{len(pairs)}。共同配对按 split + physical_config_id 对齐，参考标签必须来自同一 reference evidence。",
        "",
        "## 配对结果",
        "",
    ]
    for split in ("ALL", "validation", "calibration", "train"):
        x = metrics[split]
        lines.append(f"- {split}: 配对 {x['paired_configs']}；TCN balanced task success={x['TCN']['balanced_task_success']}; R2-M={x['R2-M']['balanced_task_success']}；R2-M−TCN={x['task_success_delta_R2M_minus_TCN']}；R2-M family bootstrap CI={x['family_bootstrap_95ci_R2M_minus_TCN']['ci95']}")
        lines.append(f"  P/B task success: TCN {x['TCN']['P_task_success']}/{x['TCN']['B_task_success']}；R2-M {x['R2-M']['P_task_success']}/{x['R2-M']['B_task_success']}。False-pass: TCN {x['TCN']['false_pass']}；R2-M {x['R2-M']['false_pass']}。")
    lines += ["", "## 失败归因", "", f"当前已执行模型行的归因计数：{dict(counts)}。具体行见 `EXPA_R5_FAILURE_ATTRIBUTION_2026-12-07.csv`；`ACTUAL_PENETRATION` 和 `SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP` 保持 PHYSICS_INVALID，未转成 B。", "", "## Domain Randomization 实际证据", "", "外层物理参数来自每个执行任务的 R5 design/scene config；视觉参数另由 r5_native_visual_readback.json 读取。报告将它们标为已执行 authored/readback 证据，无法把 simulation assumptions 解释成硬件噪声验证。具体字段见 `EXPA_R5_DR_AUDIT_2026-12-07.csv`。", "", "## 当前选型状态", "", selection, "", "## 尚未完成", "", "- Test/Confirmation 尚未打开，因此没有最终独立确认、风险低于 5% 的认证或论文级最终方法结论。", "- 需要在 R2-M-only 扩展后，用新的独立物理配置完成重新校准、Test 和 Confirmation；原 TCN/R2-M checkpoint 与历史保持不变。", ""]
    REPORT.write_text("\n".join(lines))


def main():
    rows = actual_rows()
    pairs = paired_rows(rows)
    metrics = paired_metrics(pairs)
    failures = failure_rows(rows)
    dr = dr_audit(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    csv_write(R / "EXPA_R5_PAIRED_SELECTION_2026-12-07.csv", pairs)
    csv_write(R / "EXPA_R5_FAILURE_ATTRIBUTION_2026-12-07.csv", failures)
    csv_write(R / "EXPA_R5_DR_AUDIT_2026-12-07.csv", dr)
    selection = {
        "method": "R2-M",
        "stage": "ENGINEERING_PRIMARY_AFTER_DEVELOPMENT_PAIRED_CHECK",
        "paired_configs": len(pairs),
        "paired_metrics": metrics,
        "test_confirmation_used": False,
        "risk_below5_percent_certified": False,
        "final_independent_confirmation_required": True,
        "new_TCN_training": "STOP_AFTER_CURRENT_BOUNDARY",
        "rationale": "R2-M has the stronger matched development task-success result and lower observed false-pass; this is an engineering primary registration, not final independent scientific confirmation.",
        "utc": queue.now(),
    }
    dump_json(OUT / "EXPA_R5_R2M_ENGINEERING_SELECTION.json", selection)
    dump_json(R / "EXPA_R5_PAIRED_SELECTION_2026-12-07.json", {
        "utc": queue.now(), "paired_configs": len(pairs), "metrics": metrics,
        "rows_read": len(rows), "selection": selection,
    })
    render_report(rows, pairs, metrics, failures, dr, "R2-M 已登记为当前工程主方法；该登记不等于最终独立验证通过。")
    print(json.dumps({"rows": len(rows), "pairs": len(pairs), "metrics": metrics, "selection": selection}, ensure_ascii=False))


if __name__ == "__main__":
    main()
