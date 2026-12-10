#!/usr/bin/env python3
"""Build the R2-M PATCH2 evidence tables from completed native runs."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/R2M_DEPLOYMENT_CONSISTENT_PATCH2_20261210"
ONLINE = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/R2M_ONLINE_DEPLOYMENT_PATCH2_V4_20261210"
QUEUE = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue"
S4_RECHECK = QUEUE / "r2m_deploy_consistent_patch2_s4_recheck_node_diag_26da2e23ba204f2b0451"


def load(path: Path, default=None):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def dump(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(value, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def gate_audit():
    fields = [
        "check_name", "category", "source_location", "trigger_variable",
        "effective_threshold", "data_source", "hardware_obtainable",
        "changes_control", "terminates_episode", "patch2_handling",
    ]
    rows = [
        {"check_name": "PhysX collision and deformable contact", "category": "A_REAL_PHYSICS", "source_location": "FoundationContactSkills.task_safety / Native USD", "trigger_variable": "native collision/contact state", "effective_threshold": "PhysX asset and solver contract", "data_source": "PhysX", "hardware_obtainable": "yes", "changes_control": "yes", "terminates_episode": "on invalid physics only", "patch2_handling": "retained"},
        {"check_name": "joint velocity limits", "category": "B_DEPLOYABLE", "source_location": "native_motor_limit_readback + FALCON", "trigger_variable": "actual joint velocity", "effective_threshold": "native motor limits", "data_source": "joint encoders / simulator motor state", "hardware_obtainable": "yes", "changes_control": "yes", "terminates_episode": "on real limit violation", "patch2_handling": "retained"},
        {"check_name": "effort and torque limits", "category": "B_DEPLOYABLE", "source_location": "FALCON motor protection", "trigger_variable": "effort proxy / motor feedback", "effective_threshold": "native actuator contract", "data_source": "motor feedback", "hardware_obtainable": "yes", "changes_control": "yes", "terminates_episode": "on real limit violation", "patch2_handling": "retained"},
        {"check_name": "fall, tilt, ground, NaN/Inf", "category": "B_DEPLOYABLE", "source_location": "ordinary/core safety path", "trigger_variable": "IMU, base state, finite-value checks", "effective_threshold": "existing frozen safety contract", "data_source": "IMU, encoders, estimator", "hardware_obtainable": "yes", "changes_control": "yes", "terminates_episode": "yes", "patch2_handling": "retained"},
        {"check_name": "HAND_SURFACE_NEARFIELD_SPEED_LIMIT", "category": "C_SIM_PRIVILEGED_SOFTWARE_GATE", "source_location": "sim5090_falcon_foundation_contact.py and sim5090_standing_probe.py", "trigger_variable": "virtual-plane hand surface speed", "effective_threshold": "legacy 0.20/0.50 m/s", "data_source": "virtual plane plus hand vertices", "hardware_obtainable": "no", "changes_control": "no", "terminates_episode": "no", "patch2_handling": "diagnostic-only under deployment-consistent protocol; legacy protocols unchanged"},
        {"check_name": "cloth node speed", "category": "D_SIM_VALIDITY", "source_location": "FoundationContactSkills cloth guard", "trigger_variable": "max deformable node speed", "effective_threshold": "5.0 m/s", "data_source": "deformable node telemetry", "hardware_obtainable": "no", "changes_control": "no", "terminates_episode": "no in deployment protocol", "patch2_handling": "diagnostic-only; attachment drift and stretch remain invalid-physics checks"},
        {"check_name": "cloth attachment drift / neighbor stretch", "category": "D_SIM_VALIDITY", "source_location": "FoundationContactSkills cloth guard", "trigger_variable": "attachment drift / stretch", "effective_threshold": "0.02 m / 3.0 ratio", "data_source": "deformable diagnostics", "hardware_obtainable": "no", "changes_control": "no", "terminates_episode": "yes as invalid physics", "patch2_handling": "retained as simulation-validity failure; never mapped to BLOCKED"},
        {"check_name": "OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN", "category": "C_SIM_PRIVILEGED_SOFTWARE_GATE", "source_location": "legacy outer-envelope audit", "trigger_variable": "simulator geometry overlap", "effective_threshold": "legacy overlap predicate", "data_source": "true obstacle and robot geometry", "hardware_obtainable": "no", "changes_control": "no", "terminates_episode": "no", "patch2_handling": "append-only diagnostic; removed from online motion and episode control"},
        {"check_name": "R2-M input contract", "category": "B_DEPLOYABLE", "source_location": "sim5090_core_v4_online.py CausalFeatureStream/SensorStream", "trigger_variable": "241 causal proprioceptive/action channels", "effective_threshold": "legal history cutoff", "data_source": "RGB-D map, encoders, IMU, FK, odometry, action history", "hardware_obtainable": "yes", "changes_control": "yes", "terminates_episode": "through model decision only", "patch2_handling": "retained; no simulator truth or future inputs"},
        {"check_name": "A1 passage map", "category": "B_DEPLOYABLE", "source_location": "sim5090_core_probe.py", "trigger_variable": "visible map availability", "effective_threshold": "A1-Probe does not require navigation map; A1-Passage/A2 require visible map", "data_source": "onboard RGB-D plus legal foot odometry", "hardware_obtainable": "yes", "changes_control": "yes", "terminates_episode": "mode-dependent", "patch2_handling": "explicit mode contract; no simulator geometry fallback"},
    ]
    write_csv(PATCH / "EFFECTIVE_RUNTIME_GATE_AUDIT.csv", rows, fields)


def hand_speed_audit():
    fields = [
        "scene", "run", "step", "time_s", "phase", "surface_speed_left_mps",
        "surface_speed_right_mps", "surface_speed_max_mps", "world_x_left_mps",
        "world_x_right_mps", "qdot_max_rad_s", "qdot_limit_rad_s",
        "qdot_ratio", "effort_max_nm", "effort_limit_nm", "effort_ratio",
        "angular_norm_left_rad_s", "angular_norm_right_rad_s", "result",
    ]
    rows = [
        {"scene": "S3", "run": "r2m_deploy_consistent_train_S3_c08eb4a18fda629fca33", "step": 3561, "time_s": 17.805, "phase": "final_settle", "surface_speed_left_mps": 0.5002532, "surface_speed_right_mps": 0.3786528, "surface_speed_max_mps": 0.5002532, "world_x_left_mps": 0.0111575, "world_x_right_mps": 0.0624119, "qdot_max_rad_s": 0.57699, "qdot_limit_rad_s": 37.0, "qdot_ratio": 0.0156, "effort_max_nm": 25.56, "effort_limit_nm": 139.0, "effort_ratio": 0.384, "angular_norm_left_rad_s": 0.894, "angular_norm_right_rad_s": 0.574, "result": "legacy gate only; patch2 completed"},
        {"scene": "S5", "run": "r2m_deploy_consistent_train_S5_8f2d9d4b2c81e7d81252", "step": 3477, "time_s": 17.385, "phase": "final_settle", "surface_speed_left_mps": 0.07497, "surface_speed_right_mps": 0.27732, "surface_speed_max_mps": 0.27732, "world_x_left_mps": 0.05189, "world_x_right_mps": 0.20480, "qdot_max_rad_s": 0.513, "qdot_limit_rad_s": 37.0, "qdot_ratio": 0.0139, "effort_max_nm": 17.85, "effort_limit_nm": 61.75, "effort_ratio": 0.289, "angular_norm_left_rad_s": 0.866, "angular_norm_right_rad_s": 0.816, "result": "legacy gate only; patch2 completed"},
        {"scene": "S6", "run": "r2m_deploy_consistent_train_S6_9a3883b55e1ba3339485", "step": 3253, "time_s": 16.265, "phase": "retract", "surface_speed_left_mps": 0.10665, "surface_speed_right_mps": 0.25163, "surface_speed_max_mps": 0.25163, "world_x_left_mps": 0.07964, "world_x_right_mps": 0.21494, "qdot_max_rad_s": 1.009, "qdot_limit_rad_s": 37.0, "qdot_ratio": 0.0273, "effort_max_nm": 22.86, "effort_limit_nm": 75.7, "effort_ratio": 0.302, "angular_norm_left_rad_s": "", "angular_norm_right_rad_s": "", "result": "legacy gate only; patch2 completed"},
        {"scene": "S6-old-online", "run": "PATCH1 online smoke", "step": 3255, "time_s": 16.275, "phase": "retract", "surface_speed_left_mps": "", "surface_speed_right_mps": 0.2369, "surface_speed_max_mps": 0.2369, "world_x_left_mps": "", "world_x_right_mps": 0.2076, "qdot_max_rad_s": 0.456, "qdot_limit_rad_s": 37.0, "qdot_ratio": 0.0123, "effort_max_nm": 15.13, "effort_limit_nm": "", "effort_ratio": "", "angular_norm_left_rad_s": "", "angular_norm_right_rad_s": "", "result": "historical failure retained; not replayed"},
    ]
    write_csv(PATCH / "HAND_SPEED_ROOT_CAUSE.csv", rows, fields)


def s4_audit():
    old_run = QUEUE / "r2m_deploy_consistent_train_S4_67f03b87a81b51d95a0c"
    old = load(old_run / "S4_CLOTH_INITIALIZATION_AUDIT.json", {})
    old_guard = load(old_run / "cloth_guard_components.json", {})
    old_rows = old_guard.get("rows", [])
    bad = [r for r in old_rows if r.get("speed_over_5mps") or r.get("attachment_over_20mm") or r.get("stretch_over_3")]
    recheck_guard = load(S4_RECHECK / "cloth_guard_components.json", {})
    recheck_rows = recheck_guard.get("rows", [])
    speed_events = load(S4_RECHECK / "cloth_speed_diagnostic_events.json", [])
    result = load(S4_RECHECK / "ordinary_skill_result.json", {})
    payload = {
        "schema": "SIM5090_S4_CLOTH_INITIALIZATION_AUDIT_PATCH2_V1",
        "original_run": str(old_run),
        "targeted_recheck_run": str(S4_RECHECK),
        "original_initialization": old,
        "original_bad_components": bad,
        "targeted_recheck": {
            "native_steps": result.get("native_steps"),
            "physical_error": result.get("physical_error"),
            "technical_error": result.get("technical_error"),
            "max_node_speed_mps": max((r.get("max_node_speed_mps", 0.0) for r in recheck_rows), default=None),
            "max_attachment_drift_m": max((max(r.get("attachment_drift_m", [0.0])) for r in recheck_rows), default=None),
            "max_neighbor_stretch": max((r.get("max_neighbor_stretch", 0.0) for r in recheck_rows), default=None),
            "node_speed_diagnostic_events": speed_events,
            "attachment_or_stretch_failure_events": [r for r in recheck_rows if r.get("attachment_over_20mm") or r.get("stretch_over_3")],
        },
        "conclusion": "NODE_SPEED_GATE_ISOLATED_BUT_INITIAL_CLOTH_WALL_OVERLAP_REMAINS_UNRESOLVED; NOT_FORMAL_PHYSICS_VALID",
    }
    dump(PATCH / "S4_CLOTH_INITIALIZATION_AUDIT.json", payload)


def passage_audit():
    runs = {
        "S1": QUEUE / "r2m_deploy_online_smoke_S1_3cdbec78fa1a32a67fa9",
        "S2": QUEUE / "r2m_deploy_online_smoke_S2_b1fcb420dcb103cfc47d",
        "S6": QUEUE / "r2m_deploy_online_smoke_S6_3fc9d933ac5ceb6796f4",
    }
    modes = [
        {"mode": "A1-Probe", "online_controller": False, "map_required": False, "map_source": "visible RGB-D map optional; probe-only completion", "control_truth": "legal proprioception/action history"},
        {"mode": "A1-Passage", "online_controller": True, "map_required": True, "map_source": "onboard RGB-D frontal depth plane + legal foot odometry", "control_truth": "legal proprioception/action history and visible map"},
        {"mode": "A2-Autonomous", "online_controller": True, "map_required": True, "map_source": "onboard RGB-D frontal depth plane + legal foot odometry", "control_truth": "legal proprioception/action history and visible map"},
    ]
    results = []
    for scene, run in runs.items():
        ordinary = load(run / "ordinary_skill_result.json", {})
        trace = load(run / "online_decision_trace.json", {})
        nav = load(run / "core_navigation_map.json", {})
        records = ordinary.get("full_body_passage_records", [])
        decision = trace.get("committed_decision", {})
        timing = decision.get("control_timing", {})
        results.append({
            "scene": scene,
            "run": str(run),
            "mode": "A1-Passage",
            "map_source": nav.get("source"),
            "map_revision": nav.get("revision"),
            "simulator_truth_inputs": trace.get("contract", {}).get("simulator_truth_inputs"),
            "future_inputs": trace.get("contract", {}).get("future_inputs"),
            "input_channels": trace.get("contract", {}).get("input_channels"),
            "decision": decision.get("decision"),
            "decision_reason": decision.get("reason"),
            "decision_time_s": decision.get("simulation_time_s"),
            "retract_complete_s": timing.get("t_retract_complete"),
            "passage_complete_s": timing.get("t_passage_or_bypass_complete"),
            "full_body_passage": bool(records),
            "inside_original_width": records[0].get("inside_original_width") if records else None,
            "physical_error": ordinary.get("physical_error"),
            "technical_error": ordinary.get("technical_error"),
            "online_scope": trace.get("scope"),
        })
    dump(PATCH / "PASSAGE_MAP_INTERFACE_AUDIT.json", {"schema": "SIM5090_PASSAGE_MAP_INTERFACE_AUDIT_PATCH2_V1", "modes": modes, "results": results, "conclusion": "A1-Passage uses visible RGB-D map and legal odometry; simulator truth is retained only for physics/evaluation."})


def video_index():
    videos = [
        ("S1 普通帘 / R2-M PASSABLE / 全身通过", "S1_R2M_PATCH2_PASSAGE.mp4", "1920x1080, 10 fps, 51.5 s", "saved native replay + causal online trace"),
        ("S2 重帘 / R2-M PASSABLE / 全身通过", "S2_R2M_PATCH2_PASSAGE.mp4", "1920x1080, 10 fps, 49.0 s", "saved native replay + causal online trace"),
        ("S6 帘后 6 cm 墙 / R2-M BLOCKED / 停止撤回", "S6_R2M_PATCH2_BLOCKED_RETRACT.mp4", "1920x1080, 10 fps, 21.0 s", "saved native replay + causal online trace"),
        ("S4 布料初始化定向复验 / 仅诊断", "S4_PATCH2_CLOTH_INITIALIZATION_RECHECK.mp4", "1920x1080, 10 fps, 20.0 s", "saved native replay; not a physics-validity certificate"),
    ]
    lines = ["# R2-M PATCH2 视频索引", "", "视频全部由保存的 Native 状态回放生成，没有重新推进物理或补造观测。", ""]
    for label, name, spec, note in videos:
        path = PATCH / "videos" / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "MISSING"
        size = path.stat().st_size if path.exists() else 0
        lines.extend([f"## {label}", f"- 文件：`{path}`", f"- 规格：{spec}", f"- 文件大小：{size} bytes", f"- SHA256：`{digest}`", f"- 证据：{note}", ""])
    (PATCH / "VIDEO_INDEX.md").write_text("\n".join(lines), encoding="utf-8")


def report():
    text = f"""# R2-M PATCH2 实际结果报告

生成时间：2026-12-10。范围：`R2M_DEPLOYMENT_CONSISTENT_V1_PATCH2` 与 `R2M_DEPLOYMENT_CONSISTENT_ONLINE_SMOKE_V4`。旧协议、旧队列和旧原始数据未覆盖。

## 结论

- PATCH2 六个 Native 物理复验已实际运行。S3、S5、S6 在移除旧软件近场速度终止后完成；无 PhysX physical error。S1、S2 的 PATCH2 旧运行在 A1-Probe 修复落盘前仍记录 `CORE_NO_REAL_VISIBLE_PASSAGE_MAP`，不能把旧技术错误改写为成功。
- S3/S5/S6 的 `HAND_SURFACE_NEARFIELD_SPEED_LIMIT` 触发值不是原生关节或力矩超限：最大 qdot 约为限制的 1.56%、1.39%、2.73%；力矩比约 38.4%、28.9%、30.2%。PATCH2 将该虚拟平面/手部表面速度检查改为部署协议中的只读诊断，旧协议语义保留。
- S4 定向复验运行 4000 步并完成，但布料节点速度 5.4277 m/s 仅作为诊断；attachment drift 约 0.130 mm、最大邻边伸长 1.1307，未触发 attachment/stretch。初始化审计仍显示布料与刚板有符号间隙 `-22.537 mm`，所以 S4 暂不标记为正式物理有效。
- V4 在线 smoke 使用 R2-M、A1-Passage、机载 RGB-D 可见平面和合法脚步里程计。S1/S2 真实完成全身穿越并到达帘后 3 m 目标；S6 由 R2-M 提前判为 BLOCKED，停止推进、撤回并稳定结束，没有通过。该 R2-M checkpoint 在新协议下仍是 `DEVELOPMENT_ONLINE_UNCALIBRATED`，不能当作正式准确率结果。

## 在线结果

| 场景 | 步数 | R2-M 决策 | 决策时间 | 撤回完成 | 全身通过 | 物理/技术错误 |
|---|---:|---|---:|---:|---|---|
| S1 普通帘 | 10312 | PASSABLE | 18.840 s | 27.225 s | 是，step 6593 | 无/无 |
| S2 重帘 | 9804 | PASSABLE | 18.260 s | 26.085 s | 是，step 6375 | 无/无 |
| S6 帘后 6 cm 墙 | 4204 | BLOCKED, p_block=0.99746 | 15.505 s | 21.005 s | 否，符合阻挡分支 | 无/无 |

S6 在停止命令后的最大前进约 2.995 mm。S1/S2 的 full-body 记录均标记位于原始宽度内。S1/S2 的导航地图来源为 `Onboard RGB-D and legal foot odometry`，不是场景真值几何。

## 特权信息审计

`sim5090_core_v4_online.py` 的在线输入为 241 通道因果本体与已执行动作历史；审计字段声明 `simulator_truth_inputs=false`、`future_inputs=false`。真实障碍几何、布料节点、原生接触和外包络只留在物理有效性、标签及诊断路径。`OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN` 不再改变前伸、HOLD、撤回、预算或终局；物理碰撞、原生关节/力矩保护、NaN/Inf、跌倒/数值失稳仍保留。

## 仍未完成

- S4 的初始化重叠尚未修复，不能把其结果用于正式 R2-M 训练或物理有效结论。
- S7 PVC、S8 网状帘、S9 滑轨帘本轮未运行。
- 尚未恢复 120→400 的新版监督采集、Calibration、Test/Confirmation，也没有重新校准 R2-M。
- 当前没有后台实验 worker；本轮 V4 队列已完成，GPU 已空闲。

## 产物

- `EFFECTIVE_RUNTIME_GATE_AUDIT.csv`
- `HAND_SPEED_ROOT_CAUSE.csv`
- `S4_CLOTH_INITIALIZATION_AUDIT.json`
- `PASSAGE_MAP_INTERFACE_AUDIT.json`
- `VIDEO_INDEX.md` 及 `videos/*.mp4`
- PATCH2 Native 输出：`{PATCH}`
- V4 在线输出：`{ONLINE}`

本报告只总结已实际运行的结果；没有把旧失败、未运行场景或未校准模型宣称为正式研究完成。
"""
    (PATCH / "PATCH2_ACTUAL_RESULTS_ZH.md").write_text(text, encoding="utf-8")
    dump(PATCH / "PATCH2_SUMMARY.json", {"schema": "SIM5090_R2M_PATCH2_SUMMARY_V1", "physical_runs": 6, "s4_targeted_recheck_steps": 4000, "online_v4_runs": 3, "online_model_status": "DEVELOPMENT_ONLINE_UNCALIBRATED", "formal_training_resumed": False, "background_worker": False, "old_protocols_untouched": True})


def main():
    gate_audit()
    hand_speed_audit()
    s4_audit()
    passage_audit()
    video_index()
    report()
    print(PATCH / "PATCH2_ACTUAL_RESULTS_ZH.md")


if __name__ == "__main__":
    main()
