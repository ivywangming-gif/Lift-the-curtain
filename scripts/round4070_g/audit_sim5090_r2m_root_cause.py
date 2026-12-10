"""Create append-only evidence for the R2-M docking/protection diagnosis.

This reads completed runs only. It never changes labels, manifests, checkpoints,
or the old R2-M repair queue.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue"
OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/R2M_ROOT_CAUSE_REPAIR_20261210"

RUNS = {
    "LEGACY_PROPRIO_BASE": "r2m_quality_v2_train_S1_reference_909b4c992554d15d7c44",
    "A1_REVALIDATED_S1": "r2m_a1_controlled_train_S1_ad728fd144ebbfcefc58",
    "A1_REVALIDATED_S6": "r2m_a1_controlled_train_S6_2dca0ccd8767bb1907b0",
    "A2_RGBD_DOCK_02_STANCE": "r2m_quality_v2_train_S1_reference_b9619d27632772a6a19e",
    "A2_RGBD_DOCK_04_STANCE": "r2m_quality_v2_train_S1_reference_a0a8a87d53b97e209fd9",
    "A2_RGBD_DOCK_04_S6_WALL": "r2m_quality_v2_train_S6_reference_d9b49ef904224691a5b0",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open() as f:
        return json.load(f)


def compact_protocol(run: Path):
    cfg = read_json(run / "run_config.json", {})
    protocol = read_json(Path(cfg.get("standing_protocol", "")), {})
    return {
        "mode": cfg.get("mode"),
        "cloth_stand_off_m": cfg.get("cloth_stand_off_m"),
        "controlled_initialization": cfg.get("controlled_initialization"),
        "protocol_revision": protocol.get("core_protocol_data_version"),
        "core_dock_stand_off_m": protocol.get("core_dock_stand_off_m"),
        "docking_offset_m": protocol.get("docking_offset_m"),
        "visible_start_extra_m": protocol.get("visible_start_extra_m"),
        "core_rgbd_approach": protocol.get("core_rgbd_approach"),
        "standing_retreat_response_revision": protocol.get("standing_retreat_response_revision"),
        "reference_response_revision": protocol.get("expa_reference_response_revision"),
    }


def first_failure(run: Path):
    data = read_json(run / "control_failure_events.json", [])
    events = data.get("events", data) if isinstance(data, dict) else data
    if not events:
        return {}
    return events[0]


def command_stats(run: Path):
    data = read_json(run / "ordinary_commands.json", {})
    rows = data.get("rows", [])
    extend = [r for r in rows if r.get("phase") == "extend"]
    return {
        "command_rows": len(rows),
        "extend_rows": len(extend),
        "extend_alpha_max": max((max(r.get("alpha", [0.0])) for r in extend), default=None),
        "extend_motion_clock_max_s": max((float(r.get("motion_clock_s", 0.0)) for r in extend), default=None),
        "extend_governor_min": min((float(r.get("governor_scale", 1.0)) for r in extend), default=None),
        "extend_governor_mean": float(np.mean([r.get("governor_scale", 1.0) for r in extend])) if extend else None,
        "extend_body_command_max_mps": max((float(np.linalg.norm(r.get("body_command", [0, 0, 0])[:2])) for r in extend), default=None),
    }


def trace_stats(run: Path):
    with np.load(run / "standing_trace.npz", allow_pickle=False) as z:
        t = np.asarray(z["time_s"])
        tip = np.asarray(z["tip"])
        ref = np.asarray(z["reference_local"])
        root = np.asarray(z["root"])
        hv = np.asarray(z["hand_link_velocity"])
        phase = np.asarray(z["phase"]).astype(str)
        active = np.isin(phase, ["extend", "hold", "retract", "final_settle"])
        extend = phase == "extend"
        return {
            "trace_steps": int(len(t)),
            "trace_duration_s": float(t[-1]) if len(t) else None,
            "active_depth_m": (np.max(tip[active, :, 0], axis=0) - np.mean(tip[active, :, 0], axis=0)).tolist() if active.any() else None,
            "tip_x_start_m": np.mean(tip[extend[: len(tip)]][:1, :, 0], axis=0).tolist() if extend.any() else None,
            "tip_x_end_extend_m": tip[extend, :, 0][-1].tolist() if extend.any() else None,
            "root_xyz_range_m": np.ptp(root[active, :3], axis=0).tolist() if active.any() else None,
            "hand_link_speed_peak_mps": np.max(np.linalg.norm(hv[active], axis=-1), axis=0).tolist() if active.any() else None,
        }


def write_curves(rows):
    out = OUT / "R2M_ROOT_CAUSE_RAW_CURVES.csv"
    fields = [
        "run_key", "run_id", "step", "time_s", "phase",
        "tip_left_x_m", "tip_right_x_m", "reference_left_x_m", "reference_right_x_m",
        "root_x_m", "root_y_m", "root_z_m", "hand_speed_left_mps", "hand_speed_right_mps",
    ]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            for i in range(len(row["time"])):
                w.writerow({
                    "run_key": row["run_key"], "run_id": row["run_id"], "step": int(row["step"][i]),
                    "time_s": float(row["time"][i]), "phase": row["phase"][i],
                    "tip_left_x_m": float(row["tip"][i, 0, 0]), "tip_right_x_m": float(row["tip"][i, 1, 0]),
                    "reference_left_x_m": float(row["reference"][i, 0, 0]), "reference_right_x_m": float(row["reference"][i, 1, 0]),
                    "root_x_m": float(row["root"][i, 0]), "root_y_m": float(row["root"][i, 1]), "root_z_m": float(row["root"][i, 2]),
                    "hand_speed_left_mps": float(np.linalg.norm(row["hand_velocity"][i, 0])),
                    "hand_speed_right_mps": float(np.linalg.norm(row["hand_velocity"][i, 1])),
                })
    np.savez_compressed(OUT / "R2M_ROOT_CAUSE_RAW_CURVES.npz", **{
        f"{r['run_key']}_time": r["time"] for r in rows
    }, **{
        f"{r['run_key']}_tip": r["tip"] for r in rows
    }, **{
        f"{r['run_key']}_reference": r["reference"] for r in rows
    })
    return out


def plot_curves(rows):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"status": "PLOT_UNAVAILABLE", "error": repr(exc)}
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
    for row in rows:
        t = row["time"]
        active = np.isin(row["phase"], ["extend", "hold", "retract", "final_settle"])
        for h, color in enumerate(("#1769aa", "#d1495b")):
            axes[0].plot(t[active], row["tip"][active, h, 0], color=color, alpha=.78,
                         label=f"{row['run_key']} {'L' if h == 0 else 'R'}")
        axes[1].plot(t, row["reference"][..., 0].max(axis=1), label=row["run_key"])
    axes[0].set_ylabel("tip world X (m)")
    axes[0].set_title("R2-M root-cause comparison: physical tip trajectory")
    axes[1].set_ylabel("max reference local X (m)")
    axes[1].set_xlabel("physical time (s)")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    path = OUT / "R2M_ROOT_CAUSE_CURVES.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"status": "CREATED", "path": str(path.relative_to(ROOT))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    comparison = []
    curves = []
    source_paths = []
    for key, run_id in RUNS.items():
        run = RUN_ROOT / run_id
        result = read_json(run / "ordinary_skill_result.json", {})
        summary = read_json(run / "summary.json", {})
        contact = read_json(run / "native_contact_audit.json", {})
        clearance = read_json(run / "core_initial_rigid_clearance.json", {})
        cfg = read_json(run / "run_config.json", {})
        protocol = compact_protocol(run)
        stats = command_stats(run)
        trace = trace_stats(run)
        failure = first_failure(run)
        row = {
            "run_key": key, "run_id": run_id,
            "scene_config": cfg.get("scene_config"),
            "summary_status": summary.get("status"), "native_steps": summary.get("native_physics_steps"),
            "wall_s": summary.get("wall_s"), "gpu_mib": (summary.get("resource_peak") or {}).get("gpu_mib"),
            "rss_mib": (summary.get("resource_peak") or {}).get("rss_mib"),
            "physical_error": result.get("physical_error"), "technical_error": result.get("technical_error"),
            "phase": result.get("phase"), "acceptance": result.get("acceptance"),
            "peak_depth_m": result.get("peak_depth_behind_initial_plane_m"),
            "extension_world_travel_m": result.get("extension_world_travel_m"),
            "initial_tip_gap_m": result.get("initial_tip_gap_m"),
            "final_return_error_3d_m": result.get("final_return_error_3d_m"),
            "min_pelvis_height_m": result.get("minimum_actual_pelvis_height_m"),
            "reference_progress_peak": stats["extend_alpha_max"],
            "governor_min": stats["extend_governor_min"], "governor_mean": stats["extend_governor_mean"],
            "motion_clock_peak_s": stats["extend_motion_clock_max_s"],
            "body_command_peak_mps": stats["extend_body_command_max_mps"],
            "failure_step": failure.get("step"), "failure_time_s": failure.get("time_s"),
            "failure_reason": failure.get("reason") or failure.get("status"),
            "native_reported_contact_points": contact.get("reported_contact_points"),
            "native_deep_contact_stop_m": contact.get("deep_contact_stop_m"),
            "initial_native_aabb_gap_m": clearance.get("minimum_native_AABB_gap_m"),
            "protocol": protocol, "trace": trace,
            "run_root": str(run.relative_to(ROOT)),
        }
        comparison.append(row)
        with np.load(run / "standing_trace.npz", allow_pickle=False) as z:
            trace_row = {"run_key": key, "run_id": run_id,
                         "step": np.asarray(z["step"]), "time": np.asarray(z["time_s"]),
                         "phase": np.asarray(z["phase"]).astype(str), "tip": np.asarray(z["tip"]),
                         "reference": np.asarray(z["reference_local"]), "root": np.asarray(z["root"]),
                         "hand_velocity": np.asarray(z["hand_link_velocity"])}
        curves.append(trace_row)
        for rel in ("run_config.json", "ordinary_skill_result.json", "summary.json", "ordinary_commands.json",
                    "standing_trace.npz", "control_failure_events.json", "native_contact_audit.json",
                    "core_initial_rigid_clearance.json"):
            p = run / rel
            if p.exists():
                source_paths.append({"path": str(p.relative_to(ROOT)), "sha256": digest(p), "run_key": key})

    comparison_path = OUT / "R2M_ROOT_CAUSE_RUN_COMPARISON.csv"
    fields = [
        "run_key", "run_id", "run_root", "summary_status", "native_steps", "wall_s", "gpu_mib", "rss_mib",
        "physical_error", "technical_error", "phase", "peak_depth_m", "extension_world_travel_m",
        "initial_tip_gap_m", "final_return_error_3d_m", "min_pelvis_height_m", "reference_progress_peak",
        "governor_min", "governor_mean", "motion_clock_peak_s", "body_command_peak_mps", "failure_step",
        "failure_time_s", "failure_reason", "native_reported_contact_points", "native_deep_contact_stop_m",
        "initial_native_aabb_gap_m", "protocol_json", "trace_json",
    ]
    with comparison_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in comparison:
            out = dict(row)
            out["protocol_json"] = json.dumps(out.pop("protocol"), sort_keys=True)
            out["trace_json"] = json.dumps(out.pop("trace"), sort_keys=True)
            out.pop("scene_config", None); out.pop("acceptance", None)
            w.writerow(out)

    curves_csv = write_curves(curves)
    plot_info = plot_curves(curves)

    source_index = {
        "schema": "SIM5090_R2M_ROOT_CAUSE_SOURCE_INDEX_V1",
        "created_from_completed_runs_only": True,
        "runs": RUNS,
        "files": source_paths,
        "source_code": [],
    }
    line_refs = {
        "scripts/round4070_g/run_sim5090_expa_r5.py": ["151-152", "162-176"],
        "scripts/round4070_g/run_sim5090_r2m_quality_repair.py": ["17-47", "62-73"],
        "scripts/round4070_g/sim5090_ordinary_skills.py": ["263-316", "399-421"],
        "scripts/round4070_g/sim5090_v4_cloth_guard.py": ["37-68"],
        "scripts/round4070_g/audit_sim5090_cloth.py": ["67-85", "167-190"],
    }
    for rel, lines in line_refs.items():
        p = ROOT / rel
        source_index["source_code"].append({"path": rel, "sha256": digest(p), "relevant_lines": lines})
    (OUT / "R2M_SOURCE_INDEX.json").write_text(json.dumps(source_index, indent=2, ensure_ascii=False) + "\n")

    report = [
        "# R2-M 根因修复证据报告",
        "",
        "> 本目录为 2026-12-10 的追加证据。旧 V5/V6、R2-M 质量修复报告、原始 trial、标签和 checkpoint 未被改写。",
        "",
        "## 结论",
        "",
        "1. 现有 docking 对比不能作为停靠偏移的干净因果实验。`run_sim5090_expa_r5.build()` 对 `mode=rgbd` 自动增加约 0.65 m 的起点偏置；当前 docking repair 又为 FAR55 分支增加 0.55 m。因而 2 cm 与 4 cm 结果同时改变了实际初始状态。",
        "2. `reference_progress` 是受 governor 限制的参考轨迹进度，不是手部实际深度，也不保证在有限任务时间内到达 1.0。成功基线的峰值约 0.844，2 cm/4 cm docking 约 0.833，6 cm 保护停止约 0.405。",
        "3. 6 cm 运行的停止原因为 `OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN`。原生初始刚体 AABB 间隙约 1.301 m，native contact callback 为 0，5 mm 内包络检查没有证明实际深穿透；它是保守的未验证保护停止，不是可改写的 BLOCKED 标签。",
        "4. 旧本体基线不能冒充新 A1。新 A1 使用独立受控本体起点，不经过 RGB-D/FAR55 起点修改；S1 已完成回位，S6 仍在保守包络门禁处停止，尚未满足稳定物理协议条件；A2 继续记录视觉失败和可视性限制。",
        "",
        "## 六条真实运行",
        "",
        "|运行|状态|峰值深度 L/R (cm)|参考进度峰值|失败|",
        "|---|---|---:|---:|---|",
    ]
    for r in comparison:
        depth = r.get("peak_depth_m") or [None, None]
        depth_s = "/".join("—" if x is None else f"{100*float(x):.2f}" for x in depth)
        fail = r.get("physical_error") or r.get("technical_error") or "无"
        report.append(f"|{r['run_key']}|{r['summary_status']}|{depth_s}|{r['reference_progress_peak']:.3f}|{fail}|")
    report += [
        "",
        "详细数值见 `R2M_ROOT_CAUSE_RUN_COMPARISON.csv`；完整 200 Hz 曲线见 `R2M_ROOT_CAUSE_RAW_CURVES.csv` 和 `R2M_ROOT_CAUSE_RAW_CURVES.npz`；图见 `R2M_ROOT_CAUSE_CURVES.png`。",
        "",
        "## 保护与回位",
        "",
        "旧普通基线、RGB-D 2 cm 和 RGB-D 4 cm 均完成原有回位；新 A1 S1 也完成回位。旧 A2 S6 在 extend 时停止，而新 A1 S6 在 retract 阶段停止，表明当前安全门禁尚未提供可验证的停止后撤回闭环。两条 S6 都不能伪造成物理负例。原始 `native_contact_audit.json`、`control_failure_events.json` 和 `core_initial_rigid_clearance.json` 已在 source index 中逐文件固化 SHA256。",
        "",
        "## 后续协议",
        "",
        "新 A1 版本固定写入 `R2M_A1_CONTROLLED_PROPRIO_V1`，其启动方式为 controlled；不使用 RGB-D FAR55 额外起点，不混入旧 docking cohort。A2 的 RGB-D 诊断单独保留，视觉不可用时不阻塞 A1。当前后台队列已在 A1 两条任务完成后安全结束，下一步只在修复并复验 S6 的受控停止/撤回后建立新 cohort；新协议在此之前不开放训练/校准/Test/Confirmation。",
        "",
        f"曲线生成状态：`{plot_info.get('status')}`。",
    ]
    (OUT / "R2M_ROOT_CAUSE_EVIDENCE_ZH.md").write_text("\n".join(report) + "\n")
    print(json.dumps({"out": str(OUT), "comparison": str(comparison_path), "curves": str(curves_csv), "plot": plot_info}, ensure_ascii=False))


if __name__ == "__main__":
    main()
