#!/usr/bin/env python3
"""Annotate saved Isaac replays with frozen offline predictions.

This module never steps PhysX.  It only reads the already rendered RGB replay,
the recorded phase timeline, and prediction files saved by screening400_v1.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v2"
RESEARCH = ROOT / "research/round4070_comprehensive_traversability/sim5090_v2"
COHORT = OUT / "screening400_cohort_v1.json"
PREDICTION_ROOT = OUT / "screening/screening400_v1"
VIDEO_ROOT = OUT / "videos/mechanism400_v1"


def read_json(path: Path):
    return json.loads(path.read_text())


def frozen_predictions():
    methods = {"M0": (PREDICTION_ROOT / "M0_left_right_body_0" / "result.json", "M0")}
    for method in ("M1", "M2", "M3", "M4", "M5", "M6"):
        methods[method] = (PREDICTION_ROOT / f"{method}_left_right_body_40700" / "result.json", method)
    output = {}
    for method, (result_path, _) in methods.items():
        result = read_json(result_path)
        prediction_path = result_path.parent / "predictions.npz"
        saved = np.load(prediction_path, allow_pickle=True)
        ids = [str(x) for x in saved["run_ids"]]
        probabilities = np.asarray(saved["probabilities"], dtype=np.float32)
        decisions = np.asarray(result["decisions"], dtype=np.int8)
        output[method] = {
            "ids": ids,
            "decisions": decisions,
            "probabilities": probabilities,
            "status": result.get("status"),
            "result_sha256": None,
        }
    return output


def build_plan():
    cohort = read_json(COHORT)
    by_id = {e["run_id"]: e for e in cohort["episodes"]}
    selected = [
        ("paired_confirm185_open_s1_recovery1", "ordinary curtain PASSABLE"),
        ("paired_board_s1_v1", "rigid board BLOCKED and E1 false-pass family"),
        ("paired_confirm195_wall_s1_recovery1", "hidden wall 4 cm BLOCKED; held-out E1 false-pass example"),
        ("paired_lateral06_left_s1_certv3", "hidden wall 6 cm, left/right asymmetric"),
        ("paired_lateral08_left_s1_certv3", "hidden wall 8 cm, left/right asymmetric"),
        ("paired_edge_left_s1_recovery1", "left-edge fixed curtain"),
        ("paired_edge_right_s1_recovery1", "right-edge fixed curtain"),
        ("paired_bend_high_s1_v1", "weight/shape randomized family: bend high"),
        ("paired_damping_high_s1_v1", "weight/shape randomized family: damping high"),
        ("paired_friction_high_s1_v1", "weight/shape randomized family: friction high"),
        ("paired_stretch_high_s1_tracev2", "weight/shape randomized family: stretch high"),
        ("paired_mesh_s1_v2", "mesh proxy"),
        ("paired_pvc_rest_s1_v1", "PVC proxy"),
        ("paired_nearboard378_left_s1_rigidrecovery2", "M1 test false-reject and asymmetric result"),
        ("paired_finiteboard430_left_s1_rigidrecovery1", "asymmetric left candidate"),
        ("paired_finiteboard430_right_s1_rigidrecovery1", "asymmetric right candidate"),
    ]
    plan = []
    for run_id, reason in selected:
        if run_id not in by_id:
            continue
        e = by_id[run_id]
        metadata = read_json(ROOT / e["metadata_path"])
        source = ROOT / metadata["raw_run"]
        output_name = {
            "paired_confirm185_open_s1_recovery1": "basic_cloth_passable",
            "paired_board_s1_v1": "rigid_board_blocked",
        }.get(run_id, run_id)
        plan.append(
            {
                "run_id": run_id,
                "scene_id": e["scene_id"],
                "split": e["split"],
                "labels": e["labels"],
                "source": str(source),
                "output": str(VIDEO_ROOT / output_name),
                "reason": reason,
                "has_usd": (source / "g1_safety_scene.usd").exists(),
                "has_bilateral": (source / "synchronized_bilateral_diagnostic.npz").exists(),
                "has_cloth": (source / "synchronized_cloth_diagnostic.npz").exists(),
            }
        )
    path = RESEARCH / "VIDEO_PLAN_400.json"
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    return plan


def prediction_row(predictions, method, run_id):
    p = predictions[method]
    try:
        idx = p["ids"].index(run_id)
    except ValueError:
        return {"decision": ["MISSING"] * 3, "probability": [None] * 3}
    decision_map = {-1: "UNCERTAIN", 0: "BLOCKED", 1: "PASSABLE"}
    choice = int(np.argmax(p["probabilities"][idx, :2]))
    return {
        "decision": [decision_map.get(int(x), "UNKNOWN") for x in p["decisions"][idx]],
        "probability": [None if np.isnan(x) else round(float(x), 6) for x in p["probabilities"][idx]],
        "choice": "left" if choice == 0 else "right",
        "choice_covered": int(p["decisions"][idx, choice]) == 1,
    }


def read_video(path: Path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.0
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError(f"empty video {path}")
    return frames, fps


def open_writer(path: Path, size, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot create {path}")
    return writer


def label_lines(record, predictions, t, phase, cutoff):
    lines = [
        f"{record['scene_id']} | {record['run_id']}",
        f"t={t:5.2f}s  phase={phase}  probe cutoff={cutoff:0.2f}s",
    ]
    if t + 1e-6 < cutoff:
        lines += ["Ground truth hidden until cutoff", "M0-M6 saved predictions hidden until cutoff"]
    else:
        lines.append("Truth (post hoc): " + " / ".join(record["labels"][x] for x in ("left", "right", "overall")))
        for method in ("M0", "M1", "M2", "M3", "M4", "M5", "M6"):
            row = prediction_row(predictions, method, record["run_id"])
            choice = row["choice"] if row["choice_covered"] else "none (not PASSABLE)"
            seed = "frozen" if method == "M0" else "40700"
            lines.append(f"{method}[{seed}]: " + " / ".join(row["decision"]) + f" | side argmax={choice}")
    return lines


def quat_forward_x(q):
    w, x, y, z = map(float, q)
    return np.asarray([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z),
                       2.0 * (x * z - w * y)], dtype=np.float64)


def event_times(steps):
    transitions = []
    last = None
    for step in steps:
        if step.get("phase") != last:
            transitions.append((str(step.get("phase", "")), float(step["time_s"])))
            last = step.get("phase")
    onset = next((t for phase, t in transitions if phase == "bilateral_bounded_probe"), None)
    stop = next((t for phase, t in transitions if phase == "coordinated_retract"), None)
    if onset is None:
        raise RuntimeError(f"recorded probe onset missing for {steps[0] if steps else 'empty steps'}")
    cutoff = min(onset + 5.0, stop if stop is not None else onset + 5.0)
    return onset, stop, cutoff


def annotate_record(record, predictions, cutoff):
    output = Path(record["output"])
    videos = {}
    for view in ("front", "side", "hand_closeup"):
        frames, fps = read_video(output / f"{view}.mp4")
        videos[view] = (frames, fps)
    n = min(len(v[0]) for v in videos.values())
    phases = read_json(Path(record["source"]) / "steps.json")
    snapshots = np.load(Path(record["source"]) / "synchronized_bilateral_diagnostic.npz", allow_pickle=True)
    times = snapshots["physics_time_s"]
    source_indices = read_json(output / "video_quality.json")["source_indices"]
    probe_start, stop_time, cutoff = event_times(phases)
    initial_forward = quat_forward_x(snapshots["root"][0, 3:7])
    hand0 = np.asarray(snapshots["hand_pos"][0], dtype=np.float64)
    annotated = {}
    for view, (frames, fps) in videos.items():
        h, w = frames[0].shape[:2]
        dest = output / f"{view}_annotated.mp4"
        writer = open_writer(dest, (w, h), fps)
        for i in range(n):
            source_index = int(source_indices[i])
            source_index = min(source_index, len(phases) - 1, len(times) - 1)
            t = float(times[source_index])
            phase = str(phases[source_index].get("phase", "recorded"))
            progress = (np.asarray(snapshots["hand_pos"][source_index], dtype=np.float64) - hand0) @ initial_forward
            frame = frames[i].copy()
            overlay = frame.copy()
            line_count = 6 if t < cutoff else 12
            cv2.rectangle(overlay, (0, 0), (w, 25 * line_count + 12), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.70, frame, 0.30, 0)
            extra = [f"probe start={probe_start:.2f}s  STOP/retract={stop_time:.2f}s" if stop_time is not None else f"probe start={probe_start:.2f}s  STOP not recorded"]
            extra.append(f"actual FK forward progress L/R: {progress[0] * 1000:+.1f}/{progress[1] * 1000:+.1f} mm")
            lines = label_lines(record, predictions, t, phase, cutoff) + extra
            for j, text in enumerate(lines):
                cv2.putText(frame, text, (12, 22 + 25 * j), cv2.FONT_HERSHEY_SIMPLEX,
                            0.52, (245, 245, 245), 1, cv2.LINE_AA)
            writer.write(frame)
        writer.release()
        annotated[view] = {"frames": n, "fps": fps, "path": str(dest)}

    front, side, close = [read_video(output / f"{v}_annotated.mp4")[0] for v in ("front", "side", "hand_closeup")]
    n = min(len(front), len(side), len(close))
    h, w = front[0].shape[:2]
    combined_path = output / "combined.mp4"
    writer = open_writer(combined_path, (w * 2, h * 2), 10.0)
    for i in range(n):
        canvas = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
        canvas[:h, :w] = front[i]
        canvas[:h, w:] = side[i]
        canvas[h:, :w] = close[i]
        cv2.putText(canvas, "Three-view diagnostic replay; model outputs are saved offline decisions", (w + 12, h + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
        writer.write(canvas)
    writer.release()
    quality = {}
    for name, path in [(f"{view}_annotated", Path(info["path"])) for view, info in annotated.items()] + [("combined", combined_path)]:
        cap = cv2.VideoCapture(str(path))
        decoded = 0; black = 0; dims = None; fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            decoded += 1; dims = list(frame.shape[1::-1])
            black += int(float(np.mean(np.max(frame, axis=2) <= 2)) > .98)
        cap.release()
        quality[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "frames": decoded, "fps": fps, "dimensions": dims, "black_frames": black,
                         "pass_decode": decoded == n and black == 0 and fps >= 9.9}
    if not all(v["pass_decode"] for v in quality.values()):
        raise RuntimeError(f"annotated video QA failed: {quality}")
    return {"annotated_views": annotated, "combined": str(combined_path), "frames": n,
            "probe_start_s": probe_start, "stop_retract_s": stop_time, "legal_cutoff_s": cutoff,
            "label_and_prediction_display_rule": "hidden before min(probe onset + 5s, first coordinated_retract)",
            "decode_quality": quality}


def update_coverage(plan):
    path = RESEARCH / "SCENE56_COVERAGE_AND_VIDEO_INDEX.csv"
    rows = list(csv.DictReader(path.open()))
    by_scene = {}
    for record in plan:
        by_scene.setdefault(record["scene_id"], []).append(record)
    for row in rows:
        records = by_scene.get(row["scene_id"], [])
        valid = [r for r in records if r["has_usd"] and r["has_bilateral"]]
        row["has_reliable_video"] = "True" if valid else "False"
        row["video_path"] = ";".join(str(Path(r["output"]) / "combined.mp4") for r in valid)
        if valid:
            cloth_count = sum(bool(r["has_cloth"]) for r in valid)
            row["video_note"] = f"{len(valid)} annotated replay(s), {cloth_count} with recorded cloth snapshots; no new physics steps"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_indexes(plan, predictions):
    index_path = RESEARCH / "VIDEO_INDEX.md"
    lines = [
        "# 400 条机制审计视频索引",
        "",
        "这些视频只回放已保存的同步 G1 状态及对应 USD 场景；仅在原始 episode 有布料节点快照时才回放布料动态，缺失快照不重建。没有调用 PhysX 步进。RGB 采用原始时间采样，未插帧。模型输出来自 screening400_v1 已保存预测，在合法 observation cutoff 之后才显示；动作不是七个模型分别控制所得。真实标签仅作事后评价。M0 为冻结规则；M1-M6 画面使用各自 seed 40700 的保存预测，不是多种子集成。",
        "",
        "| Episode | Scene | Labels L/R/Overall | Split | Views | Combined | Cloth | Reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in plan:
        out = Path(r["output"])
        quality = out / "video_quality.json"
        combined = out / "combined.mp4"
        if quality.exists() and combined.exists():
            q = read_json(quality)
            lines.append(
                f"| `{r['run_id']}` | `{r['scene_id']}` | {r['labels']['left']}/{r['labels']['right']}/{r['labels']['overall']} | {r['split']} | [front]({out/'front_annotated.mp4'}), [side]({out/'side_annotated.mp4'}), [close]({out/'hand_closeup_annotated.mp4'}) | [combined]({combined}) | {r['has_cloth']} | {r['reason']} |"
            )
            if q.get("status") != "PASS":
                lines.append(f"  - QA status: `{q.get('status')}`")
        else:
            lines.append(f"| `{r['run_id']}` | `{r['scene_id']}` | unavailable | {r['split']} | missing | missing | {r['has_cloth']} | {r['reason']} |")
    lines += [
        "",
        "## 缺失边界",
        "",
        "SCENE56_COVERAGE_AND_VIDEO_INDEX.csv 保留全部 56 个场景。没有进入 400 条 cohort 的场景没有被用随机仿真补齐；三个真实材料资产缺失场景不生成视频。",
    ]
    index_path.write_text("\n".join(lines) + "\n")

    gallery = [
        "<!doctype html><meta charset='utf-8'><title>SIM5090 mechanism video gallery</title>",
        "<style>body{font-family:sans-serif;background:#17191c;color:#eee}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}article{border:1px solid #555;padding:10px}video{width:100%;background:#000}code{color:#9fe}</style>",
        "<h1>SIM5090 400-episode mechanism replay gallery</h1>",
        "<p>Recorded replay only; no new physics steps. Model decisions appear after legal cutoff. Ground-truth labels are post hoc.</p><main>",
    ]
    for r in plan:
        combined = Path(r["output"]) / "combined.mp4"
        if combined.exists():
            gallery.append(
                f"<article><h2>{r['scene_id']} / {r['run_id']}</h2><p>{r['labels']['left']} / {r['labels']['right']} / {r['labels']['overall']}<br>{r['reason']}</p><video controls preload='metadata' src='{combined.as_posix()}'></video></article>"
            )
    gallery.append("</main>")
    (RESEARCH / "SCENE56_VIDEO_GALLERY.html").write_text("\n".join(gallery) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-plan", action="store_true")
    parser.add_argument("--annotate", action="store_true")
    args = parser.parse_args()
    plan = build_plan()
    if args.make_plan and not args.annotate:
        print(json.dumps({"planned": len(plan), "path": str(RESEARCH / 'VIDEO_PLAN_400.json')}, ensure_ascii=False))
        return
    predictions = frozen_predictions()
    e1_rows = list(csv.DictReader((RESEARCH / "M0_E1_ERROR_AUDIT.csv").open()))
    completed = []
    for record in plan:
        output = Path(record["output"])
        if not (output / "front.mp4").exists():
            continue
        result = annotate_record(record, predictions, None)
        record["annotation"] = result
        completed.append(record)
        (output / "mechanism_overlay.json").write_text(json.dumps({"record": record, "predictions_source": "screening400_v1", "annotation": result, "physics_steps_called": 0}, indent=2, ensure_ascii=False) + "\n")
        gallery_dir = RESEARCH / "METHOD_COMPARISON_VIDEOS"
        gallery_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output / "combined.mp4", gallery_dir / f"{record['run_id']}_combined.mp4")
    (RESEARCH / "VIDEO_PLAN_400.json").write_text(json.dumps(completed, indent=2, ensure_ascii=False) + "\n")
    update_coverage(completed)
    write_indexes(completed, predictions)
    print(json.dumps({"planned": len(plan), "annotated": len(completed), "gallery": str(RESEARCH / "SCENE56_VIDEO_GALLERY.html")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
