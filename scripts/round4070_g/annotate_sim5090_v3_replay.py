"""Add synchronized V3 telemetry to a no-physics-step RGB replay."""
import argparse
import csv
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np

from run_sim5090_v1 import ROOT, read, sha, write


def annotate(run: Path, replay: Path, output: Path, prediction_csv: Path | None = None):
    summary = read(run / "summary.json")
    config = read(run / "run_config.json")
    labels_path = run / "episode_labels_paired_v1.json"
    labels = read(labels_path)["labels"] if labels_path.exists() else None
    with np.load(run / "synchronized_bilateral_diagnostic.npz", allow_pickle=False) as archive:
        raw = {key: archive[key] for key in archive.files}
    steps = read(run / "steps.json")
    count = min(len(steps), len(raw["q"]))
    indices = np.arange(0, count, 20)
    predictions = []
    prediction_indices = []
    if prediction_csv is not None:
        with prediction_csv.open(encoding="utf-8", newline="") as stream:
            predictions = list(csv.DictReader(stream))
        prediction_indices = [int(row["sample_index"]) for row in predictions]
    probe_entry = next((i for i, row in enumerate(steps[:count])
        if row["phase"] == "bilateral_bounded_probe"), 0)
    output.mkdir(parents=True, exist_ok=False)
    quality = {}
    for view in ("front", "side", "hand_closeup"):
        source = replay / f"{view}.mp4"
        if not source.is_file():
            raise FileNotFoundError(source)
        reader = cv2.VideoCapture(str(source))
        width = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(reader.get(cv2.CAP_PROP_FPS))
        if width < 2 or height < 2 or fps <= 0.:
            raise ValueError(f"Invalid source video: {source}")
        target = output / f"{view}.mp4"
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"MP4 writer unavailable: {target}")
        frames = black = 0
        try:
            while True:
                ok, frame = reader.read()
                if not ok:
                    break
                if frames >= len(indices):
                    raise ValueError("Replay has more frames than recorded source samples")
                row_index = int(indices[frames])
                phase = steps[row_index]["phase"]
                time_s = float(raw["physics_time_s"][row_index])
                left_depth, right_depth = raw["hand_depth_from_surface_m"][row_index] * 1000.
                left_fk = raw["hand_pos"][row_index, 0, 0]
                right_fk = raw["hand_pos"][row_index, 1, 0]
                left_offset, right_offset = raw["hand_collider_offset_world_x_m"][row_index] * 1000.
                base_delta = raw["root"][row_index, :3] - raw["root"][probe_entry, :3]
                tilt = float(steps[row_index].get("tilt_rad", 0.))
                shade = frame.copy()
                cv2.rectangle(shade, (8, 8), (width - 8, 148), (18, 26, 30), -1)
                frame = cv2.addWeighted(shade, .78, frame, .22, 0.)
                lines = [
                    f"{config.get('scene_id')} | {run.name} | source t={time_s:.3f}s",
                    f"phase={phase}  stop={summary.get('coordinated_stop_reason') or 'pending'}",
                    f"L collider depth={left_depth:+.1f} mm  FK x={left_fk:.3f} m  collider/FK dx={left_offset:.1f} mm",
                    f"R collider depth={right_depth:+.1f} mm  FK x={right_fk:.3f} m  collider/FK dx={right_offset:.1f} mm",
                    f"body delta from probe entry=({base_delta[0]*1000:+.1f}, {base_delta[1]*1000:+.1f}, {base_delta[2]*1000:+.1f}) mm  tilt={tilt:.3f} rad"]
                source_index = int(indices[frames])
                prediction_lines = []
                if predictions:
                    pred_index = bisect_right(prediction_indices, source_index) - 1
                    if pred_index >= 0:
                        pred = predictions[pred_index]
                        prediction_lines.append("Frozen V2 transfer scores; diagnostic only")
                        prediction_lines.append("M0 E1 L/R/O=" + "/".join(pred[f"M0_{side}"] for side in ("left", "right", "overall")))
                        for method in ("M1", "M2", "M3", "M4", "M5", "M6"):
                            values = [float(pred[f"{method}_{target}_mean"]) for target in ("left", "right", "overall")]
                            prediction_lines.append(f"{method} P(L/R/O)=" + "/".join(f"{value:.2f}" for value in values))
                    else:
                        prediction_lines.append("Frozen V2 transfer scores: waiting for legal probe prefix")
                for line_index, line in enumerate(lines):
                    y = 30 + line_index * (18 if line_index >= 5 else 23)
                    cv2.putText(frame, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX,
                        .43, (235, 245, 245), 1, cv2.LINE_AA)
                if prediction_lines:
                    panel_height = 24 + 18 * len(prediction_lines)
                    panel_top = max(8, height - panel_height - 8)
                    panel_left = max(8, width - 455)
                    shade = frame.copy()
                    cv2.rectangle(shade, (panel_left, panel_top), (width - 8, height - 8), (18, 26, 30), -1)
                    frame = cv2.addWeighted(shade, .80, frame, .20, 0.)
                    for line_index, line in enumerate(prediction_lines):
                        y = panel_top + 21 + line_index * 18
                        cv2.putText(frame, line, (panel_left + 10, y), cv2.FONT_HERSHEY_SIMPLEX,
                            .38, (235, 245, 245), 1, cv2.LINE_AA)
                if labels and frames == len(indices) - 1:
                    cv2.putText(frame, f"POST-HOC audited branch outcome: left={labels['left']} right={labels['right']}",
                        (18, 140), cv2.FONT_HERSHEY_SIMPLEX, .43, (80, 230, 160), 1, cv2.LINE_AA)
                is_black = float(np.mean(np.max(frame, axis=2) <= 2)) > .98
                black += int(is_black)
                writer.write(frame)
                frames += 1
        finally:
            reader.release()
            writer.release()
        if frames != len(indices) or black:
            raise RuntimeError(f"Annotated replay frame/black check failed for {view}: {frames}/{len(indices)}, black={black}")
        verify = cv2.VideoCapture(str(target))
        decoded = 0
        while True:
            ok, _ = verify.read()
            if not ok:
                break
            decoded += 1
        verify.release()
        if decoded != len(indices):
            raise RuntimeError(f"Annotated MP4 decode count mismatch for {view}: {decoded}")
        quality[view] = {"path": str(target.relative_to(ROOT)), "fps": fps,
            "resolution": [width, height], "frames": frames, "decoded_frames": decoded,
            "black_frames": black, "source_video_sha256": sha(source), "video_sha256": sha(target)}
    write(output / "video_quality.json", {"schema": "SIM5090_V3_ANNOTATED_REPLAY_V1",
        "status": "PASS", "run_id": run.name, "scene_id": config.get("scene_id"),
        "source_usd_sha256": sha(run / "g1_safety_scene.usd"),
        "raw_telemetry_sha256": sha(run / "synchronized_bilateral_diagnostic.npz"),
        "labels_displayed_only_on_final_recorded_frame": bool(labels),
        "prediction_csv_sha256": sha(prediction_csv) if prediction_csv else None,
        "v2_predictions_are_exploratory_transfer_only": bool(prediction_csv),
        "physics_steps_called": 0, "frame_interpolation": False,
        "views": quality, "scope": "Exact-time replay of recorded 200 Hz source samples at the replay's native 10 Hz; labels are post-hoc on the final frame."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    annotate(args.run.resolve(), args.replay.resolve(), args.output.resolve(),
        args.predictions.resolve() if args.predictions else None)
    print("SIM5090_V3_VIDEO_ANNOTATED", str(args.output.resolve()), flush=True)


if __name__ == "__main__":
    main()
