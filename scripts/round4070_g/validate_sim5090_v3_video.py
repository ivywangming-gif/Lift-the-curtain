"""Decode-check completed SIM5090 V3 replay MP4s against source samples."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from run_sim5090_v1 import ROOT, read, sha, write


def validate(run: Path, video_dir: Path):
    summary = read(run / "summary.json")
    with np.load(run / "synchronized_bilateral_diagnostic.npz", allow_pickle=False) as raw:
        expected = len(np.arange(0, len(raw["q"]), 20))
    results = {}
    for view in ("front", "side", "hand_closeup"):
        path = video_dir / f"{view}.mp4"
        if not path.is_file():
            raise FileNotFoundError(path)
        reader = cv2.VideoCapture(str(path))
        width = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(reader.get(cv2.CAP_PROP_FPS))
        decoded = black = 0
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            thumbnail = frame[::8, ::8]
            black += int(float(np.mean(np.max(thumbnail, axis=2) <= 2)) > .98)
            decoded += 1
        reader.release()
        if (width, height, round(fps), decoded, black) != (960, 720, 10, expected, 0):
            raise RuntimeError(f"Invalid {view} replay: {(width, height, fps, decoded, black)} expected frames={expected}")
        results[view] = {"path": str(path.relative_to(ROOT)), "width": width,
            "height": height, "fps": fps, "decoded_frames": decoded,
            "black_frames": black, "sha256": sha(path)}
    report = {"schema": "SIM5090_V3_VIDEO_DECODE_AUDIT_V1", "status": "PASS",
        "run_id": run.name, "scene_id": read(run / "run_config.json").get("scene_id"),
        "views": results, "expected_frames_from_uninterpolated_samples": expected,
        "source_physics_dt_s": summary["physics_dt_s"], "source_raw_sha256": sha(run / "synchronized_bilateral_diagnostic.npz"),
        "source_usd_sha256": sha(run / "g1_safety_scene.usd"), "physics_steps_called": 0,
        "source_timeline_retimed": False,
        "scope": "The MP4s decode from frame zero to EOF, match the exact sampled-state count, and contain no black frames."}
    write(video_dir / "video_quality.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--video-dir", required=True, type=Path)
    args = parser.parse_args()
    report = validate(args.run.resolve(), args.video_dir.resolve())
    print("SIM5090_V3_VIDEO_QUALITY", report["status"], report["expected_frames_from_uninterpolated_samples"], flush=True)


if __name__ == "__main__":
    main()
