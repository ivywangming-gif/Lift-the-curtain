"""Independent RGB diagnostic capture for the RTX 5090 BIMANUAL_V1 runs.

This module has no Isaac, Kit, USD, or PhysX imports.  A separately approved
Kit/rendering adapter supplies one RGB frame per view through
``write_frame_set``.  The recorder does not step simulation, alter physics
settings, or write evaluation telemetry.  It writes three diagnostic MP4s:
front, side, and hand_closeup, plus a quality manifest.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


VIEW_NAMES = ("front", "side", "hand_closeup")
VIEW_PRESETS = {
    "front": {
        "description": "front diagnostic view of the full interaction corridor",
        "camera_scope": "approved_kit_render_only",
    },
    "side": {
        "description": "side diagnostic view for depth, clearance, and release inspection",
        "camera_scope": "approved_kit_render_only",
    },
    "hand_closeup": {
        "description": "close diagnostic view of both probe-hand contact regions",
        "camera_scope": "approved_kit_render_only",
    },
}
PLAN_REL = Path("research/round4070_comprehensive_traversability/BIMANUAL_STAGE2A_5090_EXECUTION_PLAN_20261111.json")
AUTH_REL = Path("research/round4070_comprehensive_traversability/BIMANUAL_STAGE2A_5090_AUTHORIZATION_20261111.json")
EXPECTED_PAUSE_HASHES = {
    "pause_flag": "3231de7b0f0c282178d2b92fb44b0b37ec57b16364e07cd873ccfe8fafffc5ae",
    "pause_g1_flag": "b44cceffe2c948e9f13bbf10c1c1a63adf6d76629cf5cd8d8cd774720fa8b6f4f",
}


@dataclass(frozen=True)
class CapturePolicy:
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    black_pixel_level: int = 2
    max_black_fraction: float = 0.98
    min_decoded_frame_std: float = 0.5
    max_timestamp_gap_factor: float = 2.5
    max_duration_seconds: float = 5.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_signature(root: Path, approval: Mapping[str, Any], role: str) -> bool:
    row = approval.get("approvals", {}).get(role, {})
    evidence_path = str(row.get("approval_evidence_path", "")).replace("\\", "/")
    evidence_hash = row.get("approval_evidence_sha256")
    if not evidence_path or not evidence_hash:
        return False
    candidate = (root / evidence_path).resolve()
    return candidate.is_relative_to(root.resolve()) and candidate.is_file() and _sha256(candidate) == evidence_hash


def validate_video_authorization(root: Path) -> dict[str, Any]:
    """Check the optional render-only scope in the consolidated approval record."""
    root = Path(root).resolve()
    plan_path = root / PLAN_REL
    approval_path = root / AUTH_REL
    blockers: list[str] = []
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ready": False, "blockers": [f"VIDEO_AUTHORIZATION_INPUT_INVALID:{exc}"]}

    scope = plan.get("adapter_execution", {}).get("diagnostic_video_scope", {})
    video = approval.get("diagnostic_video_capture", {})
    module_hash = _sha256(Path(__file__).resolve())
    plan_hash = _sha256(plan_path)
    module_path = Path(__file__).resolve().relative_to(root).as_posix()
    if approval.get("plan_path") != PLAN_REL.as_posix() or approval.get("plan_sha256") != plan_hash:
        blockers.append("VIDEO_AUTHORIZATION_PLAN_HASH_MISMATCH")
    if video.get("module_path") != module_path or video.get("module_sha256") != module_hash:
        blockers.append("VIDEO_AUTHORIZATION_MODULE_HASH_OR_PATH_MISMATCH")
    expected = {
        "max_duration_seconds": scope.get("max_duration_seconds"),
        "fps": scope.get("fps"),
        "views": scope.get("views"),
        "render_only": scope.get("render_only"),
        "simulation_step_called": scope.get("simulation_step_called"),
        "physics_evaluation_data": scope.get("physics_evaluation_data"),
        "separate_from_stage2a_physics_execution": scope.get("separate_from_headless_physics_runs"),
    }
    if any(video.get(key) != value for key, value in expected.items()):
        blockers.append("VIDEO_AUTHORIZATION_SCOPE_BINDING_MISMATCH")
    if video.get("status") != "APPROVED_FOR_DIAGNOSTIC_CAPTURE":
        blockers.append("VIDEO_CAPTURE_NOT_APPROVED")

    protected_root = root / "outputs/round4070_comprehensive_traversability"
    for key, filename in (("pause_flag", "PAUSE.flag"), ("pause_g1_flag", "PAUSE_G1.flag")):
        path = protected_root / filename
        if not path.is_file() or _sha256(path) != EXPECTED_PAUSE_HASHES[key]:
            blockers.append("VIDEO_PROTECTED_PAUSE_INPUT_MISSING_OR_MISMATCH:" + key)

    owner = approval.get("approvals", {}).get("project_owner", {})
    if (owner.get("status") != "APPROVED"
            or owner.get("approves_diagnostic_video_capture") is not True
            or owner.get("approved_video_plan_sha256") != plan_hash
            or owner.get("approved_video_module_sha256") != module_hash
            or not _verify_signature(root, approval, "project_owner")):
        blockers.append("VIDEO_PROJECT_OWNER_OPT_IN_OR_SIGNATURE_MISSING")
    reviewer = approval.get("approvals", {}).get("independent_safety_reviewer", {})
    if (reviewer.get("status") != "APPROVED"
            or reviewer.get("name_or_id") == owner.get("name_or_id")
            or reviewer.get("independent_of_implementation") is not True
            or reviewer.get("approves_diagnostic_video_capture") is not True
            or reviewer.get("approves_kit_rgb_render_while_pause_flags_remain") is not True
            or reviewer.get("approves_no_simulation_steps_during_video") is not True
            or reviewer.get("reviewed_video_plan_sha256") != plan_hash
            or reviewer.get("reviewed_video_module_sha256") != module_hash
            or not _verify_signature(root, approval, "independent_safety_reviewer")):
        blockers.append("VIDEO_INDEPENDENT_REVIEWER_OPT_IN_OR_SIGNATURE_MISSING")
    return {
        "ready": not blockers,
        "blockers": blockers,
        "plan_sha256": plan_hash,
        "module_sha256": module_hash,
        "max_duration_seconds": expected["max_duration_seconds"],
        "fps": expected["fps"],
        "views": expected["views"],
        "simulation_step_called": False,
        "physics_evaluation_data": False,
    }


def _cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("opencv-python is required for MP4 diagnostic capture") from exc
    return cv2


def _normalise_rgb(frame: Any, *, width: int, height: int) -> np.ndarray:
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"RGB frame must have shape [height,width,3|4], got {array.shape}")
    array = array[..., :3]
    if np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(array)) > 1.0 else 1.0
        array = np.clip(array * scale, 0.0, 255.0).astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8, copy=False)
    if array.shape[1] != width or array.shape[0] != height:
        array = _cv2().resize(array, (width, height), interpolation=_cv2().INTER_AREA)
    return np.ascontiguousarray(array)


def _frame_quality(rgb: np.ndarray, policy: CapturePolicy) -> dict[str, Any]:
    black = np.max(rgb, axis=2) <= policy.black_pixel_level
    return {
        "mean_luma_proxy": float(rgb.mean()),
        "std_luma_proxy": float(rgb.std()),
        "black_fraction": float(black.mean()),
        "black_frame": bool(float(black.mean()) >= policy.max_black_fraction),
        "sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
    }


def _decode_quality(path: Path, policy: CapturePolicy) -> dict[str, Any]:
    cv2 = _cv2()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return {"opened": False, "decoded_frames": 0, "black_frames": 0, "error": "VIDEO_OPEN_FAILED"}
    decoded = 0
    black_frames = 0
    min_std = None
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        quality = _frame_quality(rgb, policy)
        decoded += 1
        black_frames += int(quality["black_frame"])
        min_std = quality["std_luma_proxy"] if min_std is None else min(min_std, quality["std_luma_proxy"])
    capture.release()
    return {
        "opened": True,
        "decoded_frames": decoded,
        "black_frames": black_frames,
        "width": width,
        "height": height,
        "min_decoded_frame_std": min_std,
    }


class SynchronizedMp4Capture:
    """Write synchronized RGB frame sets without advancing a simulator."""

    def __init__(self, output_root: Path, *, policy: CapturePolicy | None = None,
                 authorization: Mapping[str, Any] | None = None, offline_test_mode: bool = False) -> None:
        if not offline_test_mode and (authorization is None or authorization.get("ready") is not True):
            raise PermissionError("VIDEO_CAPTURE_AUTHORIZATION_REQUIRED")
        self.output_root = Path(output_root)
        self.policy = policy or CapturePolicy()
        self._offline_test_mode = offline_test_mode
        self._writers: dict[str, Any] = {}
        self._records: list[dict[str, Any]] = []
        self._last_timestamp: float | None = None
        self._first_timestamp: float | None = None
        self._closed = False

    def _writer(self, view: str):
        if view not in VIEW_NAMES:
            raise ValueError(f"unsupported view: {view}")
        writer = self._writers.get(view)
        if writer is not None:
            return writer
        cv2 = _cv2()
        self.output_root.mkdir(parents=True, exist_ok=True)
        path = self.output_root / f"{view}.mp4"
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.policy.fps,
            (self.policy.width, self.policy.height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"MP4 writer failed to open: {path}")
        self._writers[view] = writer
        return writer

    def write_frame_set(self, sim_time_s: float, frames_rgb: Mapping[str, Any]) -> None:
        """Write one already-rendered frame for each diagnostic view.

        ``sim_time_s`` is metadata only.  The method never calls a simulator
        step or render function, which keeps visual diagnostics separate from
        the frozen physics measurements.
        """
        if self._closed:
            raise RuntimeError("capture is already finalized")
        if set(frames_rgb) != set(VIEW_NAMES):
            raise ValueError(f"frame set must contain exactly {VIEW_NAMES}")
        timestamp = float(sim_time_s)
        if self._first_timestamp is None:
            self._first_timestamp = timestamp
        if timestamp - self._first_timestamp > self.policy.max_duration_seconds:
            raise ValueError("VIDEO_CAPTURE_DURATION_LIMIT_EXCEEDED")
        if self._last_timestamp is not None:
            delta = timestamp - self._last_timestamp
            if delta <= 0.0:
                raise ValueError("sim_time_s must increase strictly")
        else:
            delta = None
        qualities: dict[str, dict[str, Any]] = {}
        for view in VIEW_NAMES:
            rgb = _normalise_rgb(
                frames_rgb[view], width=self.policy.width, height=self.policy.height
            )
            quality = _frame_quality(rgb, self.policy)
            if quality["black_frame"]:
                raise ValueError(f"BLACK_RGB_FRAME:{view}:frame={len(self._records)}")
            qualities[view] = quality
            self._writer(view).write(_cv2().cvtColor(rgb, _cv2().COLOR_RGB2BGR))
        self._records.append({
            "frame_index": len(self._records),
            "sim_time_s": timestamp,
            "source_gap_s": delta,
            "source_gap_exceeds_policy": bool(
                delta is not None and delta > self.policy.max_timestamp_gap_factor / self.policy.fps
            ),
            "views": qualities,
        })
        self._last_timestamp = timestamp

    def finalize(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("capture is already finalized")
        self._closed = True
        for writer in self._writers.values():
            writer.release()
        outputs: dict[str, Any] = {}
        expected_frames = len(self._records)
        for view in VIEW_NAMES:
            path = self.output_root / f"{view}.mp4"
            decoded = _decode_quality(path, self.policy) if path.is_file() else {
                "opened": False, "decoded_frames": 0, "black_frames": 0, "error": "MP4_MISSING"
            }
            outputs[view] = {
                "path": str(path),
                "expected_frames": expected_frames,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
                "decoded": decoded,
                "frame_count_match": decoded.get("decoded_frames") == expected_frames,
                "no_decoded_black_frames": decoded.get("black_frames") == 0,
            }
        manifest = {
            "schema": "round4070-g.bimanual.5090.rgb-diagnostic-capture.v1",
            "status": "PASS" if all(
                row["frame_count_match"] and row["no_decoded_black_frames"]
                for row in outputs.values()
            ) else "FAIL",
            "physics_evaluation_data": False,
            "simulation_step_called": False,
            "capture_authorization": "OFFLINE_ENCODER_SELF_TEST" if self._offline_test_mode
            else "SIGNED_DIAGNOSTIC_RENDER_SCOPE",
            "views": VIEW_PRESETS,
            "policy": asdict(self.policy),
            "source_frame_sets": expected_frames,
            "source_gap_count": sum(bool(row["source_gap_exceeds_policy"]) for row in self._records),
            "outputs": outputs,
            "frames": self._records,
        }
        self.output_root.mkdir(parents=True, exist_ok=True)
        (self.output_root / "capture_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        return manifest

    def __enter__(self) -> "SynchronizedMp4Capture":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if not self._closed:
            for writer in self._writers.values():
                writer.release()
            self._closed = True


def run_self_test(output_root: Path, *, frames: int = 12) -> dict[str, Any]:
    """Exercise only the RGB encoder and decoder with deterministic frames."""
    if frames < 2:
        raise ValueError("self-test requires at least two frames")
    policy = CapturePolicy(width=320, height=180, fps=30.0)
    with SynchronizedMp4Capture(output_root, policy=policy, offline_test_mode=True) as capture:
        for index in range(frames):
            height, width = policy.height, policy.width
            base = np.zeros((height, width, 3), dtype=np.uint8)
            base[..., 0] = (index * 17 + 40) % 200 + 30
            base[..., 1] = np.arange(width, dtype=np.uint8)[None, :]
            base[..., 2] = np.arange(height, dtype=np.uint8)[:, None]
            frames_rgb = {
                "front": base,
                "side": np.roll(base, index * 3, axis=1),
                "hand_closeup": np.roll(base, index * 2, axis=0),
            }
            capture.write_frame_set(index / policy.fps, frames_rgb)
        return capture.finalize()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--check-authorization", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args(argv)
    if args.check_authorization:
        result = validate_video_authorization(args.root.resolve())
        print(json.dumps(result, indent=2))
        return 0 if result["ready"] else 2
    if args.self_test:
        result = run_self_test(args.output_root.resolve(), frames=args.frames)
        print(json.dumps({"status": result["status"], "outputs": result["outputs"]}, indent=2))
        return 0 if result["status"] == "PASS" else 1
    parser.error("Kit RGB recording requires the validated consolidated diagnostic-video approval")


if __name__ == "__main__":
    raise SystemExit(main())
