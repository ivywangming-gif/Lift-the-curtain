"""Offline tests for the independent RTX 5090 RGB diagnostic recorder."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from bimanual_video_capture_5090 import (
    CapturePolicy,
    SynchronizedMp4Capture,
    run_self_test,
)


class BimanualVideoCapture5090Tests(unittest.TestCase):
    def test_self_test_writes_three_clear_mp4s_without_physics_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = run_self_test(Path(directory), frames=4)
            self.assertEqual(result["status"], "PASS")
            self.assertFalse(result["physics_evaluation_data"])
            self.assertFalse(result["simulation_step_called"])
            self.assertEqual(result["source_frame_sets"], 4)
            self.assertEqual(set(result["outputs"]), {"front", "side", "hand_closeup"})
            for output in result["outputs"].values():
                self.assertTrue(output["frame_count_match"])
                self.assertTrue(output["no_decoded_black_frames"])
                self.assertEqual(output["decoded"]["decoded_frames"], 4)

    def test_black_frame_is_rejected_before_encoding(self) -> None:
        policy = CapturePolicy(width=32, height=18)
        frame = np.zeros((policy.height, policy.width, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            capture = SynchronizedMp4Capture(Path(directory), policy=policy, offline_test_mode=True)
            with self.assertRaisesRegex(ValueError, "BLACK_RGB_FRAME:front"):
                capture.write_frame_set(0.0, {
                    "front": frame,
                    "side": frame + 10,
                    "hand_closeup": frame + 20,
                })
            capture.__exit__(None, None, None)

    def test_timestamp_must_increase_and_view_set_is_complete(self) -> None:
        policy = CapturePolicy(width=32, height=18)
        frame = np.full((policy.height, policy.width, 3), 80, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            capture = SynchronizedMp4Capture(Path(directory), policy=policy, offline_test_mode=True)
            frames = {"front": frame, "side": frame, "hand_closeup": frame}
            capture.write_frame_set(0.0, frames)
            with self.assertRaisesRegex(ValueError, "increase strictly"):
                capture.write_frame_set(0.0, frames)
            capture.__exit__(None, None, None)

    def test_capture_requires_authorization_outside_encoder_self_test(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(PermissionError, "VIDEO_CAPTURE_AUTHORIZATION_REQUIRED"):
                SynchronizedMp4Capture(Path(directory))


if __name__ == "__main__":
    unittest.main(verbosity=2)
