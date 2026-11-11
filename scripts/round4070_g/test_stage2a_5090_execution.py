"""Offline regression tests for the versioned RTX 5090 Stage 2A adapter."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bimanual_dynamic_scene_builder as scene_builder
import run_bimanual_kit_physics_only_5090 as runner
import bimanual_video_capture_5090 as video_capture


def _normalise_plan(value):
    if isinstance(value, dict):
        return {
            key: _normalise_plan(
                str(item).replace("\\", "/") if key == "source_scene_asset" else item
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_normalise_plan(item) for item in value]
    return value


class Stage2A5090ExecutionTests(unittest.TestCase):
    def test_preflight_has_no_technical_hash_blockers(self) -> None:
        state = runner.preflight(ROOT)
        blockers = set(state["blockers"])
        technical_prefixes = (
            "PINNED_SOURCE_MISMATCH:",
            "PLAN_RUNNER_HASH_MISMATCH",
            "PLAN_WORKER_HASH_MISMATCH",
            "APPROVAL_PLAN_HASH_MISMATCH",
            "APPROVAL_RUNNER_HASH_MISMATCH",
            "APPROVED_WORKER_HASH_MISMATCH",
            "APPROVAL_PROTECTED_HASH_BINDING_MISMATCH",
            "DOOR_ACCEPTANCE_CONTRACT_NOT_PREREGISTERED",
            "5090_PILOT_GATE_SCOPE_MISMATCH",
        )
        self.assertFalse(
            [item for item in blockers if item.startswith(technical_prefixes)],
            msg=sorted(blockers),
        )
        self.assertIn("PROTECTED_HASH_MISMATCH:pause_flag", blockers)
        self.assertIn("PROJECT_OWNER_APPROVAL_MISSING", blockers)
        self.assertIn("INDEPENDENT_REVIEWER_APPROVAL_MISSING", blockers)
        self.assertFalse(state["checks"]["kit_launch_performed"])
        self.assertEqual(state["checks"]["planned_runs"], 24)

    def test_video_capture_is_not_approved_by_default(self) -> None:
        state = video_capture.validate_video_authorization(ROOT)
        self.assertFalse(state["ready"])
        self.assertIn("VIDEO_CAPTURE_NOT_APPROVED", state["blockers"])
        self.assertIn("VIDEO_PROJECT_OWNER_OPT_IN_OR_SIGNATURE_MISSING", state["blockers"])
        self.assertIn("VIDEO_INDEPENDENT_REVIEWER_OPT_IN_OR_SIGNATURE_MISSING", state["blockers"])

    def test_5090_worker_and_runner_are_in_process_guard(self) -> None:
        self.assertIn("bimanual_stage2_kit_physics_worker_5090.py", runner.WATCHED_SCRIPTS)
        self.assertIn("run_bimanual_kit_physics_only_5090.py", runner.WATCHED_SCRIPTS)
        self.assertEqual(runner.PILOT_GATE_REQUIRED_CHECKS[-1], "duration_completed")

    def test_existing_builder_matches_all_committed_dynamic_plans(self) -> None:
        generated = scene_builder.BimanualSceneComposer().compose_all()
        self.assertEqual(len(generated), 56)
        differences = []
        for candidate in generated:
            path = ROOT / "research/round4070_comprehensive_traversability" / "bimanual_v1_assets" / "dynamic_scene_plans" / f"{candidate['scene_id']}.json"
            committed = json.loads(path.read_text(encoding="utf-8"))
            if _normalise_plan(candidate) != _normalise_plan(committed):
                differences.append(candidate["scene_id"])
        self.assertEqual(differences, [])
        self.assertEqual(
            sum(item["status"] == scene_builder.REQUIRES_PHYSICS_VALIDATION for item in generated),
            53,
        )
        self.assertEqual(sum(item["status"] == scene_builder.NOT_BUILT for item in generated), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
