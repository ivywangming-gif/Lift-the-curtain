"""Offline tests for the read-only RTX 5090 Stage 2A adapter."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).with_name("audit_stage2a_5090.py")
SPEC = importlib.util.spec_from_file_location("stage2a_5090_adapter", SCRIPT)
adapter = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(adapter)


class Stage2A5090AdapterTests(unittest.TestCase):
    def test_adapter_is_kit_free_and_does_not_mutate_frozen_plan(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        imports = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
        self.assertFalse(any(name.startswith(("isaacsim", "isaaclab", "omni", "pxr")) for name in imports))
        plan = ROOT / adapter.PLAN_REL
        before = adapter.sha256(plan)
        report = adapter.build_report(
            ROOT,
            python_executable=Path("/does/not/exist"),
            falcon_path=ROOT / "external_inputs/falcon/g1_29dof.onnx",
            smoke_root=None,
        )
        self.assertEqual(before, adapter.sha256(plan))
        self.assertFalse(report["decision"]["stage2a_execution_ready"])
        self.assertEqual(report["adapter"]["effective_threshold_mib"], 7168)
        self.assertFalse(report["adapter"]["threshold_override_applied"])

    def test_exact_migrated_inputs_are_hash_bound(self):
        report = adapter.build_report(
            ROOT,
            python_executable=Path("/does/not/exist"),
            falcon_path=ROOT / "external_inputs/falcon/g1_29dof.onnx",
            smoke_root=None,
        )
        protected = report["frozen_bundle"]["protected_inputs"]
        self.assertTrue(protected["v5_manifest"]["match"])
        self.assertTrue(protected["falcon_onnx"]["match"])
        self.assertFalse(protected["pause_flag"]["present"])
        self.assertFalse(protected["pause_g1_flag"]["present"])

    def test_runner_and_worker_hashes_are_reported_without_rewriting_them(self):
        report = adapter.build_report(
            ROOT,
            python_executable=Path("/does/not/exist"),
            falcon_path=ROOT / "external_inputs/falcon/g1_29dof.onnx",
            smoke_root=None,
        )
        bundle = report["frozen_bundle"]
        self.assertEqual(bundle["runner_sha256"], "fe0273adf7417a585ea252871abf3fdd3e6a55063ee26dd5f9416cdd8668381a")
        self.assertEqual(bundle["worker_sha256"], "611caef19fe9dc299f81c556c7fd56bd0e10865be85e29bf327092bd32b7d99a")

    def test_runtime_contract_bundle_and_raw_data_gaps_are_explicit(self):
        report = adapter.build_report(
            ROOT,
            python_executable=Path("/does/not/exist"),
            falcon_path=ROOT / "external_inputs/falcon/g1_29dof.onnx",
            smoke_root=None,
        )
        inventory = report["migration"]["inventory"]
        statuses = inventory["summary"]["item_status_counts"]
        self.assertGreaterEqual(inventory["summary"]["exact_migrations"], 6)
        self.assertGreaterEqual(inventory["referenced_raw_data"]["historical_g1_launch_files"]["missing_count"], 19)
        self.assertEqual(inventory["referenced_raw_data"]["historical_episode_npz"]["missing_count"], 4)
        self.assertGreaterEqual(inventory["referenced_raw_data"]["legacy_learning_checkpoints"]["missing_count"], 1)
        self.assertEqual(inventory["campaign_bound_model_checkpoint_candidates"], [])
        self.assertEqual(inventory["runtime_directories"]["configs_v5"]["present"], False)
        self.assertEqual(inventory["runtime_directories"]["plans_v5"]["present"], False)
        self.assertGreaterEqual(statuses.get("TRACKED_SOURCE_PRESENT", 0), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
