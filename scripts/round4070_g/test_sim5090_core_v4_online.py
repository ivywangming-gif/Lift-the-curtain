import unittest

import numpy as np
import torch

from sim5090_core_v4_online import CoreV4OnlineRuntime


class _Encoder:
    def observe(self, row):
        return np.zeros(241, dtype=np.float32)


class _Model:
    def __init__(self, probability):
        self.probability = probability

    def step(self, x, hidden):
        p = torch.full((1, 1), self.probability, dtype=torch.float32)
        return {"p_trav": p}, hidden


def runtime(kind="R1", probability=.05):
    obj = CoreV4OnlineRuntime.__new__(CoreV4OnlineRuntime)
    obj.spec = {}
    obj.run_dir = None
    obj.method = "R2" if kind == "FIXED_BUDGET" else kind
    obj.display_name = kind
    obj.kind = kind
    obj.status = "DEVELOPMENT_TEST"
    obj.update_period_steps = 10
    obj.block_threshold = .10
    obj.pass_threshold = .50
    obj.persistence_updates = 3
    obj.early_block_enabled = kind != "FIXED_BUDGET"
    obj.history = []
    obj.hidden = None
    obj.records = []
    obj.timings_ms = []
    obj.block_run = 0
    obj.pass_run = 0
    obj.committed = None
    obj.applied = False
    obj.phase_start_s = None
    obj.rules = None
    obj.model = _Model(probability)
    obj.state = None
    obj.fit = None
    obj.names = [str(i) for i in range(241)]
    obj.groups = ["body"] * 241
    obj.encoder = _Encoder()
    obj.torch = torch
    obj.first_probe_world_fk = None
    obj.last_world_fk = None
    obj.advance_direction_world = None
    obj.stop_velocity_streak = 0
    return obj


class OnlineDecisionTests(unittest.TestCase):
    def row(self, index, phase="ADVANCE"):
        return {"step": index * 10, "time": index * .05, "phase": phase}

    def test_three_causal_block_updates_commit(self):
        obj = runtime()
        for i in range(3):
            obj.observe(self.row(i))
        self.assertEqual(obj.committed["decision"], "BLOCKED")
        self.assertEqual(obj.committed["reason"], "EARLY_BLOCKED_THRESHOLD")
        self.assertEqual(len(obj.records), 3)

    def test_fixed_budget_uses_full_history_before_deciding(self):
        obj = runtime(kind="FIXED_BUDGET")
        for i in range(4):
            obj.observe(self.row(i))
        self.assertIsNone(obj.committed)
        self.assertEqual(obj.finish_budget(.25)["decision"], "BLOCKED")
        self.assertEqual(obj.committed["reason"], "FULL_BUDGET_BINARY_DECISION")

    def test_missing_observations_remain_uncertified(self):
        obj = runtime(kind="FIXED_BUDGET")
        self.assertEqual(obj.finish_budget(.25)["decision"], "NOT_CERTIFIED")

    def test_actual_stop_is_measured_from_fk_not_phase_transition(self):
        obj = runtime()
        for i in range(3):
            obj.observe(self.row(i))
        obj.last_world_fk = np.zeros((2, 3), dtype=np.float64)
        obj.advance_direction_world = np.array([1., 0., 0.])
        obj.mark_control_command(.12)
        obj.observe_phase("retract", .125, [0., 0.])
        self.assertIsNone(obj.committed["control_timing"]["t_actual_advance_stopped"])
        pose = np.eye(4)
        for i in range(1, 6):
            obj.observe_physics({"own_pose": pose, "fk": np.zeros((2, 3)),
                                 "phase": "RETRACT", "time": .12 + i * .005})
        timing = obj.committed["control_timing"]
        self.assertAlmostEqual(timing["t_actual_advance_stopped"], .145)
        self.assertEqual(timing["t_retract_start"], .125)

    def test_experiment_a_budget_refusal_is_not_early_evidence(self):
        obj = runtime(kind="FIXED_BUDGET", probability=.30)
        obj.spec = {"decision_source_schema": "EXPERIMENT_A_V1"}
        obj.observe(self.row(0))
        decision = obj.finish_budget(.5)
        self.assertEqual(decision["decision"], "BLOCKED")
        self.assertEqual(decision["decision_source"], "BUDGET_FALLBACK_BLOCKED")

    def test_experiment_a_full_budget_evidence_and_pass_are_distinct(self):
        for probability, decision, source in (
            (.05, "BLOCKED", "FULL_BUDGET_EVIDENCE_BLOCKED"),
            (.90, "PASSABLE", "FULL_BUDGET_EVIDENCE_PASSABLE"),
        ):
            obj = runtime(kind="FIXED_BUDGET", probability=probability)
            obj.spec = {"decision_source_schema": "EXPERIMENT_A_V1"}
            obj.observe(self.row(0))
            self.assertIsNone(obj.committed)
            result = obj.finish_budget(.5)
            self.assertEqual(result["decision"], decision)
            self.assertEqual(result["decision_source"], source)

    def test_experiment_a_early_block_and_missing_history_sources(self):
        obj = runtime()
        obj.spec = {"decision_source_schema": "EXPERIMENT_A_V1"}
        for i in range(3):
            obj.observe(self.row(i))
        self.assertEqual(obj.committed["decision_source"], "EARLY_EVIDENCE_BLOCKED")
        missing = runtime(kind="FIXED_BUDGET")
        missing.spec = obj.spec
        self.assertEqual(missing.finish_budget(.5)["decision_source"], "TECHNICAL_INVALID")


if __name__ == "__main__":
    unittest.main()
