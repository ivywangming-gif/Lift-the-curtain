"""Versioned causal online decisions for Core V4 simulator executions.

Only legal proprioception and executed/planned actions reach the controller.
Simulator geometry remains outside this module. Model checkpoints and their
training manifest are loaded by immutable hashes from the versioned run spec.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


class CausalFeatureStream:
    """Build the frozen 241-channel training schema from current legal state."""

    def __init__(self, names, groups, joint_names, kinematics, protocol,
                 sample_period_steps=10):
        self.names = list(names)
        self.groups = list(groups)
        self.joint_names = list(joint_names)
        self.kinematics = kinematics
        self.protocol = protocol
        self.sample_period_steps = int(sample_period_steps)
        if self.sample_period_steps < 1:
            raise ValueError("INVALID_CAUSAL_SAMPLE_PERIOD")
        self.probe_start_step = None
        self.prev_world_fk = None
        self.reference_origin = None
        self.last_sample_step = None
        self._world_origin = None
        self.expected_groups = None

    def observe(self, row):
        step = int(row["step"])
        phase = str(row["phase"])
        if phase not in ("ADVANCE", "HOLD"):
            self.prev_world_fk = None
            return None
        if self.probe_start_step is None:
            self.probe_start_step = step

        pose = np.asarray(row["own_pose"], dtype=np.float64)
        fk = np.asarray(row["fk"], dtype=np.float64)
        world_fk = np.einsum("ij,hj->hi", pose[:3, :3], fk) + pose[:3, 3]
        if self._world_origin is None:
            self._world_origin = world_fk.copy()
        if step == self.probe_start_step or self.prev_world_fk is None:
            world_velocity = np.zeros_like(world_fk)
        else:
            world_velocity = (world_fk - self.prev_world_fk) / .005
        self.prev_world_fk = world_fk.copy()

        if (step - self.probe_start_step) % self.sample_period_steps:
            return None
        if (self.last_sample_step is not None and
                step - self.last_sample_step != self.sample_period_steps):
            raise ValueError("ONLINE_CAUSAL_SAMPLE_GAP")
        self.last_sample_step = step

        columns, names, groups = [], [], []

        def add(name, group, value):
            names.append(name)
            groups.append(group)
            columns.append(float(np.asarray(value).reshape(-1)[0]))

        q = np.asarray(row["q"], dtype=np.float64)
        qdot = np.asarray(row["qdot"], dtype=np.float64)
        q_cmd = np.asarray(row["q_cmd"], dtype=np.float64)
        effort = np.asarray(row["effort"], dtype=np.float64)
        for label, values in (("position", q), ("velocity", qdot), ("target", q_cmd),
                              ("effort", effort), ("tracking_error", q_cmd - q)):
            for j, joint in enumerate(self.joint_names):
                arm = any(k in joint for k in ("shoulder", "elbow", "wrist"))
                group = ("left" if joint.startswith("left_") else "right") if arm else "body"
                add(label + "/" + joint, group, values[j])

        from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
        q_map = dict(zip(self.joint_names, q))
        q_map.update(zip(OFFICIAL_POLICY_JOINT_ORDER[15:], np.asarray(row["upper_ref"])))
        refs = []
        for hand, side in enumerate(("left", "right")):
            transform = self.kinematics.pose(side + "_rubber_hand", q_map)
            local = transform[:3, 3] + transform[:3, :3] @ np.asarray(self.protocol["fixed_tip_offsets_m"][hand])
            refs.append(pose[:3, :3] @ local + pose[:3, 3])
        refs = np.asarray(refs)
        if self.reference_origin is None:
            self.reference_origin = refs.copy()
        refs -= self.reference_origin

        for hand, side in enumerate(("left", "right")):
            add(side + "/reference_progress/x", side, refs[hand, 0])
            for axis, dim in zip(("x", "y", "z"), range(3)):
                add(side + "/hand_fk/" + axis, side, fk[hand, dim])
                add(side + "/delta/" + axis, side, world_fk[hand, dim] - self._world_origin[hand, dim])
                add(side + "/velocity/" + axis, side, world_velocity[hand, dim])

        for dim, axis in enumerate(("x", "y", "z")):
            add("body/imu_angular_velocity_" + axis, "body", np.asarray(row["imu_ang_vel"])[dim])
            add("body/projected_gravity_" + axis, "body", np.asarray(row["gravity"])[dim])
            if dim < len(row["own_velocity"]):
                add("body/odometry_velocity_" + axis, "body", np.asarray(row["own_velocity"])[dim])
        add("body/ankle_fk_height", "body", row["own_height"])
        for dim, axis in enumerate(("forward", "lateral", "yaw_rate")):
            add("action/base_" + axis, "action", np.asarray(row["base_command"])[dim])
        upper = np.asarray(row["upper_ref"])
        for j, value in enumerate(upper):
            add("action/upper_reference_" + str(j), "action", value)
        planned = np.asarray(row["planned_upper"])
        for horizon, plan in zip(("100ms", "250ms", "500ms"), planned):
            for j, value in enumerate(plan):
                add("known_plan/" + horizon + "/upper_reference_" + str(j), "action", value)
        for flag in ("STAND_SETTLE", "ADVANCE", "HOLD", "RETRACT", "REFERENCE_PASSAGE"):
            add("v5_phase/" + flag, "body", float(phase == flag))
        candidate = int(row["candidate"])
        add("candidate/left", "action", float(candidate == 1))
        add("candidate/right", "action", float(candidate == 2))
        add("observation/valid", "body", float(bool(row["valid"])))

        if names != self.names or groups != self.groups:
            raise ValueError("ONLINE_FEATURE_SCHEMA_DIFFERS_FROM_FROZEN_CHECKPOINT")
        result = np.asarray(columns, dtype=np.float32)
        if result.shape != (len(self.names),) or not np.isfinite(result).all():
            raise ValueError("ONLINE_FEATURE_NONFINITE_OR_SHAPE")
        return result

class CoreV4OnlineRuntime:
    """One causal update at 20Hz and a latched three-way control decision."""

    def __init__(self, spec, run_dir, joint_names, kinematics, standing_protocol):
        import torch
        from sim5090_core_v4_models import make_model
        from sim5090_core_rules import CoreRules, DEFAULT as RULE_DEFAULT

        self.torch = torch
        torch.set_num_threads(1)
        self.spec = dict(spec)
        self.run_dir = Path(run_dir)
        self.method = str(spec["method"])
        self.display_name = str(spec.get("comparison_name", self.method))
        self.kind = str(spec["kind"])
        if spec.get('model_implementation')=='EXPA_V2_FROZEN_IMPLEMENTATION':
            from sim5090_expa_v2_models import make_model
        elif spec.get('model_implementation')=='EXPA_R5_FINAL_TWO_CANDIDATES_V1':
            from sim5090_expa_r5_models import make_model
        elif spec.get('model_implementation') is not None:
            raise ValueError('UNKNOWN_FROZEN_MODEL_IMPLEMENTATION')
        self.status = str(spec.get("status", "DEVELOPMENT_ONLINE_UNCALIBRATED"))
        self.update_period_steps = 10
        self.block_threshold = float(spec.get("block_probability_threshold", .10))
        self.pass_threshold = float(spec.get("budget_pass_probability_threshold", .50))
        self.persistence_updates = int(spec.get("persistence_updates", 3))
        self.early_block_enabled = bool(spec.get("early_block_enabled", self.kind != "FIXED_BUDGET"))
        if self.update_period_steps != 10 or self.persistence_updates < 1:
            raise ValueError("ONLINE_UPDATE_OR_PERSISTENCE_CONTRACT")
        if not 0 < self.block_threshold < self.pass_threshold < 1:
            raise ValueError("ONLINE_PROBABILITY_THRESHOLDS")
        if self.kind == "FIXED_BUDGET" and self.early_block_enabled:
            raise ValueError("FIXED_BUDGET_CANNOT_EARLY_STOP")
        if spec.get("online_module_sha256") and sha(Path(__file__)) != spec["online_module_sha256"]:
            raise ValueError("ONLINE_CONTROLLER_SOURCE_CHANGED")
        worker_path = Path(__file__).with_name("sim5090_core_probe.py")
        if spec.get("probe_worker_sha256") and sha(worker_path) != spec["probe_worker_sha256"]:
            raise ValueError("ONLINE_PROBE_WORKER_SOURCE_CHANGED")

        self.history = []
        self.hidden = None
        self.records = []
        self.timings_ms = []
        self.block_run = 0
        self.pass_run = 0
        self.committed = None
        self.applied = False
        self.phase_start_s = None
        self.rules = None
        self.model = None
        self.state = None
        self.fit = None
        self.names = None
        self.groups = None
        self.first_probe_world_fk = None
        self.last_world_fk = None
        self.advance_direction_world = None
        self.stop_velocity_streak = 0

        if self.kind in ("E1", "E2"):
            if spec.get("rules_sha256") is None:
                raise ValueError("FROZEN_RULES_HASH_REQUIRED")
            from pathlib import Path as P
            rules_path = P(__file__).with_name("sim5090_core_rules.py")
            if sha(rules_path) != spec["rules_sha256"]:
                raise ValueError("FROZEN_RULES_CHANGED")
            settings=spec['rule_settings'];window=.0 if self.kind=='E1' else .3
            if spec.get('rule_selection_revision')=='EXPA_R4_TRAIN_VALIDATION_RULES_V1':
                selection=Path(spec['rule_selection_path'])
                if sha(selection)!=spec['rule_selection_sha256']:raise ValueError('RULE_SELECTION_CHANGED')
                chosen=read(selection)['selected'][self.kind]
                if chosen['settings']!=settings:raise ValueError('RULE_SELECTION_BINDING_CHANGED')
                window=float(chosen['window_s'])
            elif settings!=RULE_DEFAULT:raise ValueError('FROZEN_RULES_CHANGED')
            self.names = list(spec["feature_names"])
            self.groups = list(spec["feature_groups"])
            self.rules = CoreRules(self.names, self.kind, window, dict(settings))
        else:
            training_dir = Path(spec["training_dir"])
            manifest_path = training_dir / "frozen_training_manifest.json"
            results_path = training_dir / "results.json"
            if sha(manifest_path) != spec["training_manifest_sha256"] or sha(results_path) != spec["training_results_sha256"]:
                raise ValueError("FROZEN_TRAINING_MANIFEST_OR_RESULTS_CHANGED")
            manifest, results = read(manifest_path), read(results_path)
            if manifest["cohort_sha256"] != spec["cohort_sha256"]:
                raise ValueError("FROZEN_TRAINING_COHORT_IDENTITY")
            candidates = [row for row in results["selected"]
                          if row["method"] == self.method and int(row["seed"]) == int(spec["seed"])]
            if len(candidates) != 1:
                raise ValueError("FROZEN_FIT_NOT_UNIQUE")
            self.fit = candidates[0]
            checkpoint = Path(self.fit["checkpoint"])
            if sha(checkpoint) != spec["checkpoint_sha256"] or self.fit["checkpoint_sha256"] != spec["checkpoint_sha256"]:
                raise ValueError("FROZEN_CHECKPOINT_CHANGED")
            for name, digest in manifest["source_sha256"].items():
                if sha(Path(__file__).parent / name) != digest:
                    raise ValueError("FROZEN_MODEL_SOURCE_CHANGED:" + name)
            tensor_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            for key, expected in (("cohort_sha256", spec["cohort_sha256"]),
                                  ("method", self.method), ("seed", int(spec["seed"]))):
                if tensor_state[key] != expected:
                    raise ValueError("CHECKPOINT_" + key.upper() + "_IDENTITY")
            response = any(key.startswith("heads.response_heads.") for key in tensor_state["model"])
            self.model = make_model(self.method, tensor_state["feature_names"], tensor_state["feature_groups"],
                                    tensor_state["mean"], tensor_state["std"], response=response)
            self.model.load_state_dict(tensor_state["model"], strict=True)
            self.model.eval()
            self.model.requires_grad_(False)
            self.state = tensor_state
            self.names = list(tensor_state["feature_names"])
            self.groups = list(tensor_state["feature_groups"])
        if self.kind in ("E1", "E2"):
            self.names = list(spec["feature_names"])
            self.groups = list(spec["feature_groups"])

        self.encoder = CausalFeatureStream(self.names, self.groups, joint_names, kinematics, standing_protocol)
        self.control_contract = dict(schema="CORE_V4_ONLINE_DECISION_V1", kind=self.kind, method=self.display_name,
                                     frozen_model_method=self.method,
                                     status=self.status, update_hz=20, block_probability_threshold=self.block_threshold,
                                     budget_pass_probability_threshold=self.pass_threshold,
                                     persistence_updates=self.persistence_updates,
                                     early_pass_enabled=False, early_block_enabled=self.early_block_enabled,
                                     simulator_truth_inputs=False, future_inputs=False,
                                     online_inputs="241-channel causal proprioception and known action history",
                                     actual_stop_measurement="world FK hand velocity projected on observed probe direction; 5 consecutive 200Hz samples <= 0.005m/s")
        self.early_pass_enabled=False
        if spec.get('sequential_policy_revision'):
            from sim5090_expa_sequential import bind
            bind(self)

    def observe(self, row):
        values = self.encoder.observe(row)
        if values is None:
            return None
        t = float(row["time"])
        phase = str(row["phase"])
        if self.phase_start_s is None:
            self.phase_start_s = t
        started = time.perf_counter_ns()
        p_trav = None
        rule_event = None
        if self.rules is not None:
            rule_event = self.rules.observe(t - self.phase_start_s, values, phase)
            both_blocked = all(v["state"] == "BLOCKED_EVIDENCE" for v in rule_event["votes"].values())
            self.block_run = self.block_run + 1 if self.early_block_enabled and both_blocked and phase == "ADVANCE" else 0
        elif self.model is not None:
            x = self.torch.from_numpy(values).reshape(1, 1, -1)
            with self.torch.inference_mode():
                if hasattr(self.model, "step") and self.method not in ("MLP-S", "MLP-H", "Causal-TCN"):
                    output, self.hidden = self.model.step(x, self.hidden)
                    p_trav = float(output["p_trav"][0, -1])
                else:
                    self.history.append(values)
                    hist = self.torch.from_numpy(np.stack(self.history)).unsqueeze(0)
                    output = self.model(hist, self.torch.tensor([len(self.history)]))
                    p_trav = float(output["p_trav"][0, -1])
            self.block_run = self.block_run + 1 if self.early_block_enabled and phase == "ADVANCE" and p_trav <= self.block_threshold else 0
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        self.timings_ms.append(elapsed_ms)

        prior = self.committed
        sequential=None
        if self.spec.get('sequential_policy_revision'):
            from sim5090_expa_sequential import decide
            sequential=decide(self,p_trav,values,phase,t)
        if self.early_block_enabled and self.block_run >= self.persistence_updates:
            self._commit("BLOCKED", "EARLY_BLOCKED_THRESHOLD", t)
        committed_now = prior is None and self.committed is not None
        row_out = dict(update_index=len(self.records), physics_step=int(row["step"]), simulation_time_s=t,
                       elapsed_probe_s=t - self.phase_start_s, phase=phase, p_trav=p_trav,
                       method=self.display_name,
                       rule_action=None if rule_event is None else rule_event["action"],
                       rule_votes=None if rule_event is None else rule_event["votes"],
                       block_persistence=self.block_run, decision_before=prior,
                       committed_decision=self.committed, decision_event=dict(self.committed) if committed_now else None,
                       inference_time_ms=elapsed_ms, action="CONTINUE" if self.committed is None else self.committed["decision"])
        if sequential is not None:row_out.update(sequential)
        self.records.append(row_out)
        return row_out

    def observe_physics(self, row):
        """Track physical stop response without exposing it to the predictor."""
        pose = np.asarray(row["own_pose"], dtype=np.float64)
        fk = np.asarray(row["fk"], dtype=np.float64)
        world_fk = np.einsum("ij,hj->hi", pose[:3, :3], fk) + pose[:3, 3]
        phase = str(row["phase"])
        t = float(row["time"])
        velocity = np.zeros_like(world_fk) if self.last_world_fk is None else (world_fk - self.last_world_fk) / .005

        if phase == "ADVANCE":
            if self.first_probe_world_fk is None:
                self.first_probe_world_fk = world_fk.copy()
            displacement = np.mean(world_fk - self.first_probe_world_fk, axis=0)
            norm = float(np.linalg.norm(displacement))
            if norm > .01:
                self.advance_direction_world = displacement / norm

        if self.applied and self.committed is not None:
            timing = self.committed["control_timing"]
            command_position = timing.get("world_fk_at_stop_command")
            direction = self.advance_direction_world
            if (command_position is not None and direction is not None
                    and timing["t_retract_complete"] is None
                    and t >= timing["t_stop_advance_command"]):
                displacement = np.mean(world_fk - np.asarray(command_position), axis=0)
                forward_travel = float(np.dot(displacement, direction))
                timing["max_forward_travel_after_stop_command_m"] = max(
                    timing["max_forward_travel_after_stop_command_m"], forward_travel)
                forward_speed = float(np.mean(velocity @ direction))
                if forward_speed <= .005:
                    self.stop_velocity_streak += 1
                else:
                    self.stop_velocity_streak = 0
                if self.stop_velocity_streak >= 5 and timing["t_actual_advance_stopped"] is None:
                    timing["t_actual_advance_stopped"] = t

        self.last_world_fk = world_fk.copy()

    def finish_budget(self, t):
        if self.committed is not None:
            return self.committed
        if not self.records:
            decision, evidence = "NOT_CERTIFIED", dict(reason="NO_VALID_ONLINE_OBSERVATIONS")
        elif self.rules is not None:
            final = self.rules.finalize()
            decision = final["decision"]
            evidence = final
        elif self.model is not None and self.records and self.records[-1]["p_trav"] is not None:
            p = float(self.records[-1]["p_trav"])
            decision = "PASSABLE" if p >= self.pass_threshold else "BLOCKED"
            evidence = dict(final_budget_probability=p, threshold=self.pass_threshold)
        else:
            decision, evidence = "BLOCKED", dict(reason="NO_VALID_ONLINE_EVIDENCE_AT_BUDGET")
        self._commit(decision, "FULL_BUDGET_BINARY_DECISION", float(t), evidence)
        return self.committed

    def _commit(self, decision, reason, t, evidence=None):
        if self.committed is None:
            source = None
            if self.spec.get("decision_source_schema") == "EXPERIMENT_A_V1":
                if decision not in ("PASSABLE", "BLOCKED"):
                    source = "TECHNICAL_INVALID"
                elif reason == "EARLY_BLOCKED_THRESHOLD":
                    source = "EARLY_EVIDENCE_BLOCKED"
                elif reason == "EARLY_PASSABLE_CALIBRATED":
                    source = "EARLY_CALIBRATED_PASSABLE"
                elif reason == "FULL_BUDGET_BINARY_DECISION":
                    if decision == "PASSABLE":
                        source = "FULL_BUDGET_EVIDENCE_PASSABLE"
                    elif self.rules is not None:
                        votes = (evidence or {}).get("votes", {})
                        blocked = bool(votes) and all(v["state"] == "BLOCKED_EVIDENCE" for v in votes.values())
                        source = "FULL_BUDGET_EVIDENCE_BLOCKED" if blocked else "BUDGET_FALLBACK_BLOCKED"
                    else:
                        p = (evidence or {}).get("final_budget_probability")
                        source = "FULL_BUDGET_EVIDENCE_BLOCKED" if p is not None and p <= self.block_threshold else "BUDGET_FALLBACK_BLOCKED"
            self.committed = dict(decision=decision, reason=reason, simulation_time_s=float(t),
                                  elapsed_probe_s=None if self.phase_start_s is None else float(t - self.phase_start_s),
                                  evidence=evidence)
            if source is not None:
                self.committed["decision_source"] = source

    def mark_control_command(self, t):
        if self.committed is None or self.applied:
            return None
        self.applied = True
        event = dict(decision=self.committed["decision"], t_committed_decision=self.committed["simulation_time_s"],
                     t_stop_advance_command=float(t), t_actual_advance_stopped=None,
                     t_retract_start=None, t_retract_complete=None,
                     t_passage_or_bypass_complete=None,
                     world_fk_at_stop_command=None if self.last_world_fk is None else self.last_world_fk.tolist(),
                     max_forward_travel_after_stop_command_m=0.,
                     actual_stop_velocity_threshold_mps=.005, actual_stop_consecutive_samples=5)
        self.committed["control_timing"] = event
        return event

    def observe_phase(self, phase, t, progress):
        if self.committed is None or not self.applied:
            return
        timing = self.committed["control_timing"]
        if phase == "retract":
            if timing["t_retract_start"] is None:
                timing["t_retract_start"] = float(t)
        if phase == "RETRACT_COMPLETE" and timing["t_retract_complete"] is None:
            timing["t_retract_complete"] = float(t)
        if phase == "complete" and self.committed["decision"] == "PASSABLE":
            if timing["t_retract_complete"] is None:
                timing["t_retract_complete"] = float(t)
            timing["t_passage_or_bypass_complete"] = float(t)

    def metadata(self):
        timings = np.asarray(self.timings_ms, dtype=np.float64)
        return dict(contract=self.control_contract, comparison_name=self.display_name, fit=None if self.fit is None else
                    dict(checkpoint=self.fit["checkpoint"], checkpoint_sha256=self.fit["checkpoint_sha256"],
                         training_cohort_sha256=self.fit["cohort_sha256"], method=self.fit["method"], seed=self.fit["seed"]),
                    updates=len(self.records), update_period_steps=10, inference_time_ms_p50=None if not len(timings) else float(np.percentile(timings, 50)),
                    inference_time_ms_p95=None if not len(timings) else float(np.percentile(timings, 95)),
                    committed_decision=self.committed, trace=self.records,
                    stopped_after_early_block=bool(self.committed and self.committed["reason"] == "EARLY_BLOCKED_THRESHOLD"),
                    independent_physical_protection_unchanged=True, early_pass_disabled=not self.early_pass_enabled,
                    scope="CALIBRATION_SELECTED_DEVELOPMENT_NOT_RISK_CERTIFIED" if self.spec.get('sequential_policy_revision') else "DEVELOPMENT_ONLINE_UNCALIBRATED")

