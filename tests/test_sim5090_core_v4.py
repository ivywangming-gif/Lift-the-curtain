"""Small mechanism checks, not synthetic-data performance evidence."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/round4070_g"))
from sim5090_core_v4_models import METHODS, REGIONS, make_model, response_layout
from sim5090_core_models import SequenceControl
from train_sim5090_core_v4 import (causal_check, fit_normal_response,
    load_histories, normal_residual_features, normalization, parser, responses,
    rule_baselines, sha, train, validate_cohort)

torch.set_num_threads(1)
TEST_PROTOCOL = "CORE_V4_DOCK_40_Q06"
REFERENCE = "CORE_V4_RGBD_DIRECT_RIGHT_V1"
NAMES = ["tracking_error/left_elbow_joint", "effort/left_elbow_joint", "left/delta/x",
         "left/velocity/x", "left/reference_progress/x",
         "tracking_error/right_elbow_joint", "effort/right_elbow_joint", "right/delta/x",
         "right/velocity/x", "right/reference_progress/x", "body/projected_gravity_x",
         "body/projected_gravity_y", "body/imu_angular_velocity_x", "action/upper_reference_0",
         "known_plan/100ms/upper_reference_0", "known_plan/250ms/upper_reference_0",
         "known_plan/500ms/upper_reference_0", "v5_phase/ADVANCE", "v5_phase/HOLD",
         "candidate/left", "candidate/right", "observation/valid"]
GROUPS = ["left"] * 5 + ["right"] * 5 + ["body"] * 3 + ["action"] * 4 + ["body"] * 2 + ["action"] * 2 + ["body"]


def episode(i, split="train", label=1):
    return dict(episode_id=str(i), split=split, physical_config_id="config" + str(i),
                physical_family="family" + str(i), label=label, label_evidence={},
                history=dict(observations_path="unused", observations_sha256=str(i), probe_complete=True))


def row(i=0, label=1):
    x = torch.zeros(31, len(NAMES))
    x[:, 0] = torch.linspace(.01, .1, len(x))
    x[:, 2] = x[:, 7] = torch.linspace(0, .04, len(x))
    x[:, 4] = x[:, 9] = torch.linspace(0, .1, len(x))
    x[:, 17] = x[:, -1] = 1
    return dict(e=episode(i, label=label), x=x, t=torch.arange(len(x), dtype=torch.float64) * .05,
                phase=np.array(["ADVANCE"] * len(x)))


@pytest.mark.parametrize("method", METHODS)
def test_binary_head_causal_and_joint_gradients(method):
    torch.manual_seed(7)
    model = make_model(method, NAMES, GROUPS, torch.zeros(len(NAMES)), torch.ones(len(NAMES)))
    r = row()
    residual = torch.zeros(31, 18) if method.endswith("RESIDUAL") else None
    check = causal_check(model, r, residual)
    assert max(check["errors"].values()) <= 1e-5
    out = model(r["x"][None], torch.tensor([31]), residual[None] if residual is not None else None)
    assert out["logit"].shape == (1, 31)
    assert out["p_trav"].shape == (1, 31)
    assert not any("joint_head" in k for k in model.state_dict())
    loss = F.binary_cross_entropy_with_logits(out["logit"], torch.ones_like(out["logit"]))
    if "response" in out:
        for region in REGIONS:
            loss = loss + out["response_" + region].square().mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    if "response" in out:
        assert all(model.heads.response_heads[r][2].weight.grad.abs().sum() > 0 for r in REGIONS)
        assert model.arm.weight_ih_l0.grad.abs().sum() > 0


def test_single_hand_and_body_input_ablation_is_causal_and_fair():
    for method, masked in [("R1_LEFT_ONLY", "right"), ("R1_RIGHT_ONLY", "left"), ("R1_BOTH_NO_BODY", "body")]:
        model = make_model(method, NAMES, GROUPS, torch.zeros(len(NAMES)), torch.ones(len(NAMES))).eval()
        x = row()["x"][None]
        changed = x.clone()
        ids = [i for i, (n, g) in enumerate(zip(NAMES, GROUPS))
               if g == masked and not n.startswith(("v5_phase/", "observation/"))]
        changed[:, :, ids] = 100
        with torch.no_grad():
            torch.testing.assert_close(model(x, torch.tensor([31]))["logit"], model(changed, torch.tensor([31]))["logit"])
        if masked != "body":
            assert model.input_keep[10:13].all()  # same body context for both singles


def test_existing_tcn_and_simple_shared_fusion_are_preserved():
    torch.manual_seed(9)
    old = SequenceControl("Causal-TCN", len(NAMES))
    torch.manual_seed(9)
    new = make_model("Causal-TCN", NAMES, GROUPS, torch.zeros(len(NAMES)), torch.ones(len(NAMES)))
    for key, value in old.state_dict().items():
        if not key.startswith("head."):
            torch.testing.assert_close(value, new.state_dict()[key])
    shared = make_model("R1", NAMES, GROUPS, torch.zeros(len(NAMES)), torch.ones(len(NAMES)))
    assert shared.fusion[0].weight.shape == (128, 192)
    assert len(shared.fusion) == 2
    assert "TCN+GRU" not in METHODS


def test_formal_protocol_support_and_split_leakage():
    episodes = [episode(i, "train", i % 2) for i in range(4)] + [episode(4, "validation", 0), episode(5, "validation", 1)]
    cohort = dict(schema="CORE_V4_COHORT", protocol_versions=[TEST_PROTOCOL],
                  reference_protocols=[REFERENCE], episodes=episodes)
    selected = dict(protocol_revision=TEST_PROTOCOL, reference_protocol=REFERENCE, registered=True)
    scope = dict(reference_protocol=dict(id=REFERENCE))
    validate_cohort(cohort, "formal", selected, scope)
    with pytest.raises(ValueError, match="EXPLICIT_SCOPE"):
        validate_cohort(cohort, "formal")
    unselected = {**selected, "protocol_revision": "CORE_V4_DOCK_40"}
    with pytest.raises(ValueError, match="NOT_EXPLICITLY_SELECTED"):
        validate_cohort(cohort, "formal", unselected, scope)
    mixed = copy.deepcopy(cohort)
    mixed["protocol_versions"].append("CORE_V4_DOCK_40")
    with pytest.raises(ValueError, match="SINGLE_REGISTERED"):
        validate_cohort(mixed, "formal", selected, scope)
    small = copy.deepcopy(cohort)
    small["episodes"] = small["episodes"][1:]
    with pytest.raises(ValueError, match="INSUFFICIENT"):
        validate_cohort(small, "formal", selected, scope)
    leaked = copy.deepcopy(cohort)
    leaked["episodes"][-1]["physical_family"] = leaked["episodes"][0]["physical_family"]
    with pytest.raises(ValueError, match="SPLIT_LEAKAGE"):
        validate_cohort(leaked, "exploratory")


def test_response_masks_crossing_phase_commands_and_end():
    r = row()
    fields = [i for region in REGIONS for i in response_layout(NAMES, GROUPS)[region]]
    _, mask = responses(r, NAMES, fields)
    assert mask.sum(0).tolist() == [29, 26, 21]
    assert not mask[-1].any()
    changed = copy.deepcopy(r)
    changed["phase"][5:8] = "HOLD"
    _, phase_mask = responses(changed, NAMES, fields)
    assert not phase_mask[0, 2]  # endpoint equality must not miss intervening phase change
    changed = copy.deepcopy(r)
    changed["x"][5, NAMES.index("action/upper_reference_0")] = 1.
    _, command_mask = responses(changed, NAMES, fields)
    assert not command_mask[0, 1]


def test_normal_response_fits_explicit_train_free_only_and_residuals_have_no_future():
    free, obstacle = row(0, -1), row(1, 0)
    free["e"]["is_free_response"] = True
    fields = [i for region in REGIONS for i in response_layout(NAMES, GROUPS)[region]]
    layout = response_layout(NAMES, GROUPS)
    normal = fit_normal_response([free, obstacle], NAMES, GROUPS, fields)
    changed_obstacle = copy.deepcopy(obstacle)
    changed_obstacle["x"] *= 30
    other = fit_normal_response([free, changed_obstacle], NAMES, GROUPS, fields)
    torch.testing.assert_close(normal["weights"], other["weights"])
    assert normal["source_episode_ids"] == ["0"]
    assert fit_normal_response([obstacle], NAMES, GROUPS, fields) is None
    before = normal_residual_features(obstacle, normal, NAMES, GROUPS, layout)
    mutated = copy.deepcopy(obstacle)
    mutated["x"][15:] += 10
    after = normal_residual_features(mutated, normal, NAMES, GROUPS, layout)
    torch.testing.assert_close(before[:15], after[:15])


def test_rules_responsive_and_uncertified_are_not_labels():
    r = row()
    result = rule_baselines([r], NAMES)
    for run in result["results"]:
        actual = run["rows"][0]
        assert actual["obstacle_prefix_states"][0] == "RESPONSIVE_CONTINUE"
        assert actual["decision"] == "UNCERTIFIED"
        assert actual["budget_candidate"] is None
        assert run["coverage"]["train"]["certified_coverage"] == 0.
        assert run["coverage"]["train"]["candidate_coverage"] == 0.


def test_loader_never_opens_test_and_detects_corrupted_histories(tmp_path):
    r = row()
    path = tmp_path / "history.npz"
    np.savez(path, observations=r["x"].numpy(), timestamps=r["t"].numpy(), phase=r["phase"],
             feature_names=np.array(NAMES), feature_groups=np.array(GROUPS))
    e = episode(0)
    e["history"].update(observations_path=str(path), observations_sha256=sha(path))
    test = episode(1, "test", 0)
    test["history"]["observations_path"] = str(tmp_path / "TEST_MUST_NOT_BE_OPENED")
    cohort = dict(schema="CORE_V4_COHORT", protocol_versions=[TEST_PROTOCOL], episodes=[e, test])
    data, _, _ = load_histories(cohort, tmp_path / "cohort.json", "exploratory")
    assert len(data) == 1
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="FROZEN_HISTORY_CHANGED"):
        load_histories(cohort, tmp_path / "cohort.json", "exploratory")


def test_nonzero_passage_candidate_and_metadata_features_are_rejected(tmp_path):
    for feature, message in [("candidate/left", "candidate hints"), ("body/task_family", "legal proprio")]:
        r = row()
        names = NAMES.copy()
        if feature.startswith("candidate"):
            r["x"][0, names.index(feature)] = 1
        else:
            names[10] = feature
        path = tmp_path / "history.npz"
        np.savez(path, observations=r["x"].numpy(), timestamps=r["t"].numpy(), phase=r["phase"],
                 feature_names=np.array(names), feature_groups=np.array(GROUPS))
        e = episode(0)
        e["history"].update(observations_path=str(path), observations_sha256=sha(path))
        with pytest.raises(ValueError, match=message):
            load_histories(dict(episodes=[e]), tmp_path / "cohort.json", "exploratory")


def test_real_old_protocol_cpu_checkpoint_and_response_u(tmp_path):
    """Actual saved references only, no relabeling as V4 or invented outcomes."""
    root = Path(__file__).resolve().parents[1]
    old_path = root / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/cohort_v1.json"
    if not old_path.exists():
        pytest.skip("Local saved reference histories unavailable")
    old = json.loads(old_path.read_bytes())
    picked = [next(e for e in old["episodes"] if e["split"] == "train" and e.get("formal_eligible")
                   and (1 in e["labels"].values() if y else set(e["labels"].values()) == {0})) for y in (0, 1)]
    episodes = []
    for original in picked:
        e = dict(episode_id=original["episode_id"], split="train", physical_config_id=original["group"],
                 physical_family=original["matched_family"], label=int(1 in original["labels"].values()),
                 history=original["histories"]["probe"], label_evidence=dict(original_side_labels=original["labels"],
                 source_cohort=str(old_path), scope="OLD_PROTOCOL_IMPLEMENTATION_CHECK_ONLY"))
        episodes.append(e)
    cohort_path = tmp_path / "actual_old_protocol.json"
    cohort = dict(schema="CORE_V4_INTERFACE_OLD_PROTOCOL_TECHNICAL_CHECK", protocol_versions=["OLD_CORE_V1_REFERENCE_PROTOCOL_NOT_V4"], episodes=episodes)
    cohort_path.write_text(json.dumps(cohort))
    args = parser().parse_args(["--cohort", str(cohort_path), "--output", str(tmp_path / "fit"),
                               "--epochs", "1", "--seeds", "50900", "--methods", "R2-P", "R2"])
    results = train(args)
    assert results["evidence_scope"] == "DEVELOPMENT_ONLY_NO_FORMAL_CLAIMS"
    assert results["actual_completed_fits"] == 2
    states = []
    for result in results["selected"]:
        assert result["actual_updates"] == dict(classification=2, response=2, optimizer=2)
        state = torch.load(result["checkpoint"], map_location="cpu", weights_only=True)
        assert not state["formal_claim"] and state["mode"] == "exploratory"
        model = make_model(state["method"], state["feature_names"], state["feature_groups"], state["mean"], state["std"])
        model.load_state_dict(state["model"])
        assert sha(result["checkpoint"]) == result["checkpoint_sha256"]
        states.append(result["checkpoint_sha256"])
    assert len(set(states)) == 2
    for e in cohort["episodes"]:
        e["label"] = -1  # response mode never treats U as a negative outcome
    cohort_path.write_text(json.dumps(cohort))
    args.output = str(tmp_path / "response")
    args.mode = "response"
    args.methods = ["R2-P"]
    result = train(args)["selected"][0]
    assert result["actual_updates"] == dict(classification=0, response=2, optimizer=2)


def test_actual_v4_pipeline_when_collector_is_ready(tmp_path):
    """Uses only the collector's real cohort; never creates labels or native runs."""
    root = Path(__file__).resolve().parents[1]
    cohort_path = root / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/cohort.json"
    if not cohort_path.exists():
        pytest.skip("Actual V4 cohort not yet published by collector")
    cohort = json.loads(cohort_path.read_bytes())
    available = [e for e in cohort["episodes"] if e["split"] == "train" and not e.get("disabled_reason")]
    if not available:
        pytest.skip("No actual V4 Train histories yet")
    mode = "exploratory" if any(e["label"] >= 0 for e in available) else "response"
    args = parser().parse_args(["--cohort", str(cohort_path), "--output", str(tmp_path / "actual_v4_check"),
                               "--mode", mode, "--epochs", "1", "--seeds", "50900", "--methods", "R2"])
    result = train(args)
    assert result["cohort_sha256"] == sha(cohort_path)
    assert result["actual_completed_fits"] == 1
    assert result["device"] == "cpu"
    assert result["test_calibration_confirmation_histories_opened"] is False
    print("ACTUAL_V4_PIPELINE", json.dumps(dict(protocols=cohort["protocol_versions"], mode=mode,
          train_histories=result["train_histories"], actual_updates=result["selected"][0]["actual_updates"],
          causal_checks=result["selected"][0]["causal_checks"])))
