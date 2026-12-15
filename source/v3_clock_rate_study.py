"""Rebuild legal causal features at 50 Hz from verified 200 Hz streams."""
from collections import defaultdict
from pathlib import Path
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from sim5090_core_v4_dataset import load_chunks
from sim5090_core_v4_online import CausalFeatureStream
from sim5090_falcon_foundation import ArmKinematics
from sim5090_expa_v2_models import CoreV4Memory
from v3_features import read, write, sha
from v3_manifest import table
from v3_train import EPOCHS, SEED, matched, normalization


def rebuild_50hz(rows, names, groups, kinematics):
    data, stamps, steps, phases, sources, failures = {}, {}, {}, {}, {}, {}
    for row in rows:
        if not row.get("usable"):
            continue
        name = row["id"]
        try:
            run = Path(row["raw"])
            if not run.is_absolute():
                run = Path(__file__).resolve().parents[2] / run
            history = row["history"]
            index_path = Path(history["source_legal_index"]["path"])
            if not index_path.is_absolute():
                index_path = Path(__file__).resolve().parents[2] / index_path
            if sha(index_path) != history["source_legal_index"]["sha256"]:
                raise ValueError("LEGAL_INDEX_HASH_MISMATCH")
            index, raw, evidence = load_chunks(run, "legal_proprio_200hz")
            if int(raw["step"][-1]) < int(history["cutoff_step"]):
                raise ValueError("LEGAL_STREAM_SHORTER_THAN_RECORDED_CUTOFF")
            core = read(run / "core_trial_result.json")
            if int(core["observation_cutoff_step"]) != int(history["cutoff_step"]):
                raise ValueError("OBSERVATION_CUTOFF_MISMATCH")
            keep = (raw["step"] <= history["cutoff_step"]) & np.isin(raw["phase"], ("ADVANCE", "HOLD"))
            active = np.flatnonzero(keep)
            if not len(active) or np.any(np.diff(raw["step"][active]) != 1):
                raise ValueError("LEGAL_CAUSAL_PREFIX_GAP")
            config = read(run / "run_config.json")
            protocol_path = Path(config["standing_protocol"])
            if not protocol_path.is_absolute():
                protocol_path = Path(__file__).resolve().parents[2] / protocol_path
            protocol = read(protocol_path)
            encoder = CausalFeatureStream(
                names, groups, index["joint_names"], kinematics,
                {"fixed_tip_offsets_m": protocol["fixed_tip_offsets_m"]},
                sample_period_steps=4)
            out, out_time, out_step, out_phase = [], [], [], []
            for i in active:
                sample = {key: raw[key][i] for key in (
                    "step", "time", "phase", "own_pose", "fk", "q", "qdot", "q_cmd",
                    "upper_ref", "imu_ang_vel", "gravity", "own_velocity", "own_height",
                    "base_command", "candidate", "valid", "effort", "planned_upper")}
                vector = encoder.observe(sample)
                if vector is not None:
                    out.append(vector)
                    out_time.append(float(raw["time"][i]))
                    out_step.append(int(raw["step"][i]))
                    out_phase.append(str(raw["phase"][i]))
            if not out:
                raise ValueError("NO_50HZ_CAUSAL_SAMPLES")
            if len(out_time) > 1 and not np.allclose(np.diff(out_time), .02, atol=1.e-7, rtol=0):
                raise ValueError("REBUILT_CLOCK_GAP")
            data[name] = torch.from_numpy(np.asarray(out, dtype=np.float32))
            stamps[name] = np.asarray(out_time, dtype=np.float64)
            steps[name] = np.asarray(out_step, dtype=np.int64)
            phases[name] = np.asarray(out_phase)
            sources[name] = dict(observations_sha256=history["observations_sha256"],
                legal_index_sha256=history["source_legal_index"]["sha256"],
                legal_chunk_sources=evidence, cutoff_step=int(history["cutoff_step"]))
        except (OSError, KeyError, ValueError, IndexError) as error:
            failures[name] = f"{type(error).__name__}:{error}"
    return data, stamps, steps, phases, sources, failures


def batches(data, pairs, split):
    by_length = defaultdict(list)
    for pair in pairs:
        if pair["split"] == split:
            by_length[pair["frame"] + 1].append(pair)
    for length, items in sorted(by_length.items()):
        x = torch.stack([data[item[key]][:length] for item in items
                         for key in ("blocked", "passed")])
        y = torch.tensor([0., 1.] * len(items))
        yield x, y, items


def paired_50hz(data, stamps, pairs20):
    groups = defaultdict(list)
    for pair in pairs20:
        key = (pair["split"], pair["family"], pair["blocked"], pair["passed"],
               pair.get("comparison", "same_outer"))
        groups[key].append(pair["stamp"])
    result = []
    for (split, family, blocked, passed, comparison), references in groups.items():
        if blocked not in data or passed not in data:
            continue
        left, right = stamps[blocked], stamps[passed]
        common, left_idx, right_idx = np.intersect1d(left, right, assume_unique=True,
                                                     return_indices=True)
        floor = min(references)
        use = np.flatnonzero(common >= floor - 1.e-7)
        for j in use:
            if left_idx[j] != right_idx[j]:
                continue
            result.append(dict(split=split, family=family, blocked=blocked, passed=passed,
                               comparison=comparison, frame=int(left_idx[j]),
                               blocked_frame=int(left_idx[j]), passed_frame=int(right_idx[j]),
                               stamp=float(common[j])))
    return result


def train_method(method, dt, data, pairs, names, groups, destination):
    destination.mkdir(parents=True, exist_ok=False)
    train_bins = list(batches(data, pairs, "train"))
    validation_bins = list(batches(data, pairs, "validation"))
    if not train_bins or not validation_bins:
        raise RuntimeError(f"No matched 50 Hz {method} Train/Validation batches")
    mean, std = normalization([x for batch, _, _ in train_bins for x in batch], names, groups)
    torch.manual_seed(SEED)
    net = CoreV4Memory(names, groups, mean, std, memory=(method == "R2-M"),
                       prediction=False, sample_dt=dt).cpu()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1.e-4)

    def loss_for(bins):
        terms = []
        for x, y, _ in bins:
            output = net(x, torch.full((len(x),), x.shape[1], dtype=torch.long))
            terms.append(F.binary_cross_entropy_with_logits(output["logit"][:, -1], y,
                                                               reduction="none"))
        return torch.cat(terms).mean()

    curve = []
    for epoch in range(EPOCHS + 1):
        if epoch:
            net.train()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(train_bins)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            curve.append(dict(epoch=epoch, train_BCE=float(loss_for(train_bins)),
                              validation_BCE=float(loss_for(validation_bins))))
    checkpoint = destination / "checkpoint.pt"
    torch.save(dict(model=net.state_dict(), method=method, feature_names=names,
                    feature_groups=groups, mean=mean, std=std, sample_dt=dt,
                    seed=SEED, epochs=EPOCHS, scope="DEVELOPMENT_ONLY_NO_POLICY"), checkpoint)
    return net, curve, mean, std, train_bins, validation_bins, checkpoint


def stream(net, sequence):
    state, scores = None, []
    with torch.inference_mode():
        for frame in sequence:
            out, state = net.step(frame.reshape(1, 1, -1), state)
            scores.append(float(out["p_trav"][0, -1]))
    return np.asarray(scores)


def main(manifest, destination, histories_only=False):
    started = time.perf_counter()
    torch.set_num_threads(1)
    source = read(manifest)
    rows = source["attempts"]
    data20, _, pairs20, (names, groups) = matched(rows)
    usable = {row["id"]: row for row in rows if row.get("usable")}
    from sim5090_core_v4_dataset import read as dataset_read
    from recovery_launcher import ROOT
    bank = dataset_read(ROOT / "outputs/recovery/inputs/bank.json")
    data50, stamps50, steps50, phases50, sources, failures = rebuild_50hz(
        list(usable.values()), names, groups, ArmKinematics(bank["urdf"]))
    pairs50 = paired_50hz(data50, stamps50, pairs20)
    if histories_only:
        destination.mkdir(parents=True, exist_ok=True)
    else:
        destination.mkdir(parents=True, exist_ok=False)
    history_dir = destination / "histories_50hz"
    history_dir.mkdir(parents=True, exist_ok=histories_only)
    artifacts = []
    for name, sequence in data50.items():
        path = history_dir / f"{name}.npz"
        content = dict(observations=sequence.numpy(), timestamps=stamps50[name],
                       physics_steps=steps50[name], phase=phases50[name],
                       feature_names=np.asarray(names), feature_groups=np.asarray(groups))
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if set(saved.files) != set(content) or any(not np.array_equal(saved[key], value)
                                                           for key, value in content.items()):
                    raise ValueError(f"REFUSE_REPLACE_CHANGED_50HZ_HISTORY:{name}")
        else:
            with path.open("xb") as handle:
                np.savez_compressed(handle, **content)
        artifacts.append(dict(episode_id=name, path=str(path), sha256=sha(path),
                              samples=len(sequence), source=sources[name]))
    history_index = history_dir / "index.json"
    write(history_index, dict(schema="COUPLED_V3_LEGAL_CAUSAL_50HZ_V1", formal=False,
        manifest_sha256=sha(manifest), feature_count=len(names), physical_stride_steps=4,
        episodes=artifacts, failures=failures))
    if histories_only:
        print(json.dumps(dict(histories=len(artifacts), failures=failures,
                              index_sha256=sha(history_index)), indent=2), flush=True)
        return
    decisions, trajectories, curves, summary, rule_rows = [], [], {}, {}, []
    persistence_frames = round(.10 / .02) + 1
    for method in ("R1-GRU", "R2-M"):
        net, curve, mean, std, train_bins, validation_bins, checkpoint = train_method(
            method, .02, data50, pairs50, names, groups, destination / method.replace("-", "_"))
        curves[method] = curve
        scores = {name: stream(net, sequence) for name, sequence in data50.items()}
        row_by_id = usable
        for name, sequence in scores.items():
            row = row_by_id[name]
            p = sequence
            first_change = next((i for i in range(1, len(p)) if abs(p[i] - p[0]) >= .05), None)
            candidate = None
            run = 0
            for i, probability in enumerate(p):
                run = run + 1 if probability <= .10 else 0
                if run >= persistence_frames:
                    candidate = i
                    break
            trial_path = Path(row["raw"]) / "core_trial_result.json"
            trial = read(trial_path)
            cutoff = int(trial["observation_cutoff_step"]) * .005
            stamp = stamps50[name]
            unload_time = min((float(event["time_s"]) for event in
                               trial.get("blocked_reference_events", [])
                               if event.get("reason") == "COUPLED_REFERENCE_UNLOAD"
                               and event.get("time_s") is not None), default=None)
            for i, probability in enumerate(p):
                trajectories.append(dict(episode_id=name, family_id=row["family"], split=row["split"],
                    label=row["reference"], method=method, frame=i, time_s=float(stamp[i]),
                    elapsed_s=float(stamp[i] - stamp[0]), p_trav=float(probability),
                    offline_contact_evidence_s=controlled_vote(row), governor_cutoff_s=cutoff))
            stop_time = None if candidate is None else float(stamp[candidate])
            actionable = stop_time is not None and stop_time + .02 <= cutoff
            decisions.append(dict(episode_id=name, family_id=row["family"], split=row["split"],
                label=row["reference"], method=method, rate_hz=50,
                probe_start_s=float(stamp[0]), first_score_change_005_s=(
                    None if first_change is None else float(stamp[first_change])),
                independent_offline_evidence_s=controlled_vote(row),
                physical_evidence_elapsed_s=(None if controlled_vote(row) is None else
                                              float(controlled_vote(row) - stamp[0])),
                first_early_block_candidate_s=stop_time, candidate_actionable_before_governor=actionable,
                last_legal_input_s=float(stamp[-1]), governor_cutoff_s=cutoff,
                governor_unload_s=unload_time,
                protective_governor_preempted=(not actionable and unload_time is not None
                                               and unload_time <= cutoff + 1.e-7),
                counterfactual_next_control_update_s=(None if stop_time is None else stop_time + .02),
                p_trav_last=float(p[-1]), full_budget_proxy_P=bool(p[-1] >= .5),
                decision=("B" if actionable else None),
                decision_status=("DEVELOPMENT_EARLY_BLOCK_UNCALIBRATED" if actionable else "UNDECIDED"),
                sequence_length_frames=len(p)))
        if method == "R2-M":
            from sim5090_core_rules import CoreRules, DEFAULT as RULE_DEFAULT
            for name, sequence in data50.items():
                row = usable[name]
                rule = CoreRules(names, kind="E2", window=.3, thresholds=RULE_DEFAULT)
                run, first, first_hold = 0, None, None
                for i, vector in enumerate(sequence):
                    out = rule.observe(float(stamps50[name][i] - stamps50[name][0]), vector, "ADVANCE")
                    if first_hold is None and out["action"] == "HOLD":
                        first_hold = float(stamps50[name][i])
                    blocked = all(out["votes"][side]["state"] == "BLOCKED_EVIDENCE"
                                  for side in ("left", "right"))
                    run = run + 1 if blocked else 0
                    if first is None and run >= persistence_frames:
                        first = float(stamps50[name][i]) - .10
                trial = read(Path(row["raw"]) / "core_trial_result.json")
                cutoff = int(trial["observation_cutoff_step"]) * .005
                unload_time = min((float(event["time_s"]) for event in
                                   trial.get("blocked_reference_events", [])
                                   if event.get("reason") == "COUPLED_REFERENCE_UNLOAD"
                                   and event.get("time_s") is not None), default=None)
                actionable = first is not None and first + .02 <= cutoff
                rule_rows.append(dict(episode_id=name, family_id=row["family"], split=row["split"],
                    label=row["reference"], method="Fixed-E2-STALL", rate_hz=50,
                    first_fixed_rule_hold_s=first_hold, first_early_block_candidate_s=first,
                    governor_cutoff_s=cutoff, governor_unload_s=unload_time,
                    protective_governor_preempted=(not actionable and unload_time is not None
                                                   and unload_time <= cutoff + 1.e-7),
                    decision="B" if actionable else None,
                    decision_status="DEVELOPMENT_EARLY_BLOCK_UNCALIBRATED" if actionable else "UNDECIDED",
                    persistence_physical_s=.10))
        summary[method] = dict(train_BCE_initial=curve[0]["train_BCE"],
            train_BCE_final=curve[-1]["train_BCE"], validation_BCE_initial=curve[0]["validation_BCE"],
            validation_BCE_final=curve[-1]["validation_BCE"],
            train_matched_clocks=sum(len(b[2]) for b in train_bins),
            validation_matched_clocks=sum(len(b[2]) for b in validation_bins),
            train_histories=sorted({p[key] for p in pairs50 if p["split"] == "train"
                                     for key in ("blocked", "passed")}),
            validation_histories=sorted({p[key] for p in pairs50 if p["split"] == "validation"
                                          for key in ("blocked", "passed")}),
            checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint))
    table(destination / "loss.csv", [dict(method=m, **item) for m, curve in curves.items()
                                       for item in curve])
    table(destination / "episode_decisions.csv", decisions + rule_rows)
    table(destination / "equal_time_pairs.csv", pairs50)
    table(destination / "score_trajectories.csv", trajectories)
    result = dict(schema="COUPLED_V3_CAUSAL_CLOCK_RATE_STUDY_V1", formal=False,
        manifest=str(manifest), manifest_sha256=sha(manifest), rate_hz=50,
        physical_sample_stride_steps=4, input="200Hz legal articulation/proprioception; no duplication/interpolation",
        elapsed_s=time.perf_counter() - started, usable_histories_20hz=len(data20),
        histories_rebuilt_50hz=len(data50), families_50hz=len({usable[k]["family"] for k in data50}),
        labels_50hz={label: sum(usable[k]["reference"] == label for k in data50) for label in ("P", "B")},
        failed_rebuild=failures, history_artifact_index=str(history_index),
        history_artifact_index_sha256=sha(history_index), matched=summary,
        model_comparison=decisions + rule_rows,
        model_scope="DEVELOPMENT_ONLY_UNCALIBRATED_NO_CONTROL")
    write(destination / "summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "model_comparison"}, indent=2), flush=True)


def controlled_vote(row):
    interaction = row.get("interaction", {})
    keys = ("first_2mm_s", "first_contact_band_s") if row["reference"] == "B" else (
        "first_10mm_s", "first_bilateral_s")
    times = [interaction.get(key) for key in keys]
    times.extend(interaction.get("first_near") or [])
    return min((float(value) for value in times if value is not None), default=None)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--histories-only", action="store_true")
    args = parser.parse_args()
    main(args.manifest, args.destination, args.histories_only)
