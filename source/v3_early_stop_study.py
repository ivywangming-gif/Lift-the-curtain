"""Full-sequence, family-split GRU/R2-M and fixed-rule development comparison."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from sim5090_core_rules import CoreRules, DEFAULT as RULE_DEFAULT
from sim5090_expa_v2_models import CoreV4Memory
from v3_features import read, write, sha
from v3_train import SEED, EPOCHS, batches, matched, normalization, stream as causal_stream
from v3_manifest import table


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def fit_gru(train_bins, validation_bins, names, groups, mean, std, destination):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    net = CoreV4Memory(names, groups, mean, std, memory=False, prediction=False).cpu()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1.e-4)

    def evaluate(bins):
        losses = []
        for x, y, _ in bins:
            out = net(x, torch.full((len(x),), x.shape[1], dtype=torch.long))
            losses.append(F.binary_cross_entropy_with_logits(out['logit'][:, -1], y, reduction='none'))
        return torch.cat(losses).mean()

    curve = []
    for epoch in range(EPOCHS + 1):
        if epoch:
            net.train()
            optimizer.zero_grad(set_to_none=True)
            loss = evaluate(train_bins)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            curve.append(dict(epoch=epoch, train_BCE=float(evaluate(train_bins)),
                              validation_BCE=float(evaluate(validation_bins))))
    destination.mkdir(parents=True, exist_ok=False)
    checkpoint = destination / 'gru_dev.pt'
    torch.save(dict(model=net.state_dict(), method='R1-GRU', feature_names=names,
                    feature_groups=groups, mean=mean, std=std, seed=SEED, epochs=EPOCHS,
                    training_scope='DEVELOPMENT_ONLY_NO_POLICY',
                    source_model='CoreV4Memory encoder without StageMemory'),
               checkpoint)
    return net, curve, sha(checkpoint)


def controlled_vote(row):
    interaction = row.get('interaction', {})
    if row['reference'] == 'B':
        times = [interaction.get('first_2mm_s'), interaction.get('first_contact_band_s'),
                 *(interaction.get('first_near') or [])]
    else:
        times = [interaction.get('first_10mm_s'), interaction.get('first_bilateral_s'),
                 *(interaction.get('first_near') or [])]
    return min((float(value) for value in times if value is not None), default=None)


def online_candidate(probabilities, threshold=.10, persistence=3):
    run = 0
    for index, probability in enumerate(probabilities):
        run = run + 1 if probability <= threshold else 0
        if run >= persistence:
            return index, 'EARLY_BLOCKED'
    return None, None


def confusion(rows):
    result = dict(TP=0, TN=0, FP=0, FN=0, UNDECIDED=0, INVALID=0, PROTECTIVE_UNLOAD=0)
    for item in rows:
        if item.get('technical_invalid'):
            result['INVALID'] += 1
        elif item.get('protective_governor_preempted'):
            result['PROTECTIVE_UNLOAD'] += 1
        elif item.get('decision') is None:
            result['UNDECIDED'] += 1
        elif item['label'] == 'P' and item['decision'] == 'P':
            result['TP'] += 1
        elif item['label'] == 'B' and item['decision'] == 'B':
            result['TN'] += 1
        elif item['label'] == 'B':
            result['FP'] += 1
        else:
            result['FN'] += 1
    return result


def run(manifest, model_checkpoint, destination):
    torch.set_num_threads(1)
    destination.mkdir(parents=True, exist_ok=False)
    value = read(manifest)
    rows = value['attempts']
    data, times, pairs, (names, groups) = matched(rows)
    train_bins = list(batches(data, pairs, 'train'))
    validation_bins = list(batches(data, pairs, 'validation'))
    if not train_bins or not validation_bins:
        raise RuntimeError('GRU comparison requires disjoint Train and Validation pairs')
    mean, std = normalization([x for batch, _, _ in train_bins for x in batch], names, groups)
    gru, gru_curve, gru_sha = fit_gru(train_bins, validation_bins, names, groups, mean, std, destination / 'gru')

    saved = torch.load(model_checkpoint, map_location='cpu', weights_only=True)
    require_hash = saved.get('manifest_sha256')
    if require_hash is None:
        raise ValueError('R2-M checkpoint has no manifest identity')
    r2m = CoreV4Memory(names, groups, saved['mean'], saved['std'], memory=True, prediction=False)
    r2m.load_state_dict(saved['model'])
    r2m.eval()

    with torch.inference_mode():
        r2m_pred = {key: causal_stream(r2m, sequence) for key, sequence in data.items()}
        gru_pred = {}
        for key, sequence in data.items():
            state, scores = None, []
            for frame in sequence:
                out, state = gru.step(frame.reshape(1, 1, -1), state)
                scores.append(float(out['p_trav'][0, -1]))
            gru_pred[key] = np.asarray(scores)

    paired_response = {method: {} for method in ('R2-M', 'R1-GRU')}
    for pair in pairs:
        left, right = pair['passed'], pair['blocked']
        if left not in data or right not in data:
            continue
        at = int(pair['frame'])
        for method, predictions in (('R2-M', r2m_pred), ('R1-GRU', gru_pred)):
            current = abs(float(predictions[left][at]) - float(predictions[right][at]))
            key = (method, pair['split'], pair['family'], left, right)
            prior = paired_response[method].get(key)
            if prior is None and current >= .05:
                paired_response[method][key] = float(times[left][at])

    row_map = {row['id']: row for row in rows if row.get('usable')}
    physical_labels = {}
    split_by_family = {}
    family_reuse = {}
    timelines, episodes = [], []
    for name, sequence in data.items():
        row = row_map[name]
        timestamps = np.asarray(times[name])
        start = float(timestamps[0])
        cutoff = float(row['history']['cutoff_s'])
        if len(timestamps) > 1 and not np.allclose(np.diff(timestamps), .05, atol=1.e-7, rtol=0):
            raise ValueError(f'Non-causal timing: {name}')
        family = row['family']
        split = row['split']
        split_by_family.setdefault(family, split)
        if split_by_family[family] != split:
            raise ValueError(f'Family split leakage: {family}')
        evidence = controlled_vote(row)
        native_raw = Path(row['raw'])
        raw_dir = native_raw if native_raw.is_absolute() else Path(__file__).resolve().parents[2] / native_raw
        native = read(raw_dir / 'ordinary_skill_result.json')
        trial_path = raw_dir / 'core_trial_result.json'
        trial = read(trial_path) if trial_path.is_file() else {}
        cutoff_event = row.get('blocked_reference_events') or trial.get('blocked_reference_events') or []
        governor_votes = cutoff_event
        cutoff_step = row.get('observation_cutoff_step') or trial.get('observation_cutoff_step')
        governor_stop = None if cutoff_step is None else int(cutoff_step) * .005
        if governor_stop is None:
            governor_stop = float(timestamps[-1])
        elapsed = timestamps - start
        evidence_elapsed = None if evidence is None else max(0., evidence - start)
        model_rows = {}
        rules = CoreRules(names, kind='E2', window=.3, thresholds=RULE_DEFAULT)
        first_rule_hold = None
        blocked_rule_run = 0
        rule_early_block_time = None
        previous_rule_action = None
        for idx, (timestamp, vector, r2_score, gru_score) in enumerate(
                zip(timestamps, sequence, r2m_pred[name], gru_pred[name])):
            rule = rules.observe(float(timestamp - start), vector, 'ADVANCE')
            if rule['action'] == 'HOLD' and previous_rule_action != 'HOLD':
                first_rule_hold = float(timestamp)
            both_blocked = all(rule['votes'][side]['state'] == 'BLOCKED_EVIDENCE'
                               for side in ('left', 'right'))
            blocked_rule_run = blocked_rule_run + 1 if both_blocked else 0
            if rule_early_block_time is None and blocked_rule_run >= 3:
                rule_early_block_time = float(timestamp) - .1
            previous_rule_action = rule['action']
            common = dict(episode_id=name, family_id=family, split=split,
                          label=row['reference'], probe_start_s=start, elapsed_s=float(elapsed[idx]),
                          physical_time_s=float(timestamp), input_schema=row['history']['schema'],
                          offline_contact_evidence_s=evidence, offline_contact_evidence_elapsed_s=evidence_elapsed,
                          independent_reference_full_passage_step=(row.get('proof') or {}).get('first_passage', {}).get('step'),
                          first_reference_motor_hold_s=(governor_votes[0].get('time_s') if governor_votes else None),
                          governor_stop_s=governor_stop, last_causal_input_s=float(timestamps[-1]),
                          r2m_p_trav=float(r2_score), gru_p_trav=float(gru_score),
                          rule_action=rule['action'],
                          rule_left_state=rule['votes']['left']['state'],
                          rule_right_state=rule['votes']['right']['state'])
            timelines.append(common)
            for method, score in (('R2-M', r2_score), ('R1-GRU', gru_score)):
                model_rows.setdefault(method, []).append(float(score))
        for method, scores in model_rows.items():
            early_index, early_kind = online_candidate(scores)
            early_time = None if early_index is None else float(timestamps[early_index])
            first_score_shift = next((i for i in range(1, len(scores))
                                      if abs(scores[i] - scores[0]) >= .05), None)
            pair_times = [value for key, value in paired_response[method].items()
                          if key[:3] == (method, split, family) and name in key[3:5] and value is not None]
            first_paired_gap = min(pair_times, default=None)
            budget_score = scores[-1]
            applied_block_time = (early_time if early_time is not None and early_time + .02 <= governor_stop else None)
            decision = 'B' if applied_block_time is not None else None
            opportunity = None if evidence is None else max(0., governor_stop - evidence)
            unload_time = min((float(event['time_s']) for event in governor_votes
                               if event.get('reason') == 'COUPLED_REFERENCE_UNLOAD'
                               and event.get('time_s') is not None), default=None)
            protective = bool(applied_block_time is None and unload_time is not None
                              and unload_time <= governor_stop + 1.e-7)
            episodes.append(dict(episode_id=name, family_id=family, split=split, label=row['reference'],
                method=method, probe_start_s=start, physical_evidence_s=evidence,
                physical_evidence_elapsed_s=evidence_elapsed, governor_stop_s=governor_stop,
                first_legal_model_output_s=float(timestamps[0]),
                first_model_score_shift_005_s=(None if first_score_shift is None else
                                               float(timestamps[first_score_shift])),
                first_paired_P_score_gap_005_s=first_paired_gap,
                first_rule_hold_s=first_rule_hold, first_model_early_block_s=early_time,
                last_causal_input_s=float(timestamps[-1]), last_probability=float(budget_score),
                full_budget_decision_proxy=('P' if budget_score >= .5 else 'B'),
                decision=decision, online_decision_time_s=applied_block_time,
                active_stop_response_time_s=None, earliest_counterfactual_stop_time_s=early_time,
                stop_opportunity_after_evidence_s=opportunity,
                protective_governor_preempted=protective,
                technical_invalid=bool(row.get('audit_error') or row.get('outcome') == 'TECHNICAL_INCOMPLETE'),
                decision_source=('EARLY_BLOCK_THRESHOLD_UNCALIBRATED' if applied_block_time is not None else
                                 'NO_DECISION_BEFORE_GOVERNOR_OR_TASK_CUTOFF'),
                inference_wall_ms_p50=None, inference_wall_ms_p95=None,
                unload_time_s=unload_time,
                command_application_latency='Not measured in offline replay; requires Native shadow observer',
                sequence_length_frames=len(scores)))
        final_rule = rules.finalize()['decision']
        applied_rule_block_time = (rule_early_block_time if rule_early_block_time is not None
                                   and rule_early_block_time + .02 <= governor_stop else None)
        rule_decision = 'B' if applied_rule_block_time is not None else None
        episodes.append(dict(episode_id=name, family_id=family, split=split, label=row['reference'],
            method='Fixed-E2-STALL', probe_start_s=start, physical_evidence_s=evidence,
            physical_evidence_elapsed_s=evidence_elapsed, governor_stop_s=governor_stop,
            first_rule_hold_s=first_rule_hold, first_model_early_block_s=None,
            first_rule_early_block_s=rule_early_block_time, last_causal_input_s=float(timestamps[-1]),
            last_probability=None, full_budget_decision_proxy=final_rule,
            decision=rule_decision, online_decision_time_s=applied_rule_block_time, active_stop_response_time_s=None,
            earliest_counterfactual_stop_time_s=applied_rule_block_time,
            stop_opportunity_after_evidence_s=None if evidence is None else max(0.,governor_stop-evidence),
            protective_governor_preempted=bool(applied_rule_block_time is None and governor_votes and
                                                float(governor_votes[0]['time_s']) <= governor_stop),
            technical_invalid=bool(row.get('audit_error') or row.get('outcome') == 'TECHNICAL_INCOMPLETE'),
            decision_source=('FIXED_E2_STALL_UNCALIBRATED' if applied_rule_block_time is not None else
                             'NO_DECISION_BEFORE_GOVERNOR_OR_TASK_CUTOFF'), inference_wall_ms_p50=None,
            inference_wall_ms_p95=None, command_application_latency='Not applied; offline causal replay',
            sequence_length_frames=len(sequence)))
    summary = {}
    for method in ('R2-M', 'R1-GRU', 'Fixed-E2-STALL'):
        rows_for_method = [row for row in episodes if row['method'] == method]
        summary[method] = dict(
            all_history_decisions=confusion([row for row in rows_for_method if row['split'] in ('train', 'validation')]),
            validation_only=confusion([row for row in rows_for_method if row['split'] == 'validation']),
            decision_protocol='At every actual 20Hz update: block after 3 consecutive P<=0.10 only if a following control update precedes governor cutoff; early PASS disabled. Full-budget probabilities are diagnostics, not actuated decisions.',
            candidate_thresholds_uncalibrated=True,
        )
    per_split = {
        split: dict(histories=len({r['episode_id'] for r in episodes if r['split'] == split}),
                    families=sorted({r['family_id'] for r in episodes if r['split'] == split}))
        for split in ('train', 'validation')
    }
    report = dict(schema='V3_FULL_CAUSAL_EARLY_STOP_STUDY_V1', formal=False,
        lineage_manifest=str(manifest), lineage_manifest_sha256=sha(manifest),
        source_r2m_checkpoint=str(model_checkpoint), source_r2m_checkpoint_sha256=sha(model_checkpoint),
        gru_checkpoint_sha256=gru_sha, scope='DEVELOPMENT_ONLY_UNCALIBRATED_NO_MODEL_CONTROL',
        split=per_split, matched_training_windows=len(train_bins), matched_validation_windows=len(validation_bins),
        gru_loss=gru_curve, labels=summary, episodes=episodes,
        timing_notes=dict(r2m='Per-update inference timings not preserved in the checkpoint replay; new Native shadow runs measure them.',
            command_application='Offline replay has no command path. A decision could first be applied on the next controller update; native controller timing remains unmeasured.',
            physical_truth='Offline geometry timestamps annotate only and never enter legal observation or model features.',
            full_sequence='All available contiguous causal inputs are scored, not only post-hoc selected contact windows.',
            last_frame_selection='Fixed frame-32 summaries are not pooled as full-episode accuracy; short histories are retained in the full sequence score.'))
    output = destination / 'timeline.json'
    write(output, json_safe(report))
    table(destination / 'timeline.csv', timelines)
    table(destination / 'episode_decisions.csv', episodes)
    with (destination / 'gru_loss.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(gru_curve[0]))
        writer.writeheader()
        writer.writerows(gru_curve)
    print(json.dumps(dict(episodes=len(episodes), families=per_split, decisions=summary,
                          r2m_checkpoint_sha256=sha(model_checkpoint), gru_checkpoint_sha256=gru_sha),
                     indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('r2m_checkpoint', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    run(args.manifest, args.r2m_checkpoint, args.destination)
