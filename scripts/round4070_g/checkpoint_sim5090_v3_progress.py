"""Refresh the resumable SIM5090 V3 experiment-state checkpoint."""
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys

from run_sim5090_v1 import ROOT, read, sha, write
from build_sim5090_v3_scene56_video_index import build as build_scene_index, CSV_PATH, HTML_PATH, MD_PATH, merge_natural_outcome

OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v3"
MATRIX = ROOT / "research/round4070_comprehensive_traversability/BIMANUAL_V1_SCENE_MATRIX.csv"
ISAAC_PYTHON = "/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python"
USD_LIB = "/home/ivy/miniconda3/envs/falcon_isaaclab/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311"


def _candidate_scenes():
    import csv
    with MATRIX.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("category") != "LEGACY_REFERENCE"]
    if len(rows) != 56:
        raise RuntimeError(f"Expected 56 matrix candidates, found {len(rows)}")
    return rows


def _git_value(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def build():
    scenes = _candidate_scenes()
    ready = [row["bimanual_scene_id"] for row in scenes if row.get("dynamic_builder_status") == "BUILDER_READY"]
    queues = []
    queue_attempts = []
    for path in sorted((OUT / "queues").glob("*/state.json")):
        state = read(path)
        queues.append({"queue_name": state.get("queue_name"), "status": state.get("status"),
            "mode": state.get("mode"), "active": state.get("active"),
            "remaining": state.get("remaining", []), "path": str(path.relative_to(ROOT)),
            "sha256": sha(path)})
        for attempt in state.get("completed", []):
            if attempt.get("raw_path"):
                queue_attempts.append(attempt)
    attempts_by_run_id = {attempt.get("run_id"): attempt for attempt in queue_attempts
        if attempt.get("run_id")}

    run_summaries = []
    for summary_path in sorted((OUT / "raw").glob("*/summary.json")):
        run = summary_path.parent
        summary = read(summary_path)
        config = read(run / "run_config.json") if (run / "run_config.json").exists() else {}
        labels_path = run / "episode_labels_paired_v1.json"
        label_audit = read(labels_path) if labels_path.exists() else {}
        labels = label_audit.get("labels")
        contacts = sum(int(summary.get(key, 0) or 0) for key in (
            "native_body_obstacle_contact_samples", "native_tensor_hand_contact_samples",
            "mechanical_hand_contact_samples", "native_obstacle_contact_count",
            "deformable_contact_report_count"))
        paired_path = run / "paired_execution.json"
        paired = read(paired_path) if paired_path.exists() else {}
        followup_steps = sum(int(branch.get("actual_physics_steps", 0) or 0)
            for branch in paired.get("branches", {}).values())
        queue_attempt = attempts_by_run_id.get(run.name, {})
        run_summaries.append({
            "run_id": run.name,
            "scene_id": config.get("scene_id"),
            "motion_profile": config.get("motion_profile"),
            "isaac_launch_attempted": True,
            "mode": queue_attempt.get("mode", config.get("mode", "unknown")),
            "status": summary.get("status"),
            "process_return_code": queue_attempt.get("return_code"),
            "timed_out": queue_attempt.get("timed_out", False),
            "hard_stop": summary.get("hard_stop"),
            "stop_reason": summary.get("coordinated_stop_reason"),
            "physics_steps_primary": summary.get("actual_physics_steps", 0),
            "physics_steps_followup_branches": followup_steps,
            "physics_steps_reported_total": int(summary.get("actual_physics_steps", 0) or 0) + followup_steps,
            "native_contact_samples": contacts,
            "retract_verified": summary.get("retract_return_verified", False),
            "native_usd_reopen": summary.get("native_usd_reopen_status"),
            "labels": labels,
            "independently_audited_labels": bool(label_audit.get("source_hashes")),
            "raw_sha256": sha(run / "synchronized_bilateral_diagnostic.npz")
                if (run / "synchronized_bilateral_diagnostic.npz").exists() else None,
            "natural_pointgoal_completed": bool(summary.get("pointgoal_completed")),
            "natural_path_result": summary.get("path_result"),
        })

    summarized_run_ids = {run["run_id"] for run in run_summaries}
    for attempt in attempts_by_run_id.values():
        run_id = attempt.get("run_id")
        if not run_id or run_id in summarized_run_ids:
            continue
        raw_path = ROOT / attempt["raw_path"]
        if (raw_path / "summary.json").exists():
            continue
        config_path = raw_path / "run_config.json"
        config = read(config_path) if config_path.exists() else {}
        raw_chunks = [path for path in (raw_path/'step_chunks').glob('*.npz') if not path.stem.endswith(('_cloth', '_scene'))]
        lower_bound = max((int(path.stem.split('_')[-1])+1 for path in raw_chunks), default=0)
        preflight_failed = not config_path.exists()
        return_code = attempt.get('return_code')
        native_crash = ((return_code is not None and return_code < 0)
                        or bool(attempt.get('debugger_intercepted_signal')))
        run_summaries.append({
            "run_id": run_id,
            "scene_id": config.get("scene_id"),
            "motion_profile": config.get("motion_profile"),
            "isaac_launch_attempted": not preflight_failed,
            "preserved_raw_step_lower_bound": lower_bound,
            "mode": attempt.get("mode", "unknown"),
            "status": "NATIVE_PROCESS_CRASH" if native_crash else attempt.get("status", "NO_SUMMARY"),
            "process_return_code": return_code,
            "debugger_intercepted_signal": attempt.get('debugger_intercepted_signal'),
            "timed_out": attempt.get("timed_out", False),
            "hard_stop": attempt.get("hard_stop"),
            "stop_reason": attempt.get("stop_reason"),
            "physics_steps_primary": 0 if preflight_failed else None,
            "physics_steps_followup_branches": None,
            "physics_steps_reported_total": 0 if preflight_failed else None,
            "native_contact_samples": 0,
            "retract_verified": False,
            "native_usd_reopen": attempt.get("native_usd_reopen_status"),
            "labels": None,
            "independently_audited_labels": False,
            "raw_sha256": None,
        })

    episodes = []
    for metadata_path in sorted((OUT / "dataset_v3").glob("*/metadata.json")):
        metadata = read(metadata_path)
        legacy_training_flag = bool(metadata.get("training_admitted", False))
        assigned_split = metadata.get("split") not in (
            None, "UNASSIGNED", "UNASSIGNED_CONFIGURATION_GROUP_SPLIT_REQUIRED")
        episodes.append({
            "run_id": metadata.get("run_id"),
            "scene_id": metadata.get("scene_id"),
            "labels": metadata.get("labels"),
            "independently_audited": metadata.get("independently_audited_labels", False),
            "outcome_supervision_eligible": metadata.get("outcome_supervision_eligible",
                metadata.get("training_admitted", False)),
            "training_admitted": bool(legacy_training_flag and assigned_split),
            "legacy_training_admission_metadata": legacy_training_flag and not assigned_split,
            "probe_physics_gate_status": metadata.get("probe_physics_gate_status"),
            "split": metadata.get("split"),
            "physical_configuration_id": metadata.get("physical_configuration_id"),
            "raw_sha256": metadata.get("source_sha256", {}).get("raw_npz"),
        })
    natural_histories = [read(path) for path in sorted(
        (OUT / 'natural_diagnostic_histories').glob('*/metadata.json'))]
    natural_outcome_states = []
    natural_outcome_rows = {}
    natural_candidate_attempts = {}
    for path in sorted((OUT/'continuations').glob('*/state.json'), key=lambda path: path.stat().st_mtime):
        state = read(path)
        if state.get('schema') != 'SIM5090_NATURAL_OUTCOME_REGRESSION_STATE_V1':
            continue
        natural_outcome_states.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path),
            status=state['status'], exact_resume_command=state.get('exact_resume_command'),
            evidence_only_without_execution_entry='exact_resume_command' not in state))
        for row in state.get('cohort', []):
            key = row['source_run']
            natural_outcome_rows[key] = merge_natural_outcome(natural_outcome_rows.get(key), row)
        for row in state.get('completed', []):
            # Different worker revisions can attempt the same parent/side.
            # Deduplicate resumed records of ONE raw run, never actual launches.
            attempt_identity = row.get('run_root') or row.get('raw_path')
            if attempt_identity is None:
                attempt_identity = (str(path.parent.relative_to(ROOT)), row['key'])
            natural_candidate_attempts[attempt_identity] = row
    eligible_natural = [row for row in natural_outcome_rows.values() if row.get('outcome_supervision_eligible')]
    audited_runs = [run for run in run_summaries if run.get("independently_audited_labels")]
    labels_count = {label: sum(1 for run in audited_runs
        if run.get("labels", {}).get("overall") in (label, "LABEL_UNKNOWN" if label == "UNKNOWN" else label))
        for label in ("PASSABLE", "BLOCKED", "UNKNOWN")}
    represented_scenes = {run["scene_id"] for run in run_summaries if run.get("scene_id")}
    missing_scenes = [scene for scene in ready if scene not in represented_scenes]

    video_dirs = []
    for folder_name in ("videos_v3", "videos_v3_models", "videos_v3_annotated", "videos_v4"):
        for path in sorted((OUT / folder_name).glob("*/video_quality.json")):
            quality = read(path)
            if (quality.get("status") == "PASS"
                    and all((path.parent / f"{view}.mp4").is_file()
                        for view in ("front", "side", "hand_closeup"))):
                run_id = quality.get("source_run") or quality.get("run_id") or path.parent.name
                scene_id = quality.get("scene_id")
                config_path = OUT / "raw" / run_id / "run_config.json"
                if not scene_id and config_path.exists():
                    scene_id = read(config_path).get("scene_id")
                if not scene_id:
                    continue
                video_dirs.append({"run_id": run_id, "scene_id": scene_id,
                    "path": str(path.parent.relative_to(ROOT)), "sha256": sha(path)})
    transfer_runs = []
    for path in sorted((OUT / "prefix_transfer_v2").glob("*/transfer_manifest.json")):
        transfer = read(path)
        transfer_runs.append({"run_id": transfer.get("run_id"), "status": transfer.get("status"),
            "prefix_count": transfer.get("sampled_prefix_count"),
            "path": str(path.parent.relative_to(ROOT)), "sha256": sha(path)})
    diagnostic_audits = []
    for path in sorted((OUT / "diagnostics").glob("*.json")):
        result = read(path)
        diagnostic_audits.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path),
            "schema": result.get("schema"), "status": result.get("status"),
            "sample_count": result.get("sample_count"),
            "broadphase_candidate_pair_count": result.get("broadphase_candidate_pair_count"),
            "exact_closed_intersection_count": result.get("exact_closed_intersection_count"),
            "minimum_candidate_face_plane_gap_lower_bound_m": result.get(
                "minimum_candidate_face_plane_gap_lower_bound_m")})

    # The owner stopped the fixed-stance collection workflow. Never advertise a new
    # fixed PROBE/RETRACT batch as the continuation command for natural exploration.
    next_command = (
        f"{ISAAC_PYTHON} scripts/round4070_g/run_sim5090_v3_queue.py "
        "--queue-name v4_natural_guard2_cloth --motion-profile natural_continuous_v4 "
        "--v4-arm-reference natural_chest --scenes BI_A01_BASIC_CLOTH --seeds 1 --max-jobs 1 "
        "--start-distance-m 5 --scene-plane-x 5.4 --approach-standoff-m .35 "
        "--approach-speed-mps .12 --continuous-speed-mps .08 --pointgoal-speed-mps .12 --timeout-s 660"
    )
    import shlex
    for natural_path in sorted((OUT / "queues").glob("v4_*/state.json"),
                               key=lambda path: path.stat().st_mtime, reverse=True):
        state = read(natural_path)
        parameters = state.get("execution_parameters")
        if not parameters or state.get("motion_profile") != "natural_continuous_v4":
            continue
        runner = ("run_sim5090_recorded_queue_v4.py"
                  if 'sim5090_g1_natural_recorded_v4.py' in state.get('source_sha256', {}) else
                  "run_sim5090_recorded_queue_v3.py"
                  if 'sim5090_g1_natural_recorded_v3.py' in state.get('source_sha256', {}) else
                  "run_sim5090_recorded_queue_v2.py"
                  if 'sim5090_g1_natural_recorded_v2.py' in state.get('source_sha256', {}) else
                  "run_sim5090_natural_queue.py"
                  if "sim5090_g1_continuous_no_asyncdump.py" in state.get("source_sha256", {})
                  else "run_sim5090_v3_queue.py")
        command = [ISAAC_PYTHON, "scripts/round4070_g/" + runner,
                   "--queue-name", state["queue_name"], "--scenes", *state["scenes"],
                   "--seeds", *map(str, state["seeds"])]
        for key, value in parameters.items():
            if value is None or value is False:
                continue
            command.append("--"+key.replace("_", "-"))
            if value is not True:
                command.append(str(value))
        command.extend(("--timeout-s", str(max(660., parameters.get("wall_time_limit_s", 480.)+200.))))
        if state.get('capture_v4_video'):
            command.extend(('--capture-v4-video', '--video-wall-limit-s', str(state['video_wall_limit_s'])))
        next_command = shlex.join(command)
        break
    scene_physics_command = None
    orchestrations = []
    for path in sorted((OUT / 'continuations').glob('*/state.json'), key=lambda item: item.stat().st_mtime):
        state = read(path)
        if state.get('schema') not in ('SIM5090_EMPTY_CONTROL_RECOVERY_STATE_V1',
                                       'SIM5090_RUNTIME_REPAIR_STATE_V1'):
            continue
        budget_path = path.parent / 'budget_registration_v1.json'
        budget = read(budget_path)
        current_sources = all((ROOT / name).exists() and sha(ROOT / name) == digest
                              for name, digest in budget.get('source_sha256', {}).items())
        orchestrations.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path),
            status=state['status'], sources_match=current_sources,
            exact_resume_command=state['exact_resume_command']))
        if current_sources and state['status'] not in ('SERIAL_BATCH_RETURNED_RESEARCH_NOT_COMPLETE',
                'GLOBAL_RESOURCE_STOP', 'PINNED_RECOVERY_SOURCE_CHANGED',
                'SOURCE_CHANGED', 'EXECUTOR_FAILURE_CHECKPOINT_RETAINED',
                'EXECUTOR_CONFIGURATION_FAILURE', 'NO_CONTACT_ACTION_REPAIR_REQUIRED',
                'DIAGNOSTIC_BATCH_FINISHED_SUPERVISION_AND_TRAINING_NOT_COMPLETE'):
            next_command = state['exact_resume_command']
    supervision_states = []
    for path in sorted((OUT / 'continuations').glob('*/state.json'), key=lambda item: item.stat().st_mtime):
        state = read(path)
        if state.get('schema') == 'SIM5090_NATURAL_SUPERVISION_CONTINUATION_V1':
            supervision_states.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path),
                status=state['status'], completed_scene_count=len(state.get('completed_scenes', [])),
                exact_resume_command=state['exact_resume_command']))
    priority_windows = []
    for path in sorted((OUT / 'continuations').glob('*priority_window/state.json'),
                       key=lambda item: item.stat().st_mtime):
        state = read(path)
        priority_windows.append(dict(state, path=str(path.relative_to(ROOT)), sha256=sha(path)))
    priority_window = priority_windows[-1] if priority_windows else None
    video_continuations = []
    for path in sorted((OUT / 'continuations').glob('*/state.json'),
                       key=lambda item: item.stat().st_mtime):
        state = read(path)
        if state.get('schema') == 'SIM5090_CAUSAL_REPRESENTATIVE_VIDEO_STATE_V1':
            video_continuations.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path),
                status=state['status'], source_run=state.get('source_run'),
                completed_video_count=sum(row['result'].get('status') == 'PASS'
                    for row in state.get('completed', [])),
                physics_launches=state['physics_launches'], physics_steps=state['physics_steps'],
                exact_resume_command=state['exact_resume_command']))
    held_path = OUT / 'continuations/v4_7_arms_held_outcomes/state.json'
    if held_path.exists():
        held = read(held_path)
        if held['status'] not in ('ARMS_HELD_BATCH_FINISHED_RESEARCH_NOT_COMPLETE',
                'GLOBAL_RESOURCE_STOP', 'PINNED_SOURCE_CHANGED', 'INTERRUPTED_RAW_PRESERVED'):
            next_command = held['exact_resume_command']
    density_execution = None
    density_path = OUT/'continuations/v4_16_natural_density_increment/state.json'
    if density_path.exists():
        density = read(density_path)
        density_budget_path = density_path.parent/'budget_registration_v1.json'
        density_budget = read(density_budget_path)
        sources_match = all((ROOT/name).exists() and sha(ROOT/name) == digest
            for name, digest in density_budget['source_sha256'].items())
        density_execution = dict(path=str(density_path.relative_to(ROOT)), sha256=sha(density_path),
            status=density['status'], sources_match=sources_match,
            completed_main_and_outcome_jobs=len(density.get('completed', [])),
            remaining_jobs=len(density.get('remaining', [])),
            budget_sha256=sha(density_budget_path),
            exact_resume_command=density['exact_resume_command'])
        if sources_match and density['status'] not in (
                'DENSITY_INCREMENT_RETURNED_RESEARCH_NOT_COMPLETE', 'GLOBAL_RESOURCE_STOP',
                'PINNED_SOURCE_CHANGED', 'PHYSICAL_CONFIG_CHANGED', 'EXECUTOR_RECOVERY_REQUIRED'):
            next_command = density['exact_resume_command']
    density_dataset = None
    density_data_path = OUT/'natural_density_dataset_v1/state.json'
    if density_data_path.exists():
        density_dataset = read(density_data_path)
        if sha(ROOT/density_dataset['cohort']) != density_dataset['cohort_sha256']:
            raise ValueError('Natural density dataset checkpoint integrity mismatch')
    coverage_execution = None
    coverage_path = OUT/'continuations/v4_17_coverage_predictive_memory/state.json'
    if coverage_path.exists():
        state = read(coverage_path)
        registration = read(coverage_path.parent/'budget_registration_v1.json')
        revision_path = coverage_path.parent/'execution_revision_v2.json'
        if revision_path.exists():
            registration = read(revision_path)
        matches = all(sha(ROOT/n) == h for n,h in registration['source_sha256'].items())
        coverage_execution = dict(path=str(coverage_path.relative_to(ROOT)), sha256=sha(coverage_path),
            status=state['status'], completed_jobs=len(state['completed']), remaining_jobs=len(state['remaining']),
            source_hashes_match=matches, exact_resume_command=state['exact_resume_command'])
        coverage_execution['guarded_resume_command'] = ISAAC_PYTHON+' scripts/round4070_g/resume_sim5090_coverage_memory.py'
        if matches:
            next_command = coverage_execution['guarded_resume_command']
    coverage_dataset = None
    coverage_data_path = OUT/'natural_coverage_dataset_v1/state.json'
    if coverage_data_path.exists():
        coverage_dataset = read(coverage_data_path)
        if sha(ROOT/coverage_dataset['cohort']) != coverage_dataset['cohort_sha256']:
            raise ValueError('Coverage cohort bytes changed')
    exploratory_learning = []
    predictive_learning = []
    for training_path in sorted((OUT/'natural_learning').glob('*/checkpoint.json')):
        training = read(training_path)
        manifest_path = training_path.parent/'training_manifest.json'
        manifest = read(manifest_path)
        if manifest.get('schema') in ('SIM5090_PREDICTIVE_MEMORY_TRAIN_SMOKE_V1',
                'SIM5090_R3_ONE_STEP_CROSSFIT_SMOKE_V1', 'SIM5090_R3_ONE_STEP_CROSSFIT_SMOKE_V2',
                'SIM5090_HISTORY_CONTROLS_TRAIN_SMOKE_V1', 'SIM5090_UNLABELED_TRAIN_RESPONSE_SMOKE_V1'):
            expected = training.get('training_manifest_sha256', training.get('manifest_sha256'))
            if sha(manifest_path) != expected:
                raise ValueError('Predictive memory manifest changed')
            verified = []
            for row in training.get('completed', []):
                if 'result' in row:
                    result_path = ROOT/row['result']; result = read(result_path)
                    model_path = result_path.parent/'model.pt'
                    if result['model_sha256'] != sha(model_path):
                        raise ValueError('Predictive model changed')
                    verified.append(dict(method=result['method'], seed=result['seed'], epochs=result['epochs'], model_sha256=sha(model_path)))
                else:
                    if 'method' in row:
                        model_path = training_path.parent/(row['method']+'_'+str(row['seed']))/'model.pt'
                    else:
                        model_path = training_path.parent/str(row['seed'])/'continue_value.pt'
                    if row['model_sha256'] != sha(model_path):
                        raise ValueError('Continue-value model changed')
                    verified.append(dict(method=row.get('method','R3_ONE_STEP_SMOKE'),seed=row['seed'],model_sha256=sha(model_path)))
            disposition = training_path.parent/'DISPOSITION.json'
            disposition_value = read(disposition) if disposition.exists() else None
            predictive_learning.append(dict(path=str(training_path.relative_to(ROOT)), status=training['status'],
                fits=verified, no_method_ranking=True, risk_calibrated=False,
                eligible_for_mechanism_evaluation=disposition_value is None,
                disposition=disposition_value))
            continue
        if sha(manifest_path) != training['training_manifest_sha256']:
            raise ValueError('Natural exploratory training manifest changed')
        verified = []
        for row in training.get('completed', []):
            result_path = ROOT/row['result']
            result = read(result_path)
            if result['training_manifest_sha256'] != sha(manifest_path):
                raise ValueError('Natural exploratory model belongs to a different manifest')
            for name, digest in result['artifact_sha256'].items():
                if sha(result_path.parent/name) != digest:
                    raise ValueError('Natural exploratory model artifact changed: '+name)
            verified.append(dict(method=result['method'], seed=result['seed'],
                completed_epochs=result['completed_epochs'], model_sha256=result['artifact_sha256']['model.pt'],
                independent_checkpoint_reload_verified=result['independent_checkpoint_reload_verified']))
        exploratory_learning.append(dict(path=str(training_path.relative_to(ROOT)), sha256=sha(training_path),
            status=training['status'], active_method=training.get('method'), active_seed=training.get('seed'),
            active_epoch=training.get('epoch'), completed_fits=verified,
            training_manifest_sha256=sha(manifest_path), exact_resume_command=manifest['exact_resume_command'],
            device=manifest['device'], heldout_evaluated=False, risk_calibrated=False,
            method_comparison_complete=False))
    natural_validation = []
    for prediction_path in sorted((OUT/'natural_learning').glob('*/validation_predictions.json')):
        predictions = read(prediction_path)
        if predictions.get('schema') != 'SIM5090_NATURAL_M1_VALIDATION_PREDICTIONS_V1':
            raise ValueError('Unexpected natural Validation prediction schema')
        if (predictions.get('calibration_validation_test_confirmation_observations_opened') is not False
                or predictions.get('thresholds_fitted') is not False):
            raise ValueError('Validation-only evaluation crossed its frozen scope')
        if any(episode.get('split') != 'validation' for episode in predictions.get('episodes', [])):
            raise ValueError('Non-Validation episode found in frozen exploratory prediction set')
        natural_validation.append(dict(path=str(prediction_path.relative_to(ROOT)),
            sha256=sha(prediction_path), cohort_sha256=predictions['cohort_sha256'],
            episode_count=len(predictions['episodes']),
            physical_configuration_groups=predictions['validation_configuration_groups'],
            model_prediction_count=sum(len(rows) for episode in predictions['episodes']
                for rows in episode['methods'].values()),
            thresholds_fitted=False, method_ranking_claimed=False,
            scope=predictions['scope']))
    checkpoint = {
        "schema": "SIM5090_V3_PROGRESS_CHECKPOINT_V1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "SIM5090 V3 only; V2 400-episode cohort, labels, manifests, checkpoints and raw trials remain frozen.",
        "workspace": str(ROOT),
        "branch": _git_value("branch", "--show-current"),
        "head": _git_value("rev-parse", "HEAD"),
        "isaac_environment": {"python": ISAAC_PYTHON, "platform": platform.platform(),
            "isaac_version": "Isaac Sim 5.1 / Isaac Lab 0.48.0",
            "gpu": "NVIDIA GeForce RTX 5090", "physics_dt_s": 0.005, "observation_hz": 200,
            "probe_depth_max_m": 0.10},
        "scene_matrix": {"source": str(MATRIX.relative_to(ROOT)), "candidate_count": len(scenes),
            "builder_ready_count": len(ready), "material_unavailable_count": len(scenes) - len(ready),
            "scenes_with_actual_runs": len(represented_scenes), "builder_ready_scenes_not_yet_run": missing_scenes},
        "actual_runs": {"run_count": len(run_summaries),
            "isaac_launch_attempt_count": sum(bool(run.get('isaac_launch_attempted')) for run in run_summaries),
            "preflight_failures_without_isaac_launch": sum(not run.get('isaac_launch_attempted') for run in run_summaries),
            "additional_preserved_raw_step_lower_bound_without_summary": sum(run.get('preserved_raw_step_lower_bound', 0) for run in run_summaries),
            "reported_primary_physics_steps": sum(run.get("physics_steps_primary") or 0 for run in run_summaries),
            "reported_followup_branch_physics_steps": sum(run.get("physics_steps_followup_branches") or 0 for run in run_summaries),
            "reported_total_physics_steps": sum(run.get("physics_steps_reported_total") or 0 for run in run_summaries),
            "runs_with_unknown_physics_step_count": sum(run.get("physics_steps_primary") is None for run in run_summaries),
            "runs_with_recorded_native_contact_samples": sum(run["native_contact_samples"] > 0 for run in run_summaries),
            "runs_by_scene": run_summaries},
        "natural_motion_continuation": {
            "status": "IN_PROGRESS; do not count fixed-stance exports as new natural-motion episodes",
            "new_supervised_episode_target": 2120,
            "new_supervised_episode_count": len(eligible_natural),
            "new_supervised_labels_P_B_U": {label: sum(row['labels']['overall'] == label
                for row in eligible_natural) for label in ('PASSABLE', 'BLOCKED', 'LABEL_UNKNOWN')},
            "new_M0_M6_training_count": sum(row['method'] == 'M1_SHARED_HAND_ACTION'
                for run in exploratory_learning for row in run['completed_fits']),
            "new_structure_ablation_fit_count": sum(row['method'] == 'M1_CONCATENATION_ABLATION'
                for run in exploratory_learning for row in run['completed_fits']),
            "M0_M6_comparison_complete": False,
            "budget_scope": "Separate V4 diagnostic execution configs and queue logs; V5/V6 ledgers remain untouched. Per-run step/wall/video limits are explicit in the active queue.",
            "raw_run_count": sum('NATURAL' in str(run.get('motion_profile', '')) for run in run_summaries),
            "scenes_with_actual_natural_launches": sorted({run['scene_id'] for run in run_summaries
                if 'NATURAL' in str(run.get('motion_profile', '')) and run.get('isaac_launch_attempted')}),
            "scenes_with_natural_pointgoal": sorted({run['scene_id'] for run in run_summaries
                if 'NATURAL' in str(run.get('motion_profile', '')) and run.get('natural_pointgoal_completed')}),
            "scenes_with_eligible_natural_outcomes": sorted({row['scene_id'] for row in eligible_natural}),
            "pointgoal_completed_count": sum(run.get('natural_pointgoal_completed', False) for run in run_summaries),
            "causal_diagnostic_history_count": len(natural_histories),
            "causal_diagnostic_sample_count": sum(item['sample_count'] for item in natural_histories),
            "diagnostic_histories_are_not_supervised_episodes": True,
            "formal_collection_admitted": False,
            "independent_candidate_execution": {
                "states": natural_outcome_states,
                "actual_candidate_attempt_count": len(natural_candidate_attempts),
                "reported_candidate_physics_steps": sum(row.get('actual_physics_steps') or 0
                    for row in natural_candidate_attempts.values()),
                "candidate_attempts_with_unknown_step_count": sum(row.get('actual_physics_steps') is None
                    for row in natural_candidate_attempts.values()),
                "paired_outcome_rows": list(natural_outcome_rows.values()),
                "eligible_configuration_group_count": len({row['physical_configuration_group_sha256']
                    for row in eligible_natural}),
                "source_prefix_preparations_are_not_actual_candidate_runs": True,
                "eligible_labels_do_not_imply_frozen_split_or_completed_training": True}},
        "supervised_data": {"scope": "Historical fixed-stance V3 only; natural density data and learning have separate fields.",
            "independently_audited_episode_count": len(audited_runs),
            "audited_paired_run_count": len(audited_runs),
            "exported_dataset_episode_count": len(episodes),
            "P_B_U_overall": labels_count,
            "outcome_supervision_eligible_episode_count": sum(bool(episode.get("outcome_supervision_eligible",
                episode.get("training_admitted", False))) for episode in episodes),
            "split_admitted_training_episode_count": sum(bool(episode.get("training_admitted")) for episode in episodes),
            "legacy_training_admission_metadata_count": sum(bool(episode.get("legacy_training_admission_metadata"))
                for episode in episodes),
            "fully_labeled_episode_count": sum(all(episode.get("labels", {}).get(side) in ("PASSABLE", "BLOCKED")
                for side in ("left", "right")) for episode in episodes),
            "independent_physical_configuration_count": len({episode["physical_configuration_id"]
                for episode in episodes if episode.get("physical_configuration_id")}),
            "splits": {split: sum(1 for episode in episodes if episode.get("split") == split)
                for split in sorted({str(episode.get("split")) for episode in episodes})},
            "episodes": episodes,
            "v3_training_status": "HISTORICAL_FIXED_STANCE_NOT_TRAINED; natural exploratory fits are reported separately"},
        "v2_checkpoint_transfer": {"status": "EXPLORATORY_TRANSFER_ONLY",
            "runs": transfer_runs, "adaptive_stopping_calibrated": False},
        "diagnostic_audits": diagnostic_audits,
        "verified_videos": {"scene_count": len({item["scene_id"] for item in video_dirs}), "runs": video_dirs,
            "coverage_csv": str(CSV_PATH.relative_to(ROOT)), "video_index": str(MD_PATH.relative_to(ROOT)),
            "gallery": str(HTML_PATH.relative_to(ROOT))},
        "queues": queues,
        "next_exact_resume_command": next_command,
        "natural_recovery_orchestrations": orchestrations,
        "natural_supervision_continuations": supervision_states,
        "natural_density_execution": density_execution,
        "natural_density_supervised_dataset": density_dataset,
        "natural_coverage_execution": coverage_execution,
        "natural_coverage_supervised_dataset": coverage_dataset,
        "predictive_memory_train_only_smoke": predictive_learning,
        "natural_exploratory_learning": exploratory_learning,
        "natural_exploratory_validation": natural_validation,
        "active_serial_priority_window": priority_window,
        "serial_priority_window_history": priority_windows,
        "actual_recorded_video_continuations": video_continuations,
        "resume_note": "Do not duplicate live orchestrators. A paused CPU waiting parent is resumed by the priority-window finally handler; no Kit physics process is paused.",
        "fixed_stance_queues_stopped_by_owner": True,
        "continuation_scope": "Versioned natural motion diagnostics. A completed diagnostic queue does not mean the study is complete; failed motion must be repaired before expanded collection.",
        "scene_physics_queue_command": scene_physics_command,
        "physical_gate_notes": [
            "MOTION_DIAGNOSTIC_PASS alone is not physical validity; require recorded native contact or equivalent scene interaction evidence plus verified bounded STOP/retract.",
            "A scene-specific technical failure remains isolated with raw USD, telemetry, and hard-stop reason preserved.",
            "Only paired branch-audited PASSABLE/BLOCKED labels enter the V3 supervised dataset; UNKNOWN is not BLOCKED.",
            "A safe early STOP can contribute a paired outcome-supervision sample only after verified retract and both independently audited outcome branches; the scene contact gate remains INCOMPLETE.",
            "Legacy training_admitted flags without an assigned configuration split are metadata only; current split-admitted V3 training episode count remains zero.",
            "V2 transfer scores are display-only and cannot trigger a V3 decision.",
        ],
        "artifacts": {"queue_runner_sha256": sha(ROOT / "scripts/round4070_g/run_sim5090_v3_queue.py"),
            "continuous_worker_sha256": sha(ROOT / "scripts/round4070_g/sim5090_g1_continuous_v3.py"),
            "natural_runtime_runner_sha256": sha(ROOT / "scripts/round4070_g/run_sim5090_natural_queue.py"),
            "natural_no_asyncdump_worker_sha256": sha(ROOT / "scripts/round4070_g/sim5090_g1_continuous_no_asyncdump.py"),
            "paired_worker_sha256": sha(ROOT / "scripts/round4070_g/sim5090_g1_paired_v3.py"),
            "cloth_contact_geometry_auditor_sha256": sha(ROOT / "scripts/round4070_g/audit_sim5090_v3_contact_geometry.py"),
            "v2_transfer_sha256": sha(ROOT / "scripts/round4070_g/predict_sim5090_v3_v2_prefix_transfer.py"),
        },
    }
    path = OUT / "PROGRESS_CHECKPOINT.json"
    if path.exists():
        import shutil
        archive = OUT / "checkpoint_history" / (sha(path) + ".json")
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            shutil.copyfile(path, archive)
    write(path, checkpoint)
    print("SIM5090_V3_CHECKPOINT", path, "runs", len(run_summaries),
        "episodes", len(episodes), "videos", len(video_dirs), "missing_scenes", len(missing_scenes))


if __name__ == "__main__":
    build_scene_index()
    build()
