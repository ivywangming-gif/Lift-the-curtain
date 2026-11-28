"""Build the live 56-candidate SIM5090 V3 physics/data/video coverage index."""
import csv
from html import escape
from pathlib import Path

from run_sim5090_v1 import ROOT, read, sha, write

OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v3"
MATRIX = ROOT / "research/round4070_comprehensive_traversability/BIMANUAL_V1_SCENE_MATRIX.csv"
CSV_PATH = OUT / "SCENE56_COVERAGE_AND_VIDEO_INDEX.csv"
MD_PATH = OUT / "VIDEO_INDEX.md"
HTML_PATH = OUT / "SCENE56_VIDEO_GALLERY.html"
VIEWS = ("front", "side", "hand_closeup")


def merge_natural_outcome(previous, incoming):
    # A waiting parent may rewrite its old cohort when its child finally exits.
    # That lifecycle timestamp cannot undo a separately versioned certificate
    # for exactly the same recorded branches. A different executed action still
    # has its own branches and follows the normal explicit-version chronology.
    if (previous and previous.get("new_certificates")
            and not incoming.get("new_certificates")
            and previous.get("actual_candidate_branches") == incoming.get("actual_candidate_branches")):
        return previous
    return incoming


def _json_files(folder: Path, name: str):
    return sorted(folder.glob("*/" + name)) if folder.is_dir() else []


def _run_evidence(scene_id, attempts):
    runs = []
    for summary_path in sorted((OUT / "raw").glob(scene_id + "_s*/summary.json")):
        run = summary_path.parent
        summary = read(summary_path)
        config = read(run / "run_config.json") if (run / "run_config.json").exists() else {}
        effective = read(run / "effective_scene.json") if (run / "effective_scene.json").exists() else {}
        physical = effective.get("asset", {}).get("scene_config", {}).get("physical_config_id")
        if not physical:
            physical = config.get("physical_config_id")
        contact_samples = sum(int(summary.get(key, 0) or 0) for key in (
            "native_body_obstacle_contact_samples", "native_tensor_hand_contact_samples",
            "mechanical_hand_contact_samples", "native_obstacle_contact_count",
            "deformable_contact_report_count"))
        natural = summary.get("schema") == "round4070-g.sim5090.g1-natural-continuous.v4"
        if natural and contact_samples:
            interaction = "NATIVE_CONTACT_SAMPLES_RECORDED; NOT_A_TRAVERSABILITY_LABEL"
        elif natural and all(summary.get("cloth_interaction_candidate_samples_each_hand") or [0, 0]):
            interaction = "LOCAL_DEFORMATION_NEIGHBORHOOD_CANDIDATES; NOT_EXACT_CONTACT_OR_FORCE"
        elif natural and scene_id == "BI_A03_EMPTY_CONTROL":
            interaction = "EMPTY_CONTROL; NO_OBSTACLE_CONTACT_EXPECTED"
        elif summary.get("status") == "MOTION_DIAGNOSTIC_PASS" and contact_samples:
            interaction = "NATIVE_CONTACT_SAMPLES_RECORDED"
        elif summary.get("status") == "MOTION_DIAGNOSTIC_PASS":
            interaction = "MOTION_ONLY_CONTACT_UNVERIFIED"
        else:
            interaction = "NO_PHYSICAL_PASS"
        evidence = "; ".join((
            "status=" + str(summary.get("status")),
            "stop=" + str(summary.get("coordinated_stop_reason")),
            "hard_stop=" + str(summary.get("hard_stop")),
            "native_usd=" + str(summary.get("native_usd_reopen_status")),
            "hand_contact_samples=" + str(summary.get("native_tensor_hand_contact_samples", 0)),
            "body_contact_samples=" + str(summary.get("native_body_obstacle_contact_samples", 0)),
            "cloth_contact_reports=" + str(summary.get("deformable_contact_report_count", 0)),
            "retract=" + str(summary.get("retract_return_verified")),
        ))
        runs.append({"run_id": run.name, "summary": summary, "config": physical,
            "interaction": interaction, "evidence": evidence})
    summarized = {row['run_id'] for row in runs}
    for config_path in sorted((OUT / 'raw').glob(scene_id + '_s*/run_config.json')):
        run = config_path.parent
        if run.name in summarized:
            continue
        attempt = attempts.get(run.name)
        if attempt is None:
            continue  # An active run is reported by its live queue checkpoint.
        config = read(config_path)
        chunks = [path for path in (run / 'step_chunks').glob('*.npz') if not path.stem.endswith(('_cloth', '_scene'))]
        lower_bound = max((int(path.stem.split('_')[-1]) + 1 for path in chunks), default=0)
        return_code = attempt.get('return_code')
        status = 'NATIVE_PROCESS_CRASH' if return_code is not None and return_code < 0 else attempt.get('status', 'NO_SUMMARY')
        natural = 'NATURAL_CONTINUOUS' in str(config.get('motion_profile', ''))
        # Derived index row only: never write a fabricated raw summary or count
        # an absent summary's reported zero as zero executed physical steps.
        summary = dict(status=status, schema='round4070-g.sim5090.g1-natural-continuous.v4' if natural else None,
            pointgoal_completed=False, hard_stop=attempt.get('hard_stop'), actual_physics_steps=None)
        runs.append(dict(run_id=run.name, summary=summary, config=config.get('physical_config_id'),
            interaction='NO_COMPLETE_PHYSICAL_RESULT', evidence=f'Actual process return={return_code}; '
                f'preserved complete step lower bound={lower_bound}; exact final steps UNKNOWN; no raw summary'))
    return runs


def _episodes(scene_id):
    values = {}
    root = OUT / "dataset_v3"
    for metadata_path in _json_files(root, "metadata.json"):
        metadata = read(metadata_path)
        if metadata.get("scene_id") == scene_id:
            values[str(metadata.get("run_id") or metadata_path.parent.name)] = (metadata_path, metadata)
    for labels_path in sorted((OUT / "raw").glob("*/episode_labels_paired_v1.json")):
        labels = read(labels_path)
        if not labels.get("source_hashes"):
            continue
        run_id = labels_path.parent.name
        if run_id in values:
            continue
        config_path = labels_path.parent / "run_config.json"
        effective_path = labels_path.parent / "effective_scene.json"
        config = read(config_path) if config_path.exists() else {}
        effective = read(effective_path) if effective_path.exists() else {}
        physical_id = effective.get("asset", {}).get("scene_config", {}).get("physical_config_id")
        values[run_id] = (labels_path, {
            "run_id": run_id,
            "scene_id": config.get("scene_id"),
            "labels": labels.get("labels", {}),
            "independently_audited_labels": True,
            "outcome_supervision_eligible": False,
            "training_admitted": False,
            "physical_configuration_id": physical_id,
            "split": "UNASSIGNED",
            "audit_only_raw_record": True,
        })
    return [(path, metadata) for path, metadata in values.values()
        if metadata.get("scene_id") == scene_id]


def _video(run_id):
    natural = []
    for quality_path in sorted((OUT / "videos_v4").glob("*/video_quality.json"),
                               key=lambda path: path.stat().st_mtime, reverse=True):
        if read(quality_path).get("source_run") == run_id:
            natural.append(quality_path.parent)
    candidates = natural + [OUT / "videos_v3_annotated" / run_id,
        OUT / "videos_v3_models" / run_id, OUT / "videos_v3" / run_id]
    for folder in candidates:
        quality_path = folder / "video_quality.json"
        if not quality_path.exists():
            continue
        quality = read(quality_path)
        if quality.get("status") != "PASS":
            continue
        if all((folder / (view + ".mp4")).is_file() for view in VIEWS):
            return folder, quality
    return None, None


def build():
    with MATRIX.open(encoding="utf-8-sig", newline="") as stream:
        candidates = [row for row in csv.DictReader(stream) if row.get("category") != "LEGACY_REFERENCE"]
    if len(candidates) != 56 or len({row["bimanual_scene_id"] for row in candidates}) != 56:
        raise RuntimeError(f"Expected 56 unique candidates, found {len(candidates)}")

    # Keep new natural-motion supervision separate from historical fixed-stance
    # V3 exports. A later checkpoint of one source replaces its earlier row;
    # multiple actual candidate regression attempts are not extra episodes.
    natural_outcomes = {}
    attempts = {}
    for path in sorted((OUT / 'queues').glob('*/state.json'), key=lambda item: item.stat().st_mtime):
        for row in read(path).get('completed', []):
            attempts[row['run_id']] = row
    for path in sorted((OUT / "continuations").glob("*/state.json"),
                       key=lambda item: item.stat().st_mtime):
        state = read(path)
        if state.get("schema") == "SIM5090_NATURAL_OUTCOME_REGRESSION_STATE_V1":
            for row in state.get("cohort", []):
                key = row["source_run"]
                natural_outcomes[key] = merge_natural_outcome(natural_outcomes.get(key), row)

    density_admitted = {}
    density_state = OUT/'natural_density_dataset_v1/state.json'
    if density_state.exists():
        data = read(density_state)
        cohort_path = ROOT/data['cohort']
        if sha(cohort_path) != data['cohort_sha256']:
            raise ValueError('Density cohort changed')
        density_admitted = {e['run_id']: e for e in read(cohort_path)['episodes']}
    coverage_state = OUT/'natural_coverage_dataset_v1/state.json'
    if coverage_state.exists():
        data = read(coverage_state)
        cohort_path = ROOT/data['cohort']
        if sha(cohort_path) != data['cohort_sha256']:
            raise ValueError('Coverage cohort changed')
        coverage_cohort = read(cohort_path)
        density_admitted.update({e['run_id']:e for e in coverage_cohort['episodes']})
    else:
        coverage_cohort = {}

    coverage_execution = OUT/'continuations/v4_17_coverage_predictive_memory/state.json'
    coverage = read(coverage_execution) if coverage_execution.exists() else {}
    rows = []
    videos = []
    for scene in candidates:
        scene_id = scene["bimanual_scene_id"]
        runs = _run_evidence(scene_id, attempts)
        natural_rows = [row for row in natural_outcomes.values() if row.get("scene_id") == scene_id]
        natural_eligible = [row for row in natural_rows if row.get("outcome_supervision_eligible")]
        split_admitted = [density_admitted[Path(row['source_run']).name] for row in natural_eligible
            if Path(row['source_run']).name in density_admitted]
        natural_runs = [run for run in runs if run['summary'].get('schema') ==
                        'round4070-g.sim5090.g1-natural-continuous.v4']
        episodes = _episodes(scene_id)
        audited_episodes = [(path, meta) for path, meta in episodes
            if meta.get("independently_audited_labels")]
        eligible_episodes = [(path, meta) for path, meta in audited_episodes
            if meta.get("outcome_supervision_eligible", meta.get("training_admitted", False))]
        training_episodes = [(path, meta) for path, meta in audited_episodes
            if meta.get("training_admitted") and meta.get("split") not in
                (None, "UNASSIGNED", "UNASSIGNED_CONFIGURATION_GROUP_SPLIT_REQUIRED")]
        legacy_admission_metadata = [(path, meta) for path, meta in audited_episodes
            if meta.get("training_admitted") and meta.get("split") in
                (None, "UNASSIGNED", "UNASSIGNED_CONFIGURATION_GROUP_SPLIT_REQUIRED")]
        counts = {label: 0 for label in ("PASSABLE", "BLOCKED", "UNKNOWN")}
        for _, metadata in audited_episodes:
            label = metadata.get("labels", {}).get("overall", "UNKNOWN")
            if label == "LABEL_UNKNOWN":
                label = "UNKNOWN"
            counts[label if label in counts else "UNKNOWN"] += 1
        configs = {str(meta.get("physical_configuration_id")) for _, meta in audited_episodes
            if meta.get("physical_configuration_id")}
        configs.update(str(run["config"]) for run in runs if run.get("config"))
        splits = sorted({str(meta.get("split", "UNASSIGNED")) for _, meta in eligible_episodes})
        front = side = closeup = ""
        has_video = False
        video_motion_scope = "NO_VERIFIED_VIDEO"
        for run in sorted(runs, key=lambda item: (OUT / "raw" / item["run_id"]).stat().st_mtime,
                          reverse=True):
            folder, quality = _video(run["run_id"])
            if folder is None:
                continue
            rel = lambda view: str((folder / (view + ".mp4")).relative_to(OUT))
            front, side, closeup = rel("front"), rel("side"), rel("hand_closeup")
            has_video = True
            video_motion_scope = ("NATURAL_CONTINUOUS" if run['summary'].get('schema') ==
                                  'round4070-g.sim5090.g1-natural-continuous.v4' else
                                  "HISTORICAL_FIXED_STANCE")
            videos.append({"scene_id": scene_id, "run_id": run["run_id"],
                "folder": folder, "quality": quality})
            break
        if scene.get("dynamic_builder_status") == "BUILDER_READY":
            physics_status = "; ".join(f"{run['run_id']}={run['summary'].get('status')}" for run in runs) or "NOT_RUN"
        else:
            physics_status = "MATERIAL_ASSET_UNAVAILABLE" if scene.get("dynamic_missing_reason") else "NOT_BUILT"
        interaction_status = "; ".join(f"{run['run_id']}={run['interaction']}" for run in runs) or "NO_RUN_EVIDENCE"
        evidence = " | ".join(run["evidence"] for run in runs)
        rows.append({
            "scene_id": scene_id,
            "physical_parameter_family": scene.get("category", ""),
            "condition": scene.get("condition", ""),
            "builder_status": scene.get("dynamic_builder_status", ""),
            "physics_status": physics_status,
            "physical_interaction_evidence": interaction_status,
            "physics_evidence_detail": evidence,
            "run_count": len(runs),
            "natural_v4_run_count": sum(run['summary'].get('schema') == 'round4070-g.sim5090.g1-natural-continuous.v4' for run in runs),
            "natural_v4_physics_status": "; ".join(
                f"{run['run_id']}={run['summary'].get('status')}; hard_stop={run['summary'].get('hard_stop')}"
                for run in natural_runs) or ("MATERIAL_ASSET_UNAVAILABLE" if
                    scene.get("dynamic_builder_status") != "BUILDER_READY" else "NOT_RUN"),
            "natural_v4_pointgoal_completed_count": sum(bool(run['summary'].get('pointgoal_completed')) for run in runs),
            "natural_v4_motion_pass_count": sum(run['summary'].get('status') == 'V4_MOTION_DIAGNOSTIC_PASS'
                and not run['summary'].get('hard_stop') for run in runs),
            "natural_v4_supervised_valid_episode_count": len(natural_eligible),
            "natural_v4_independently_evaluated_episode_count": len(natural_rows),
            "natural_v4_P_count": sum(row.get('labels', {}).get('overall') == 'PASSABLE' for row in natural_rows),
            "natural_v4_B_count": sum(row.get('labels', {}).get('overall') == 'BLOCKED' for row in natural_rows),
            "natural_v4_U_count": sum(row.get('labels', {}).get('overall') not in ('PASSABLE', 'BLOCKED')
                for row in natural_rows),
            "natural_v4_eligible_configuration_count": len({row['physical_configuration_group_sha256']
                for row in natural_eligible}),
            "natural_v4_training_admitted_episode_count": sum(row['split'] == 'train' for row in split_admitted),
            "natural_v4_frozen_split_admitted_episode_count": len(split_admitted),
            "natural_v4_validation_episode_count": sum(row['split'] == 'validation' for row in split_admitted),
            "natural_v4_calibration_episode_count": sum(row['split'] == 'calibration' for row in split_admitted),
            "natural_v4_test_episode_count": sum(row['split'] == 'test' for row in split_admitted),
            "natural_v4_confirmation_episode_count": sum(row['split'] == 'confirmation' for row in split_admitted),
            "audited_episode_count": len(audited_episodes),
            "raw_audit_only_episode_count": sum(bool(meta.get("audit_only_raw_record"))
                for _, meta in audited_episodes),
            "valid_episode_count": len(eligible_episodes),
            "training_admitted_episode_count": len(training_episodes),
            "legacy_training_admission_metadata_count": len(legacy_admission_metadata),
            "P_count": counts["PASSABLE"],
            "B_count": counts["BLOCKED"],
            "U_count": counts["UNKNOWN"],
            "independent_configuration_count": len(configs),
            "training_splits": ";".join(split for split in splits if split.startswith("train")),
            "test_splits": ";".join(split for split in splits if split.startswith("test")),
            "split_status": ";".join(splits) if splits else "NO_LABELED_EPISODES",
            "has_real_video": has_video,
            "video_motion_scope": video_motion_scope,
            "front_video": front,
            "side_video": side,
            "hand_closeup_video": closeup,
            "missing_reason": scene.get("dynamic_missing_reason", ""),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    for row in rows:
        actual = [j for j in coverage.get('completed', []) if j['scene_id'] == row['scene_id']]
        row['coverage17_completed_jobs'] = len(actual)
        row['coverage17_main_steps'] = sum(j.get('main_physics_steps') or 0 for j in actual)
        row['coverage17_latest_technical_failure'] = next((j.get('hard_stop') or j.get('reason') or j.get('main_status')
            for j in reversed(actual) if j.get('main_status') != 'V4_MOTION_DIAGNOSTIC_PASS'), '')
        row['coverage17_remaining_jobs'] = sum(j['scene_id']==row['scene_id'] for j in coverage.get('remaining', []))
        row['coverage17_actual_independent_physical_configs'] = len({j['physical_configuration_group_sha256']
            for j in actual if j.get('raw_path')})
        row['coverage17_supervised_episode_count'] = sum(e['scene_id']==row['scene_id']
            for e in coverage_cohort.get('episodes', []))
        row['coverage17_unlabeled_train_history_count'] = sum(e['scene_id']==row['scene_id']
            for e in coverage_cohort.get('auxiliary_train_histories', []))
        row['coverage17_native_usd_reopened_count'] = sum(
            read(ROOT/j['raw_path']/'summary.json').get('native_usd_reopen_status')=='REOPENED'
            for j in actual if j.get('raw_path') and (ROOT/j['raw_path']/'summary.json').exists())
    fields = list(rows[0])
    with CSV_PATH.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    markdown = ["# SIM5090 V3 Video Index", "",
        "Live index generated from the frozen 56-candidate matrix and local V3 evidence.",
        "A motion diagnostic is not promoted to physics-valid without recorded physical interaction evidence.", "",
        "Natural continuous-motion supervision is counted separately from historical fixed-stance V3 exports. "
        "PointGoal success and visible deformation do not assign candidate labels.", "",
        f"New natural-motion outcome-eligible episodes: {sum(r['natural_v4_supervised_valid_episode_count'] for r in rows)} / 2120; "
        f"new split-admitted training episodes: {sum(r['natural_v4_training_admitted_episode_count'] for r in rows)}.", "",
        f"Scenes: {len(rows)}; scenes with an independently decode-checked three-view video: {sum(r['has_real_video'] for r in rows)}; "
        f"scenes with natural-motion launches: {sum(r['natural_v4_run_count'] > 0 for r in rows)}; "
        f"scenes with natural-motion outcome-eligible candidates: {sum(r['natural_v4_supervised_valid_episode_count'] > 0 for r in rows)}.", "",
        "The table below counts natural motion only. Historical fixed-stance counts remain in the CSV and gallery details. "
        "Unassigned engineering candidates are separate from the new hash-verified density cohort, "
        "whose physical-group splits were registered before execution.", "",
        "| Scene | Natural physics history | Natural P/B/U | Eligible candidates | Config groups | Video |",
        "|---|---|---:|---:|---:|---|"]
    for row in rows:
        view_label = "front" if row['video_motion_scope'] == 'NATURAL_CONTINUOUS' else 'historical front'
        link = f"[{view_label}]({row['front_video']})" if row["front_video"] else "pending"
        markdown.append(f"| {row['scene_id']} | {row['natural_v4_physics_status']} | "
            f"{row['natural_v4_P_count']}/{row['natural_v4_B_count']}/{row['natural_v4_U_count']} | "
            f"{row['natural_v4_supervised_valid_episode_count']} | "
            f"{row['natural_v4_eligible_configuration_count']} | {link} |")
    markdown.extend(("", f"Full row-level state: `{CSV_PATH.name}`.",
        f"[Open the local scene gallery]({HTML_PATH.name}).", ""))
    compilation_path = OUT/'diagnostics/natural_density_outcomes_video_v2/video_evidence.json'
    compilation_media = ''
    if compilation_path.exists():
        compilation = read(compilation_path)
        video = ROOT/compilation['video']
        if (compilation['status'] != 'PASS' or compilation['decoded_frames'] != compilation['written_frames']
                or compilation['decoded_black_frames'] or sha(video) != compilation['video_sha256']):
            raise ValueError('Natural density comparison video integrity failed')
        relative = video.relative_to(OUT).as_posix()
        markdown.extend(('Verified density comparison: '
            f'[mesh vs 6 cm hidden wall, actual three views]({relative}); '
            f"{compilation['duration_s']} s, {compilation['decoded_frames']} original 10 Hz frames, "
            'explicit cuts, labels shown only posthoc. No model predictions.', ''))
        compilation_media = ('<article><h2>实际 mesh / 6 cm 隐藏墙密度对照</h2>'
            '<p>四个真实配置，原始 10 Hz 三视角；明确剪辑。结束后显示独立后续动作标签，'
            '没有模型预测。主运行绕行成功不等于可通行。</p><video controls preload="metadata" src="'
            +escape(relative, quote=True)+'"></video></article>')
    reversal_path = OUT/'videos_memory/wall8_saved_m1_reversal_v1/video_quality.json'
    if reversal_path.exists():
        reversal = read(reversal_path)
        media_path = reversal_path.parent/'wall8_offline_prediction_reversal.mp4'
        if reversal['status'] != 'PASS' or sha(media_path) != reversal['video_sha256']:
            raise ValueError('Saved-prediction reversal video integrity failed')
        relative = media_path.relative_to(OUT).as_posix()
        markdown.extend(('8 cm hidden wall: [actual three-view replay + saved M1 prefix predictions]('
            +relative+'); offline only, no model-controlled action. '
            +str(reversal['decoded_frames'])+' decoded original 10 Hz frames; labels revealed posthoc.', ''))
        compilation_media += ('<article><h2>8 cm 隐藏墙：保存的预测反转</h2>'
            '<p>真实三视角回放与保存的 M1 前缀预测。离线分析，非模型控制；Q_CONTINUE 尚无该 episode 的有效输出。</p>'
            '<video controls preload="metadata" src="'+escape(relative,quote=True)+'"></video></article>')
    dense_path = OUT/'videos_memory/wall8_dense_m1_reversal_v1/video_quality.json'
    if dense_path.exists():
        dense = read(dense_path)
        video = dense_path.parent/'wall8_offline_dense_prediction_reversal.mp4'
        if dense['status'] != 'PASS' or sha(video) != dense['video_sha256']:
            raise ValueError('Dense saved-prediction video integrity failed')
        relative = video.relative_to(OUT).as_posix()
        markdown.extend(('Dense diagnostic: [8 cm wall, actual three views and saved causal scores]('
            +relative+'). Repeated high-score oscillation; offline only, no risk calibration. ', ''))
        compilation_media += ('<article><h2>8 cm 隐藏墙：密集因果预测诊断</h2>'
            '<p>冻结 M1 的真实逐帧前缀分数，多次周期反转。不可把每次反转都解释为新接触信息；不控制动作。</p>'
            '<video controls preload="metadata" src="'+escape(relative,quote=True)+'"></video></article>')
    for evidence_path in sorted((OUT/'videos_memory/coverage17_actual_interaction_v1').glob('*/video_quality.json')):
        evidence = read(evidence_path)
        video = evidence_path.parent/'actual_interaction.mp4'
        if evidence['status'] != 'PASS' or sha(video) != evidence['video_sha256']:
            raise ValueError('Actual coverage composite integrity failed')
        relative = video.relative_to(OUT).as_posix()
        scene_id = read(OUT/'raw'/evidence['source_run']/'summary.json')['scene_id']
        markdown.extend((f'{scene_id}: [actual new three-view interaction + telemetry]({relative}); '
            f"{evidence['decoded_frames']} decoded frames, {evidence['duration_s']:.1f} s. "
            'No model control; no inferred passage label.', ''))
        compilation_media += ('<article><h2>'+escape(scene_id)+': 新采集真实交互</h2>'
            '<p>正面、侧面、双手近景及同刻遥测。没有模型控制或虚构预测；独立通行标签另列。</p>'
            '<video controls preload="metadata" src="'+escape(relative,quote=True)+'"></video></article>')
    MD_PATH.write_text("\n".join(markdown), encoding="utf-8")

    cards = []
    for row in rows:
        video = next((item for item in videos if item["scene_id"] == row["scene_id"]), None)
        if video:
            folder = video["folder"].relative_to(OUT).as_posix()
            labels = {"front": "正面", "side": "侧面", "hand_closeup": "双手接触近景"}
            media = "".join('<figure><figcaption>' + labels[view] + '</figcaption><video controls preload="metadata" src="' +
                escape(folder + "/" + view + ".mp4", quote=True) + '"></video></figure>' for view in VIEWS)
            source_summary = read(OUT / "raw" / video['run_id'] / 'summary.json')
            natural_video = source_summary.get('schema') == 'round4070-g.sim5090.g1-natural-continuous.v4'
            outcome = natural_outcomes.get(str((OUT / 'raw' / video['run_id']).relative_to(ROOT)))
            video_note = (("自然动作 V4；独立后续结果：" + str(outcome['labels']) if outcome
                else "自然动作 V4；左右候选尚未独立认证，标签 UNKNOWN。")
                if natural_video else "旧 V3 诊断；不计为新增自然动作数据。")
            video_note += " 真实同步状态 RGB 回放，渲染不推进物理、不插帧。"
            latest_result = (str(source_summary.get('status')) + '; ' + str(source_summary.get('path_result'))
                             + '; stop=' + str(source_summary.get('coordinated_stop_reason')))
        else:
            media = "<p>No verified video yet.</p>"
            video_note = ""
            latest_result = "尚无通过解码检查的视频"
        cards.append(f'<article><h2>{escape(row["scene_id"])}</h2>'
            f'<p>{escape(row["physical_parameter_family"])}: {escape(row["condition"])}<br>'
            f'视频来源结果：{escape(latest_result)}<br>'
            f'新增自然动作 PointGoal 完成：{row["natural_v4_pointgoal_completed_count"]}；'
            f'完整结果候选：{row["natural_v4_supervised_valid_episode_count"]}；'
            f'训练准入：{row["natural_v4_training_admitted_episode_count"]}<br>{escape(video_note)}</p>'
            f'<div class="videos">{media}</div>'
            f'<details><summary>完整历史与旧 V3 标签</summary><p>{escape(row["physics_status"])}<br>'
            f'旧结果 P/B/U: {row["P_count"]}/{row["B_count"]}/{row["U_count"]}; '
            f'configurations: {row["independent_configuration_count"]}</p></details></article>')
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SIM5090 V3 Scene Gallery</title>
<style>body{font:15px system-ui,sans-serif;margin:24px;background:#f4f6f7;color:#17252b}h1{font-size:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px;align-items:start}article{background:white;border:1px solid #cbd4d8;padding:14px;border-radius:4px}h2{font-size:17px;margin:0 0 8px}.videos{display:grid;grid-template-columns:1fr;gap:8px}figure{margin:0}figcaption{font-weight:600;margin:4px 0}video{width:100%;background:#111}p{line-height:1.45;color:#3c4b52}details{margin-top:12px;overflow-wrap:anywhere}</style>
<h1>SIM5090 V3: 56 Scene Coverage and Video</h1><p>Unrun scenes and failed physical gates remain explicit. A builder status or USD load does not imply valid physics.</p>""" + compilation_media + '<main>' + "".join(cards) + "</main></html>"
    HTML_PATH.write_text(html, encoding="utf-8")
    print(f"SIM5090_V3_SCENE56_INDEX scenes={len(rows)} videos={sum(row['has_real_video'] for row in rows)} "
          f"natural_outcome_candidates={sum(row['natural_v4_supervised_valid_episode_count'] for row in rows)} "
          f"historical_fixed_stance_eligible={sum(row['valid_episode_count'] for row in rows)}")


if __name__ == "__main__":
    build()
