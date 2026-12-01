"""CPU-only retrospective ordinary-skill audit. Importing performs no I/O or writes.

Run explicitly with the NumPy/SciPy/Matplotlib environment. Never starts workers,
Kit, services or training; never changes task results, labels or acceptance.
"""
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import argparse
import csv
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
REL = Path('round4070_comprehensive_traversability/sim5090_skills_v1')
STAGES = ('empty_reach', 'virtual_approach', 'dock', 'side', 'pass', 'ordinary_probe', 'empty_protected_advance','locomotion','workflow')
ACCEPTANCE_FIELDS = dict(empty_reach='reach', virtual_approach='virtual_approach',
                         dock='docking', side='side', **{'pass': 'passage'}, ordinary_probe='ordinary_probe',
                         empty_protected_advance='passage',locomotion='locomotion',workflow='passage')


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rotation(wxyz):
    return Rotation.from_quat(np.asarray(wxyz)[..., [1, 2, 3, 0]])


def finite(value):
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [finite(v) for v in value]
    if isinstance(value, np.generic):
        return finite(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def job_stage(job):
    test, kind = job.get('ordinary_test'), job.get('foundation_contact')
    if test == 'pass' and kind == 'empty':
        return 'empty_protected_advance'
    return 'empty_reach' if test == 'reach' and kind == 'empty' else 'ordinary_probe' if test == 'reach' and kind == 'normal' else test


def accepted(row, field):
    """Count existing worker acceptance only when the saved motion evidence agrees."""
    return bool(row.get('integrity', {}).get('valid') and row.get('cohort_completed')
                and not row.get('physical_error') and not row.get('technical_error')
                and not row.get('failures') and (row.get('worker_reported_acceptance') or {}).get(field) is True)


def video_evidence(video, rows):
    sidecar = video.with_suffix('.json')
    evidence = read(sidecar, {})
    checks = {}
    if evidence:
        checks['mp4'] = video.exists() and sha(video) == evidence.get('mp4_sha256')
        source = Path(evidence.get('source', '.'))
        for key, name in [('source_states_sha256', 'native_states.npz'),
                          ('source_summary_sha256', 'summary.json'),
                          ('source_cloth_states_sha256', 'cloth_states.npz'),
                          ('source_cloth_result_sha256', 'cloth_skill_result.json')]:
            path = source / name
            checks[name] = path.exists() and sha(path) == evidence.get(key)
    row = next((r for r in rows if r['id'] == Path(evidence.get('source', '.')).name), {})
    return dict(path=str(video), sidecar_path=str(sidecar), file_exists=video.exists(),
                sidecar_sha256=sha(sidecar) if sidecar.exists() else None, evidence=evidence,
                hash_checks=checks, verified=bool(evidence.get('status') == 'VERIFIED' and checks and all(checks.values())),
                source_max_depth_cm=(row.get('metrics') or {}).get('max_depth_behind_initial_plane_cm'),
                source_full_return=accepted(row, 'full_return'),
                source_ordinary_probe_accepted=accepted(row, 'ordinary_probe'),
                scope='Actual partial controlled episode with full return; not RGBD navigation, side or body passage',
                visual_QA_note='Owner reports three frames inspected, full body visible; analyzer checks saved hashes only')


def control_observations(run, result):
    path = run / 'ordinary_commands.json'
    data = read(path, {})
    rows = data.get('rows', [])
    moving = [r for r in rows if r.get('phase') in ('extend', 'hold', 'retract', 'final_settle')]
    scales = [r['governor_scale'] for r in moving if 'governor_scale' in r]
    events = data.get('events', [])
    stop = result.get('stop_info', {})
    matrix = stop.get('stop_command_odom')
    approach = [r['body_command'] for r in rows if r.get('phase') == 'approach' and 'body_command' in r]
    after_stop = [r['body_command'] for r in rows if r.get('time_s', -1) >= stop.get('stop_command_time_s', float('inf')) and 'body_command' in r]
    return dict(source_file=str(path), sha256=sha(path) if path.exists() else None,
                command_rows=len(rows), motion_rows_with_governor_scale=len(scales),
                motion_governor_scale_min=min(scales) if scales else None,
                motion_governor_scale_max=max(scales) if scales else None,
                motion_governor_below_one_count=sum(v < 1 - 1e-9 for v in scales),
                governor_interpretation='No recorded governor intervention; no admittance/governor benefit demonstrated' if scales and min(scales) >= 1 - 1e-9 else 'Assess recorded activation separately from task acceptance',
                stop_info=stop, stop_command_odom_heading_rad=float(np.arctan2(matrix[1][0], matrix[0][0])) if matrix else None,
                approach_body_command_min=np.min(approach, axis=0) if approach else None,
                approach_body_command_max=np.max(approach, axis=0) if approach else None,
                max_abs_body_command_after_stop=np.max(np.abs(after_stop), axis=0) if after_stop else None,
                final_body_command=rows[-1].get('body_command') if rows else None,
                terminal_event=events[-1] if events else None)


def raw_record(run, expected):
    index_path = run / 'proprio_200hz/index.json'
    index = read(index_path)
    if not index or not index.get('chunks'):
        raise ValueError('Missing raw 200Hz index/chunks')
    fields = ('step', 'time', 'root', 'q', 'q_cmd', 'upper_ref', 'action')
    arrays = {k: [] for k in fields}
    evidence = []
    for chunk in index['chunks']:
        # Resolve original absolute paths by local chunk name for copied trees.
        path = run / 'proprio_200hz' / Path(chunk['path']).name
        digest = sha(path)
        if digest != chunk['sha256']:
            raise ValueError('Raw SHA256 mismatch: ' + str(path))
        with np.load(path, allow_pickle=False) as data:
            count = len(data['time'])
            if count != chunk['samples']:
                raise ValueError('Chunk sample-count mismatch: ' + str(path))
            for key in fields:
                if len(data[key]) != count or not np.all(np.isfinite(data[key])):
                    raise ValueError('Invalid raw field: ' + key)
                arrays[key].append(data[key])
        evidence.append(dict(file=str(path), sha256=digest, samples=count))
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    step, times = arrays['step'], arrays['time']
    if not np.array_equal(step, np.arange(1, len(step) + 1)):
        raise ValueError('Missing/repeated physics steps')
    if not np.allclose(times, step * .005, rtol=0, atol=1e-8):
        raise ValueError('Physics time does not equal step/200')
    if len(times) > 1 and not np.allclose(np.diff(times), .005, rtol=0, atol=1e-8):
        raise ValueError('Non-contiguous 200Hz timestamps')
    if len(times) != expected:
        raise ValueError('Result native_steps differs from raw sample count')
    return arrays, dict(valid=True, samples=len(times), physics_hz=200,
                        interval_check='PASS' if len(times) > 1 else 'ONE_SAMPLE_NO_INTERVAL_TO_TEST',
                        first_time_s=float(times[0]), last_time_s=float(times[-1]), chunks=evidence)


def cloth_metrics(run, trace, contract, library):
    path = run / 'cloth_states.npz'
    if not path.exists():
        return dict(available=False, reason='NO_SAVED_CLOTH_HISTORY')
    with np.load(path, allow_pickle=False) as data:
        times, nodes = data['time'].copy(), data['positions'].copy()
    if np.any(np.diff(times) <= 0) or not np.all(np.isfinite(nodes)):
        raise ValueError('Invalid cloth history')
    ids = np.searchsorted(trace['time_s'], times)
    ids = np.minimum(ids, len(trace['time_s']) - 1)
    # Nearest recorded sample only; never interpolate physical states.
    previous = np.maximum(ids - 1, 0)
    ids = np.where(abs(trace['time_s'][previous] - times) < abs(trace['time_s'][ids] - times), previous, ids)
    matched = abs(trace['time_s'][ids] - times) <= 1e-7
    baseline_candidates = np.flatnonzero((times <= 14 + 1e-8) & matched)
    if not len(baseline_candidates):
        return dict(available=True, usable=False, reason='NO_REAL_PREEXTEND_FRAME_AT_OR_BEFORE_14S')
    b = int(baseline_candidates[-1])
    window = matched & (times >= times[b]) & np.isin(trace['phase'][ids], ['extend', 'hold'])
    if not window.any():
        return dict(available=True, usable=False, baseline_time_s=float(times[b]), reason='EXTEND_HOLD_NOT_RECORDED')
    delta = nodes[window].astype(float) - nodes[b].astype(float)
    tips = trace['tip'][ids[window]]
    tip_distance, vertex_distance = [], []
    body_ids = [contract['body_names'].index(s + '_rubber_hand') for s in ('left', 'right')]
    parts = (library or {}).get('parts', [])
    for frame, idx, handtips in zip(nodes[window], ids[window], tips):
        tree = cKDTree(frame)
        tip_distance.append(tree.query(handtips)[0])
        distances = []
        for hand, side in enumerate(('left', 'right')):
            part = next((v for v in parts if v['body_name'] == side + '_rubber_hand'), None)
            if part is None or 'vertices_body_m' not in part:
                distances.append(np.nan)
                continue
            body = body_ids[hand]
            vertices = rotation(trace['body_quat'][idx, body]).apply(part['vertices_body_m']) + trace['body_pos'][idx, body]
            distances.append(float(tree.query(vertices)[0].min()))
        vertex_distance.append(distances)
    tip_distance, vertex_distance = np.array(tip_distance), np.array(vertex_distance)
    return dict(available=True, usable=True, baseline_time_s=float(times[b]),
                baseline_age_from_14_s=float(14 - times[b]), frame_count=int(window.sum()),
                matched_frames=int(matched.sum()), unmatched_frames=int((~matched).sum()),
                extend_hold_time_s=[float(times[window][0]), float(times[window][-1])],
                max_node_displacement_mm=float(np.linalg.norm(delta, axis=-1).max() * 1000),
                max_abs_node_xyz_displacement_mm=(abs(delta).max(axis=(0, 1)) * 1000),
                final_mean_node_delta_xyz_mm=delta[-1].mean(axis=0) * 1000,
                final_node_displacement_p95_mm=float(np.quantile(np.linalg.norm(delta[-1], axis=-1), .95) * 1000),
                nearest_actual_tip_to_node_mm=tip_distance.min(axis=0) * 1000,
                nearest_sampled_native_hand_vertex_to_node_mm=vertex_distance.min(axis=0) * 1000,
                distance_definition='Discrete recorded node/hand-point distances; not continuous mesh separation or contact detection',
                interpretation='Gravity sag, body motion and contact may all deform cloth; deformation/proximity alone does not establish contact or traversability',
                source_file=str(path), sha256=sha(path))


def analyze_run(run, completion, library):
    result = read(run / 'ordinary_skill_result.json', {})
    config = read(run / 'run_config.json', {})
    native = read(run / 'summary.json', {})
    test, kind = config.get('ordinary_test', result.get('test')), config.get('foundation_contact')
    stage = job_stage(dict(ordinary_test=test, foundation_contact=kind))
    row = dict(id=run.name, run=str(run), stage=stage, ordinary_test=test, foundation_contact=kind, seed=config.get('seed'),
               result_sha256=sha(run / 'ordinary_skill_result.json'), native_steps=result.get('native_steps', 0),
               phase=result.get('phase'), checkpoint_status=completion.get('status'),
               physical_error=result.get('physical_error'), technical_error=result.get('technical_error') or
               (completion.get('reason') if completion.get('status') == 'TECHNICAL_FAILURE' else None),
               result_technical_error=result.get('technical_error'), failures=result.get('failures', []),
               technical_error_source='ordinary_skill_result.json' if result.get('technical_error') else
               'checkpoint TECHNICAL_FAILURE reason' if completion.get('status') == 'TECHNICAL_FAILURE' else None,
               worker_reported_max_depth_cm=np.asarray(result['peak_depth_behind_initial_plane_m']) * 100
               if result.get('peak_depth_behind_initial_plane_m') is not None else None,
               checkpoint_reason=completion.get('reason'), native_status=native.get('status'),
               native_resources=native.get('resource_peak'), actual_PPO_updates=native.get('actual_updates', 0),
               worker_reported_acceptance=result.get('acceptance'), certification_assigned=False,
               worker_reported_motion_quality=(result.get('acceptance') or {}).get('motion_quality'),
               acceptance_basis='Saved worker fields only; legacy reach/full_return does not establish motion_quality',
               new_labels_assigned=False, cohort_completed=result.get('phase') == 'complete', metrics=None)
    row['control_observations'] = control_observations(run, result)
    try:
        raw, integrity = raw_record(run, row['native_steps'])
        with np.load(run / 'standing_trace.npz', allow_pickle=False) as data:
            trace = {k: data[k].copy() for k in data.files}
        for key, rawkey in [('step', 'step'), ('time_s', 'time'), ('root', 'root')]:
            other = raw[rawkey][:, 0] if key == 'root' else raw[rawkey]
            if not np.array_equal(trace[key], other):
                raise ValueError('Trace/raw mismatch: ' + key)
        integrity['trace_sha256'] = sha(run / 'standing_trace.npz')
        integrity['trace_matches_raw_step_time_root'] = True
        row['integrity'] = integrity
        stopped = result.get('stop_info', {}).get('stopped_sim_time_s')
        if stopped is not None:
            tail = raw['root'][raw['time'] >= stopped - .5, 0].astype(float)
            row['control_observations']['stop_tail_window_s'] = .5
            row['control_observations']['stop_tail_max_root_linear_speed_mps'] = float(np.linalg.norm(tail[:, 7:10], axis=1).max())
            row['control_observations']['stop_tail_max_abs_root_yaw_rate_radps'] = float(abs(tail[:, 12]).max())
        contract = read(run / 'native_contract.json')
        body_ids = [contract['body_names'].index(s + '_rubber_hand') for s in ('left', 'right')]
        active = np.isin(trace['phase'], ['extend', 'hold', 'retract', 'final_settle'])
        extension = np.flatnonzero(trace['phase'] == 'extend')
        # Failed one-step run retains integrity evidence but has no invented motion metrics.
        if not len(extension):
            row['metric_disposition'] = 'CENSORED_NO_EXTEND; ' + ('one-step technical failure retained' if row['native_steps'] == 1 else 'no recorded extension or independent return measurement')
            return row, trace
        origin = float(trace['time_s'][extension[0]] - .005)
        baseline = (trace['time_s'] >= origin - 1) & (trace['time_s'] < origin - 1e-8)
        if not baseline.any():
            raise ValueError('No pre-extend baseline')
        initial = trace['tip'][baseline].astype(float).mean(axis=0)
        final = np.flatnonzero(trace['phase'] == 'final_settle')[-100:]
        root = raw['root'][:, 0].astype(float)
        arm_names = [side + '_' + joint + '_joint' for side in ('left', 'right')
                     for joint in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
        joint_ids = [contract['joint_names'].index(n) for n in arm_names]
        tracking = raw['q_cmd'][:, 0, joint_ids] - raw['q'][:, 0, joint_ids]
        metrics = dict(motion_origin_s=origin, initial_tip_world_m=initial,
                       extension_world_travel_mm=(trace['tip'][active, :, 0].max(axis=0) - initial[:, 0]) * 1000,
                       hand_height_span_mm=np.ptp(trace['tip'][active, :, 2], axis=0) * 1000,
                       pelvis_xyz_span_mm=np.ptp(root[active, :3], axis=0) * 1000,
                       pd_tracking_rms_each_arm_rad=[float(np.sqrt(np.mean(tracking[active, s:s+7] ** 2))) for s in (0, 7)],
                       return_3d_mm=None, return_orientation_world_deg=None,
                       return_orientation_torso_deg=None, body_indices=body_ids,
                       final_mean_window_samples=len(final), max_depth_behind_initial_plane_cm=None, phases={})
        # Plane is the recorded initial scene plane, not the deformed cloth surface.
        if result.get('initial_tip_gap_m') is not None and result.get('initial_tip_world_m') is not None:
            planes = np.asarray(result['initial_tip_world_m'])[:, 0] + np.asarray(result['initial_tip_gap_m'])
            if not np.allclose(planes, planes[0], rtol=0, atol=1e-6):
                raise ValueError('Recorded initial hand gaps disagree on scene plane')
            metrics['initial_plane_world_x_m'] = float(planes.mean())
            metrics['max_depth_behind_initial_plane_cm'] = (trace['tip'][active, :, 0].astype(float).max(axis=0) - planes) * 100
        for phase in ('extend', 'hold', 'retract', 'final_settle'):
            mask = trace['phase'] == phase
            if mask.any():
                metrics['phases'][phase] = dict(time_s=[float(trace['time_s'][mask][0]), float(trace['time_s'][mask][-1])],
                    tip_delta_xyz_mm=(trace['tip'][mask][-1] - trace['tip'][mask][0]) * 1000)
        hand_rot = [rotation(trace['body_quat'][:, b]) for b in body_ids]
        metrics['max_wrist_rotation_from_initial_deg'] = [float(np.max((r[active] * r[baseline].mean().inv()).magnitude()) * 180 / np.pi) for r in hand_rot]
        torso = rotation(trace['body_quat'][:, contract['body_names'].index('torso_link')])
        if len(final):
            metrics['return_3d_mm'] = np.linalg.norm(trace['tip'][final].astype(float).mean(axis=0) - initial, axis=1) * 1000
            metrics['return_last_sample_3d_mm'] = np.linalg.norm(trace['tip'][final[-1]].astype(float) - initial, axis=1) * 1000
            metrics['return_orientation_world_deg'] = [float((r[final].mean() * r[baseline].mean().inv()).magnitude() * 180 / np.pi) for r in hand_rot]
            metrics['return_orientation_torso_deg'] = [float(((torso[final].inv() * r[final]).mean() * (torso[baseline].inv() * r[baseline]).mean().inv()).magnitude() * 180 / np.pi) for r in hand_rot]
            reported = result.get('final_return_error_3d_m')
            metrics['worker_reported_return_mm'] = np.array(reported) * 1000 if reported else None
            metrics['return_difference_from_worker_mm'] = metrics['return_3d_mm'] - metrics['worker_reported_return_mm'] if reported else None
        row['metrics'] = metrics
        row['cloth'] = cloth_metrics(run, trace, contract, library)
        return row, trace
    except (ValueError, KeyError, OSError, IndexError) as error:
        row['integrity'] = dict(valid=False, error=str(error))
        row['metric_disposition'] = 'INVALID_OR_INCOMPLETE_EVIDENCE; not certified'
        return row, None


def figures(directory, rows, traces, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    fig, panels = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    sources = []
    v67 = out / 'queue/standing_v67_nowall_bounded/standing_trace.npz'
    if v67.exists():
        with np.load(v67) as data:
            trace = {k: data[k].copy() for k in ('time_s', 'tip')}
        sources.append(('V67 nowall (actual V68 snapshot/V11)', trace))
    sources.extend((r['id'], traces[r['id']]) for r in rows if r['id'] in traces and r.get('metrics') and ('v2_empty' in r['id'] or 'v3_empty' in r['id']))
    for label, trace in sources:
        t = trace['time_s']; mask = t >= 14
        baseline = (t >= 13) & (t < 14)
        if baseline.any():
            change = (trace['tip'][mask, 1, 2] - trace['tip'][baseline, 1, 2].astype(float).mean()) * 1000
            panels[0].plot(t[mask] - 14, change, label=label)
            if not label.startswith('V67'):
                panels[1].plot(t[mask] - 14, change, label=label)
    panels[0].set(ylabel='Right fixed-tip Z change (mm)', title='Actual right-hand height; separate recorded episodes')
    panels[1].set(xlabel='Recorded time minus 14 s', ylabel='Right fixed-tip Z change (mm)', title='V2 / V3 detail')
    for ax in panels:
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(directory / 'RIGHT_HEIGHT_V67_V2_V3.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for row in rows:
        trace = traces.get(row['id']); metric = row.get('metrics')
        if trace is None or not metric:
            continue
        t = trace['time_s']; mask = t >= metric['motion_origin_s']; initial = np.asarray(metric['initial_tip_world_m'])
        for h, side in enumerate(('L', 'R')):
            axes[0].plot(t[mask] - metric['motion_origin_s'], (trace['tip'][mask, h, 0] - initial[h, 0]) * 1000, label=row['id'] + ':' + side, alpha=.8)
            axes[1].plot(t[mask] - metric['motion_origin_s'], (trace['tip'][mask, h, 2] - initial[h, 2]) * 1000, alpha=.8)
    axes[0].set(ylabel='World X travel (mm)', title='Actual probe / hold / retract histories; no future padding')
    axes[1].set(xlabel='Recorded time after extend start (s)', ylabel='World Z change (mm)')
    for ax in axes:
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=6, ncol=2); fig.tight_layout()
    fig.savefig(directory / 'PROBE_RETRACT_CURVES.png', dpi=150); plt.close(fig)


def generate(root, report):
    out = root / 'outputs' / REL
    checkpoint_path = out / 'ORDINARY_SKILLS_CHECKPOINT.json'
    checkpoint_bytes = checkpoint_path.read_bytes() if checkpoint_path.exists() else b'{}'
    checkpoint = json.loads(checkpoint_bytes)
    night_path = out / 'ORDINARY_NIGHT_CHECKPOINT.json'
    night_bytes = night_path.read_bytes() if night_path.exists() else b'{}'
    night = json.loads(night_bytes)
    manifest_path = Path(checkpoint.get('manifest', out / 'ordinary_skill_queue_v3.json'))
    manifest_bytes = manifest_path.read_bytes() if manifest_path.exists() else b'{}'
    manifest = json.loads(manifest_bytes)
    manifest_history = [(p, read(p), sha(p)) for p in out.glob('ordinary_skill_queue_v*.json')]
    parent = next((m for _, m, digest in manifest_history if digest == manifest.get('parent_manifest_sha256')), {})
    initial = min((m for _, m, _ in manifest_history), key=lambda m: m.get('version', float('inf')), default={})
    jobs = manifest.get('jobs', [])
    parent_ids = {j['id'] for j in parent.get('jobs', [])}
    new_jobs = [j for j in jobs if j['id'] not in parent_ids]
    completed = {r['id']: r for r in checkpoint.get('completed', [])}
    library = read(out.parent / 'sim5090_v2/native_calibration01/native_collision_library_5090.json', {})
    rows, traces = [], {}
    for path in sorted((out / 'ordinary_skills_queue').glob('*/ordinary_skill_result.json')):
        row, trace = analyze_run(path.parent, completed.get(path.parent.name, {}), library)
        rows.append(row)
        if trace is not None:
            traces[row['id']] = trace
    timestamp = datetime.now(timezone.utc).isoformat()
    local_timestamp = datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()
    deadline = checkpoint.get('deadline_epoch')
    deadline_hkt = datetime.fromtimestamp(deadline, ZoneInfo('Asia/Hong_Kong')).isoformat() if deadline else None
    durable = {name: dict(path=str(report / name), exists=(report / name).exists(),
                         sha256=sha(report / name) if (report / name).exists() else None)
               for name in ('ORDINARY_SIM5090_V67_AUDIT.md', 'ORDINARY_SIM5090_V67_METRICS.json', 'ORDINARY_SIM5090_V67_LAW_CHECK.json')}
    backup = report / 'ordinary_skills_configs_v1'
    config_files = [dict(path=str(path), sha256=sha(path)) for path in sorted(backup.rglob('*')) if path.is_file()] if backup.exists() else []
    video = out / 'videos/06_ordinary_curtain_original_falcon_return.mp4'
    video06 = video_evidence(video, rows)
    render_calls = int(bool(video06['evidence']))
    allocation = manifest.get('native_allocation', checkpoint.get('native_allocation'))
    initial_allocation = initial.get('native_allocation')
    budget = dict(initial_native_allocation=initial_allocation, conditional_native_reserve_authorized=8,
                  total_native_allocation=allocation, reserve_released=manifest.get('repair_reserve_released', False),
                  released_reserve_calls=allocation - initial_allocation if allocation is not None and initial_allocation is not None else None,
                  registered_physical_tasks=len(jobs), latest_manifest_version=manifest.get('version'),
                  parent_registered_tasks=len(parent_ids), latest_appended_tasks=len(new_jobs),
                  reserved_video_render_calls=1, documented_render_native_calls=render_calls,
                  verified_video_count=int(video06['verified']),
                  registered_tasks_plus_reserved_render=len(jobs) + 1,
                  registration_within_allocation=(manifest.get('budget_event',{}).get('invocation_accounting',{}).get('projected_native_calls',len(jobs)+1)<=allocation) if allocation is not None else None,
                  invocation_accounting_at_registration=manifest.get('budget_event',{}).get('invocation_accounting'),
                  continuation_window=manifest.get('continuation_window'),prior_deadline_history=checkpoint.get('deadline_history',[]),
                  actual_queue_physics_native_invocations=checkpoint.get('native_invocations_used'),
                  saved_actual_result_count=len(rows), checkpoint_disposed_count=len(completed),
                  actual_queue_plus_documented_render_calls=checkpoint['native_invocations_used'] + render_calls if 'native_invocations_used' in checkpoint else None,
                  authorized_PPO_updates_unused=54,
                  actual_PPO_updates_from_saved_summaries=sum(r['actual_PPO_updates'] for r in rows),
                  note='Task IDs, physics invocations, result files, dependency skips and native rendering are separate counts; registered tasks are not completed successes',
                  budget_event=manifest.get('budget_event'))
    stats = {stage: dict(actual_result_count=sum(r['stage'] == stage for r in rows),
                         motion_program_complete_count=sum(r['stage'] == stage and r['cohort_completed'] for r in rows),
                         worker_acceptance_with_valid_completed_evidence_count=sum(r['stage'] == stage and accepted(r, ACCEPTANCE_FIELDS[stage]) for r in rows),
                         worker_motion_quality_true_with_valid_completed_evidence_count=sum(r['stage'] == stage and accepted(r, 'motion_quality') for r in rows),
                         recorded_physics_steps=sum(r['native_steps'] for r in rows if r['stage'] == stage)) for stage in STAGES}
    for stage in STAGES:
        stats[stage]['queued_not_disposed_count'] = sum(
            job_stage(job) == stage and job['id'] not in completed for job in jobs)
        stats[stage]['dependency_not_accepted_count'] = sum(job_stage(job) == stage and completed.get(job['id'], {}).get('status') == 'DEPENDENCY_NOT_ACCEPTED' for job in jobs)
    by_id = {r['id']: r for r in rows}
    queued_jobs = [dict(id=j['id'], stage=job_stage(j), requires_acceptance=j.get('requires_acceptance', []),
                        saved_result=j['id'] in by_id, checkpoint_status=completed.get(j['id'], {}).get('status'),
                        current=j['id'] == checkpoint.get('current_job')) for j in jobs]
    # Retain prior component evidence after later manifests append unrelated repairs.
    evidence_jobs = {j['id']: j for j in jobs}
    for row in rows:
        if row['id'] not in evidence_jobs:
            evidence_jobs[row['id']] = dict(read(Path(row['run']) / 'run_config.json', {}), id=row['id'])
    component_jobs = []
    for job in evidence_jobs.values():
        protocol_path = Path(job['standing_protocol']) if job.get('standing_protocol') else None
        protocol = read(protocol_path, {}) if protocol_path else {}
        actual = by_id.get(job['id'], {})
        component_jobs.append(dict(id=job['id'], stage=job_stage(job),
            foundation_contact=job.get('foundation_contact'), seed=job.get('seed'),
            protocol_path=str(protocol_path) if protocol_path else None,
            protocol_sha256=sha(protocol_path) if protocol_path and protocol_path.exists() else None,
            protocol_schema=protocol.get('schema'),
            parent_protocol_sha256=protocol.get('parent_sha256'),
            heading_rate_cap_rad_s=protocol.get('heading_rate_cap_rad_s'),
            legal_velocity_reference_governor=protocol.get('legal_velocity_reference_governor', False),
            requires_acceptance=job.get('requires_acceptance', []), saved_result=job['id'] in by_id,
            status=completed.get(job['id'], {}).get('status', 'RUNNING_UNVERIFIED' if job['id'] == checkpoint.get('current_job') else 'SAVED_RESULT' if actual else 'UNTESTED'),
            physical_error=actual.get('physical_error'), technical_error=actual.get('technical_error'),
            worker_reported_acceptance=actual.get('worker_reported_acceptance'),
            integrity_valid=actual.get('integrity', {}).get('valid'),
            motion_governor_scale_min=actual.get('control_observations', {}).get('motion_governor_scale_min'),
            motion_governor_below_one_count=actual.get('control_observations', {}).get('motion_governor_below_one_count')))
    capabilities = dict(full_return_demonstrated_ids=[r['id'] for r in rows if accepted(r, 'full_return') and (r.get('metrics') or {}).get('return_3d_mm') is not None],
                        ordinary_cloth_full_return_ids=[r['id'] for r in rows if r['stage'] == 'ordinary_probe' and accepted(r, 'full_return') and (r.get('metrics') or {}).get('return_3d_mm') is not None],
                        stage_success_counts={s: v['worker_acceptance_with_valid_completed_evidence_count'] for s, v in stats.items()},
                        automatic_certification=False, model_comparison_in_scope=False,
                        interpretation='Normal-residual controlled full return is demonstrated in listed actual episodes. Future queued RGBD/side/pass tasks do not constitute success.')
    repairs = dict(manifest_version=manifest.get('version'), source_snapshot=manifest.get('source_snapshot'),
                   registration_reason=manifest.get('reason'), repair_reserve_release_reason=manifest.get('repair_reason'),
                   status='ASSESS_PER_COMPONENT_AND_ACTUAL_ID; no blanket fixed claim',
                   latest_append_status='NO_SAVED_RESULT' if not any(j['id'] in by_id for j in new_jobs) else 'SEE_SAVED_PER_TASK_RESULTS',
                   intended_change=manifest.get('reason') or manifest.get('repair_reason') or 'Read latest registration and per-component actual evidence',
                   component_selection_scope='All registered and saved actual IDs; protocol schema/fields and scene distinguish coordinate, governor, heading and matched empty controls',
                   validation_note='Registration/source changes express intended behavior, not demonstrated repair effectiveness',
                   appended_job_ids=[j['id'] for j in new_jobs],
                   controlled_pass_dependencies=[j for j in component_jobs if j['stage'] == 'pass'])
    repairs['virtual_frame_correction'] = [j for j in component_jobs if j['stage'] == 'virtual_approach' and
        'COORDINATE_REPAIR' in (j['protocol_schema'] or '') and j['heading_rate_cap_rad_s'] is None]
    repairs['governed_probe'] = [j for j in component_jobs if j['stage'] == 'ordinary_probe' and j['legal_velocity_reference_governor']]
    repairs['heading_command_calibration'] = [j for j in component_jobs if j['stage'] == 'virtual_approach' and j['heading_rate_cap_rad_s'] is not None]
    repairs['heading_dependent_dock'] = [j for j in component_jobs if j['stage'] == 'dock' and j['heading_rate_cap_rad_s'] is not None]
    repairs['matched_empty_controls'] = [dict(j, matched_cloth_job_ids=[p['id'] for p in component_jobs
        if p['protocol_sha256'] == j['parent_protocol_sha256'] and p['foundation_contact'] == 'normal' and p['seed'] == j['seed']])
        for j in component_jobs if j['stage'] == 'empty_protected_advance' and 'MATCHED_EMPTY_ADVANCE' in (j['protocol_schema'] or '')]
    repairs['matched_empty_scope_note'] = 'Matched empty protected advance is a control experiment; its completion/acceptance cannot establish curtain passage, docking or navigation'
    repairs['heading_scope_note'] = 'V6 separately tests heading caps 0.2/0.3 rad/s within the owner-stated original training range; queued calibration and dependent dock are not demonstrated autonomous docking'
    resume = f'{"/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python"} {root}/scripts/round4070_g/run_sim5090_ordinary_skills_queue.py --manifest {checkpoint.get("manifest", "LATEST_MANIFEST_NOT_RECORDED")} --recover'
    result = dict(schema='SIM5090_ORDINARY_CURTAIN_ACTUAL_AUDIT_V1', generated_utc=timestamp, generated_hkt=local_timestamp,
                  analyzer_sha256=sha(__file__), checkpoint_path=str(checkpoint_path), checkpoint_sha256=hashlib.sha256(checkpoint_bytes).hexdigest(),
                  manifest_path=str(manifest_path), manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  manifest_matches_checkpoint_hash=hashlib.sha256(manifest_bytes).hexdigest() == checkpoint.get('manifest_sha256'),
                  checkpoint_capture_note='Checkpoint bytes captured once before scanning results; a running service may advance afterward',
                  checkpoint_snapshot={k: checkpoint.get(k) for k in ('heartbeat_utc', 'status', 'current_job', 'worker_pid', 'runner_pid', 'remaining_jobs', 'manifest', 'manifest_sha256', 'native_invocations_used', 'native_physics_steps', 'research_complete')},
                  night_service=dict(service='sim5090-ordinary-rolling.service' if night.get('fixed_campaign_deadline') is False else 'sim5090-ordinary-skills-night.service', checkpoint_path=str(night_path),
                      checkpoint_sha256=hashlib.sha256(night_bytes).hexdigest(), snapshot=night,
                      deadline_hkt=deadline_hkt, video06_path=str(video), video06_file_exists=video.exists(),
                      video06_reserved_native_calls=1, current_state_from_checkpoint=night.get('status'),
                      video06=video06, rendering_is_separate_from_physics=True,
                      future_actions_are_not_completed_evidence=True),
                  cohort_incomplete=bool(checkpoint.get('remaining_jobs') or checkpoint.get('current_job') or any(stats[s]['actual_result_count'] == 0 for s in STAGES)),
                  stage_actual_counts=stats, budget=budget, capability_summary=capabilities,
                  repair_validation=repairs, registered_jobs=queued_jobs,
                  resume_command=resume, automatic_certification=False, new_labels=False,
                  precision_note='毫米为保存仿真状态的计算单位；微米级数值回位不代表传感器或硬件精度。',
                  v67_comparison=dict(id='standing_v67_nowall_bounded', source_snapshot='queue_sources_v68', protocol='standing_protocol_v11_encoder_retreat.json', evidence='PROGRESS_CHECKPOINT.json launches[161].argv', separate_episode=True),
                  durable_v67_evidence=durable, config_backup=dict(directory=str(backup), files=config_files),
                  planned_stage_order=list(STAGES), runs=rows)
    report.mkdir(parents=True, exist_ok=True)
    (report / 'ORDINARY_CURTAIN_ACTUAL_RESULTS.json').write_text(json.dumps(finite(result), ensure_ascii=False, indent=2) + '\n')
    columns = ['id', 'stage', 'seed', 'native_steps', 'checkpoint_status', 'phase', 'integrity_valid', 'stage_accepted', 'full_return_accepted', 'worker_reported_motion_quality', 'left_max_depth_cm', 'right_max_depth_cm', 'left_height_span_mm', 'right_height_span_mm', 'left_return_3d_mm', 'right_return_3d_mm', 'left_return_orientation_deg', 'right_return_orientation_deg', 'governor_scale_min', 'governor_activated_rows', 'actual_PPO_updates', 'physical_error', 'technical_error', 'resources_json']
    with (report / 'ORDINARY_CURTAIN_ACTUAL_RESULTS.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator='\n'); writer.writeheader()
        for row in rows:
            flat = {k: row.get(k) for k in columns}; m = row.get('metrics') or {}
            flat['integrity_valid'] = row.get('integrity', {}).get('valid', False)
            flat['stage_accepted'] = accepted(row, ACCEPTANCE_FIELDS.get(row['stage'], ''))
            flat['full_return_accepted'] = accepted(row, 'full_return')
            flat['governor_scale_min'] = row['control_observations']['motion_governor_scale_min']
            flat['governor_activated_rows'] = row['control_observations']['motion_governor_below_one_count']
            for field, pair in [('max_depth_behind_initial_plane_cm', ('left_max_depth_cm', 'right_max_depth_cm')), ('hand_height_span_mm', ('left_height_span_mm', 'right_height_span_mm')), ('return_3d_mm', ('left_return_3d_mm', 'right_return_3d_mm')), ('return_orientation_world_deg', ('left_return_orientation_deg', 'right_return_orientation_deg'))]:
                values = m.get(field)
                for i, key in enumerate(pair):
                    flat[key] = values[i] if values is not None else None
            flat['resources_json'] = json.dumps(row['native_resources']); writer.writerow(flat)
    lines = ['# 普通帘幕技能实际结果（CPU只读分析）', '', f'生成HKT：{local_timestamp}；UTC：{timestamp}；队列checkpoint心跳：{checkpoint.get("heartbeat_utc")}。',
             f'当前状态：{checkpoint.get("status")}；任务：{checkpoint.get("current_job")}；待执行：{checkpoint.get("remaining_jobs")}。这是当前队列快照，未完成阶段不外推。', '',
             f'Native当前登记容量{allocation}；历史初始{initial_allocation}及条件修复额度保留，新增容量逐版本登记，不重置旧调用。执行政策={manifest.get("execution_policy",{}).get("mode","LEGACY_BOUNDED")}。历史剩余54个PPO更新不作为永久上限；保存summary的实际PPO更新总数={budget["actual_PPO_updates_from_saved_summaries"]}。模型比较不属本阶段；不自动认证、不新增监督标签。', '',
             f'当前执行服务checkpoint：PID={night.get("pid")}，状态={night.get("status")}，心跳UTC={night.get("heartbeat_utc")}；runner PID={checkpoint.get("runner_pid")}，worker PID={checkpoint.get("worker_pid")}，当前记录物理步={checkpoint.get("native_physics_steps")}。OWNER_ROLLING政策采用sim5090-ordinary-rolling.service，无固定整轮截止；历史截止HKT={deadline_hkt}仅保留旧账本语义。',
             f'当前manifest V{manifest.get("version")}：累计登记任务ID {len(jobs)}（父版本{len(parent_ids)}＋本次追加{len(new_jobs)}），保留所有未启动依赖跳过ID。登记当时的调用核算（历史快照，不是当前待运行数）：{budget["invocation_accounting_at_registration"]}；在总额度{allocation}内={budget["registration_within_allocation"]}。登记数不等于调用数或完成数；当前剩余队列见上方checkpoint。',
             f'本次登记追加Native额度={(manifest.get("budget_event") or {}).get("additional_native_invocations")}；变更范围直接读取manifest.reason：{repairs["intended_change"]}。',
             f'已用队列物理Native调用={budget["actual_queue_physics_native_invocations"]}；另有记录的视频Native渲染={render_calls}，其中已验证视频={budget["verified_video_count"]}；合计调用={budget["actual_queue_plus_documented_render_calls"]}。保存实际结果={len(rows)}，checkpoint已处置={len(completed)}，依赖跳过不算物理成功。',
             f'Video06：侧录状态={video06["evidence"].get("status")}，MP4及源文件哈希核对={video06["verified"]}；{video06["evidence"].get("frames")}帧，{video06["evidence"].get("duration_s")}秒，{video06["evidence"].get("fps")}fps，{video06["evidence"].get("width")}×{video06["evidence"].get("height")}，黑帧={video06["evidence"].get("black_frames")}。',
             f'视频源={video06["evidence"].get("source")}；真实受控部分探测＋完整回位，非导航。full_return={video06["source_full_return"]}，ordinary_probe={video06["source_ordinary_probe_accepted"]}；不重执行物理、不插值。所有者报告已查3帧，全身可见；分析器核对保存哈希，不另作视觉认证。',
             f'MP4 SHA256：`{video06["evidence"].get("mp4_sha256")}`。当前服务已进入物理队列的状态以checkpoint为准，未来任务不计为已完成。', '',
             '|阶段|实际结果数|程序结束数|原阶段验收且完整有效数|原motion_quality真且完整有效数|依赖未通过数|记录物理步|待处置数|', '|---|---:|---:|---:|---:|---:|---:|---:|']
    lines += [f'|{s}|{v["actual_result_count"]}|{v["motion_program_complete_count"]}|{v["worker_acceptance_with_valid_completed_evidence_count"]}|{v["worker_motion_quality_true_with_valid_completed_evidence_count"]}|{v["dependency_not_accepted_count"]}|{v["recorded_physics_steps"]}|{v["queued_not_disposed_count"]}|' for s, v in stats.items()]
    lines += ['', '|实际ID|步数|原始有效|原阶段验收/完整回位|原motion_quality|最大深度L/R(cm)|手高跨度L/R(mm)|独立3D回位L/R(mm)|回位姿态L/R(°)|physical_error|technical_error|', '|---|---:|---|---|---|---|---|---|---|---|---|']
    def pair(values):
        return '/'.join(f'{v:.6f}' for v in values) if values is not None else '未观察到/截断'
    for row in rows:
        m = row.get('metrics') or {}
        error = lambda v: str(v).replace('|', '\\|').replace('\n', ' ') if v else '—'
        quality = row['worker_reported_motion_quality']
        lines.append(f'|{row["id"]}|{row["native_steps"]}|{row.get("integrity", {}).get("valid", False)}|{accepted(row, ACCEPTANCE_FIELDS.get(row["stage"], ""))}/{accepted(row, "full_return")}|{quality if quality is not None else "未记录（旧标准）"}|{pair(m.get("max_depth_behind_initial_plane_cm"))}|{pair(m.get("hand_height_span_mm"))}|{pair(m.get("return_3d_mm"))}|{pair(m.get("return_orientation_world_deg"))}|{error(row["physical_error"])}|{error(row["technical_error"])}|')
    legacy = [r for r in rows if r['cohort_completed'] and r['worker_reported_motion_quality'] is None]
    for row in legacy:
        lines += ['', f'`{row["id"]}`属于旧验收标准的中间结果：原reach/full_return保留，但未记录motion_quality，不能称为运动质量通过。实测手高跨度L/R={pair((row.get("metrics") or {}).get("hand_height_span_mm"))}mm；V2右手约113mm的起伏仍是已观察问题。']
    guarded = [r['id'] for r in rows if r['physical_error'] == 'HAND_SURFACE_NEARFIELD_SPEED_LIMIT']
    lines += ['', f'能力边界：原始正常残差控制的完整回位已有实际证据，普通布料episode为{capabilities["ordinary_cloth_full_return_ids"]}；它不等于普通探测深度验收或导航成功。RGBD dock成功={stats["dock"]["worker_acceptance_with_valid_completed_evidence_count"]}，侧身成功={stats["side"]["worker_acceptance_with_valid_completed_evidence_count"]}，全身穿越成功={stats["pass"]["worker_acceptance_with_valid_completed_evidence_count"]}；排队及未测任务不计成功。',
              f'近帘保护停止实际ID：{guarded}。V4 .405站位两次右手表面速度保护均在extend阶段触发，未完整回位；未降低保护阈值。停止前达到的深度不作为成功，未记录final_settle不补造回位误差。',
              f'最新登记V{manifest.get("version")}的验证状态：{repairs["status"]}。组件按全部已登记及实际ID、协议schema和字段分别选择；V5证据保留，后续heading任务不归为坐标修正。受控T1–T4全部版本的依赖见下，实际失败和未测任务均保留：', '']
    def component_status(entries):
        keys = ('id', 'status', 'saved_result', 'heading_rate_cap_rad_s', 'motion_governor_scale_min', 'physical_error', 'technical_error', 'requires_acceptance', 'matched_cloth_job_ids')
        return json.dumps([{k: j.get(k) for k in keys} for j in entries], ensure_ascii=False)
    lines += [f'V5坐标修正实际状态：{component_status(repairs["virtual_frame_correction"])}。参考速度调节探测实际状态：{component_status(repairs["governed_probe"])}。', '',
              f'V6 heading单独测试：{component_status(repairs["heading_command_calibration"])}。依赖heading接近停止的dock任务：{component_status(repairs["heading_dependent_dock"])}。',
              'V6的0.2/0.3rad/s上限位于所有者确认的原训练yaw范围[-1,1]内；本报告只读取协议及实际结果，不测试或修改控制器。尚未执行或仍在执行的heading/dock任务不计成功。', '']
    lines += [f'空场景protected-advance对照：{component_status(repairs["matched_empty_controls"])}。协议parent SHA及seed定位T1机器人初态、seed7320、参考程序及虚拟保护平面；实际执行源版本以attempt manifest为准。V9执行已包含航向里程计修复，因此不能作为与旧V5仅改变布料的严格配对因果实验。独立列为empty_protected_advance，不计为帘幕pass成功。未测结果不外推。', '']
    for row in rows:
        obs = row['control_observations']; m = row.get('metrics') or {}
        if row['stage'] == 'ordinary_probe' and accepted(row, 'full_return') and obs['motion_governor_scale_min'] is not None:
            lines += [f'`{row["id"]}`：实际{row["native_steps"]}步，深度L/R={pair(m.get("max_depth_behind_initial_plane_cm"))}cm，完整回位；手高跨度L/R={pair(m.get("hand_height_span_mm"))}mm，root XYZ跨度={m.get("pelvis_xyz_span_mm").tolist()}mm。运动段governor最小/最大scale={obs["motion_governor_scale_min"]}/{obs["motion_governor_scale_max"]}，小于1的记录数={obs["motion_governor_below_one_count"]}。', '']
            if obs['motion_governor_scale_min'] == 1 and 'bent' in row['id']:
                lines += ['本次结果支持弯臂参考工作空间与姿态协调；调节器未激活，不能归功于admittance或参考速度调节收益。单次完成不证明其他场景成功。', '']
        if row['stage'] == 'virtual_approach' and obs['stop_info'].get('control_escape_reason'):
            lines += [f'`{row["id"]}`：{row["native_steps"]}步，走廊/航向保护停止后中止；停止命令时odom航向={obs["stop_command_odom_heading_rad"]:.6f}rad，approach命令最小/最大={finite(obs["approach_body_command_min"])}/{finite(obs["approach_body_command_max"])}。制动期间最大绝对命令={finite(obs["max_abs_body_command_after_stop"])}，最终命令={obs["final_body_command"]}；末尾0.5秒root最大线速度={obs.get("stop_tail_max_root_linear_speed_mps")}m/s，最大yaw rate={obs.get("stop_tail_max_abs_root_yaw_rate_radps")}rad/s。有停止/制动记录，接近未成功；virtual任务不计RGBD结果。', '']
    lines += [f'- `{j["id"]}` → `{json.dumps(j["requires_acceptance"], ensure_ascii=False)}`；实际保存结果={j["saved_result"]}。' for j in repairs['controlled_pass_dependencies']]
    lines += ['', '原始证据有效不代表动作被验收。最大深度用实际手端X最大值相对记录初始帘平面独立计算（空场景为虚拟平面），不是形变后表面的穿透深度。物理错误与技术错误分别保留；首个1步失败的技术原因来自checkpoint，原始result空值另存JSON。',
              '原始index逐块校验SHA256、样本数、step与200Hz时间连续性，并核对trace。1步技术失败保留为截断结果，其dt无相邻区间可检验，不补造前伸或回位。无summary时资源和训练更新证据缺失，不能解释为完整运行。',
              '回位采用前伸前1秒基线与final_settle最后100个实际200Hz样本，位置以float64独立重算；手部索引由native_contract的body_names查找，姿态比较世界系和躯干系四元数平均姿态的测地角。毫米是保存仿真状态的计算单位，微小数值回位不代表硬件精度。',
              '布料以14秒之前最近真实帧为基线，与extend/hold同时间戳的真实手端及原生手部凸包顶点比较。输出节点形变和离散最近距离；重力下垂、接触与身体运动不能只凭形变或距离区分。该距离不是连续表面间隙或接触认证。具体值、原生summary资源见JSON。',
              'V67比较精确来源：standing_v67_nowall_bounded，实际queue_sources_v68 / protocol V11；与V2、V3是独立episode。RIGHT_HEIGHT_V67_V2_V3.png以真实t=14s对齐；PROBE_RETRACT_CURVES.png显示实际X/Z运动，截断处不填充未来。', '',
              '持久审计：[V67审计](ORDINARY_SIM5090_V67_AUDIT.md)、[实际指标](ORDINARY_SIM5090_V67_METRICS.json)、[控制律验证](ORDINARY_SIM5090_V67_LAW_CHECK.json)。配置备份：[ordinary_skills_configs_v1](ordinary_skills_configs_v1)，含协议、T1–T4及短帘几何/质量配置；文件哈希清单见JSON。', '',
              '![右手高度](ORDINARY_SKILL_FIGURES/RIGHT_HEIGHT_V67_V2_V3.png)', '![探测撤回](ORDINARY_SKILL_FIGURES/PROBE_RETRACT_CURVES.png)', '',
              '保留服务checkpoint状态；以下仅记录显式恢复命令，本分析器没有执行：', '', '```bash', resume, '```', '',
              '输入字段：ordinary_skill_result.json、summary.json、run_config.json、native_contract.json；proprio_200hz/index.json和其chunk的step/time/root/q/q_cmd/upper_ref/action；standing_trace的phase/tip/body_pos/body_quat；cloth_states的time/positions；ordinary_commands.json的rows/governor_scale/body_command/odometry及events。原始结果、旧报告及场景资产不改写。']
    (report / 'ORDINARY_CURTAIN_SKILLS_RESULTS_ZH.md').write_text('\n'.join(lines) + '\n')
    figures(report / 'ORDINARY_SKILL_FIGURES', rows, traces, out)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--report', type=Path, help='Defaults to research/.../sim5090_skills_v1')
    args = parser.parse_args(argv)
    result = generate(args.root.resolve(), args.report or args.root / 'research' / REL)
    print(json.dumps(dict(generated_utc=result['generated_utc'], runs=len(result['runs']), cohort_incomplete=result['cohort_incomplete'], stages=result['stage_actual_counts']), ensure_ascii=False))


if __name__ == '__main__':
    main()
