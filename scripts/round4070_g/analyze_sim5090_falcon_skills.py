"""Physical capability metrics from actual saved native telemetry, not reward."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
from run_sim5090_v1 import read, write, sha


def analyze(run):
    run = Path(run)
    data = read(run/'telemetry.json')
    summary = read(run/'summary.json')
    config = read(run/'run_config.json')
    stop_window_start=float(config.get('episode_s',42))-3 if config.get('goal_feedback') else 39.
    rows = []
    for env in sorted({r['env'] for r in data}):
        records = [r for r in data if r['env'] == env and r['time_s'] >= 10]
        if not records:
            continue
        # Exclude later repeats after the first reset from an evaluation profile.
        ends = [r for r in summary['actual_episode_results'] if r['env'] == env]
        first = ends[0] if ends else None
        first_reset = next((i for i in range(1, len(records)) if records[i]['time_s'] < records[i-1]['time_s']), len(records))
        records = records[:first_reset]
        hands = np.array([r['hand_world'] for r in records])
        local = np.array([r['hand_relative'] for r in records])
        base = np.array([r['base_pos'] for r in records])
        vel = np.array([r['hand_velocity'] for r in records])
        stand = [r for r in records if 10 <= r['time_s'] < 12]
        stopped = [r for r in records if r['time_s'] >= stop_window_start]
        lateral=[r for r in records if r['time_s']>=29]
        lateral_x_drift=max((abs(r['base_pos'][0]-lateral[0]['base_pos'][0]) for r in lateral),default=0.)
        row = dict(env=env, commanded_height_m=records[0]['commanded_height'],
            shoulder_pitch_rad=records[0]['pitch'],
            finished_program=bool(first and first['completed_motion_program']),
            technical_failure=first.get('technical_failure') if first else 'INCOMPLETE',
            pelvis_height_mean_m=float(np.mean([r['pelvis_height_m'] for r in records])),
            pelvis_height_min_m=float(np.min([r['pelvis_height_m'] for r in records])),
            knee_left_mean_rad=float(np.mean([r['knee_left_rad'] for r in records])),
            knee_right_mean_rad=float(np.mean([r['knee_right_rad'] for r in records])),
            torso_tilt_rms=float(np.sqrt(np.mean([r['torso_tilt_proxy']**2 for r in records]))),
            hand_forward_min_each_m=local[:, :, 0].min(0).tolist(),
            hand_height_mean_each_m=hands[:, :, 2].mean(0).tolist(),
            hand_forward_world_range_each_m=np.ptp(hands[:, :, 0], axis=0).tolist(),
            hand_speed_p99_mps=float(np.quantile(np.linalg.norm(vel, axis=-1), .99)),
            hand_acceleration_p99_mps2=float(np.quantile([r['hand_accel_mps2'] for r in records], .99)),
            upper_tracking_rmse_rad=float(np.mean([r['upper_tracking_rmse_rad'] for r in records])),
            raw_pd_effort_ratio_p99=float(np.quantile([r['raw_pd_effort_ratio'] for r in records], .99)),
            forward_advance_m=float(np.max(base[:, 0])-base[0, 0]),
            lateral_final_error_m=float(abs(records[-1]['lateral_error_m'])),
            lateral_max_x_drift_m=float(lateral_x_drift),
            stopped_base_drift_m=float(np.linalg.norm(np.array(stopped[-1]['base_pos'])[:2]-np.array(stopped[0]['base_pos'])[:2])) if len(stopped)>1 else None,
            stand_hand_speed_rms_mps=float(np.sqrt(np.mean(np.square([r['hand_velocity'] for r in stand])))) if stand else None)
        # A completed program is not the same as meeting capability criteria.
        row['basic_motion_gate'] = bool(row['finished_program'] and
            min(row['hand_forward_min_each_m']) > .10 and min(row['hand_height_mean_each_m']) >= .95 and
            row['torso_tilt_rms'] < .15 and row['lateral_final_error_m'] < .08 and
            row['forward_advance_m'] >= .15 and row['raw_pd_effort_ratio_p99'] <= 1.05)
        row['goal_motion_gate']=bool(row['basic_motion_gate'] and lateral_x_drift<=.10)
        rows.append(row)
    write(run/'capability_metrics.json', dict(rows=rows, source_summary_sha256=sha(run/'summary.json'),
        analyzer_sha256=sha(Path(__file__)),stopped_window_start_s=stop_window_start,
        all_profiles_pass=bool(rows and all(r['basic_motion_gate'] for r in rows)),
        note='Exploratory capability screen; no cloth contact/passage or hardware certification'))
    with (run/'capability_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]) if rows else ['no_rows'], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('run', type=Path);a=p.parse_args()
    for r in analyze(a.run):
        print(r)
