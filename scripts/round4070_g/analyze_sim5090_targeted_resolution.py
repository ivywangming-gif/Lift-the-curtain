"""Append-only analysis for Experiment A targeted S4 resolution."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
QUEUE = BASE / 'ordinary_skills_queue'
OUT = ROOT / 'research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/final_targeted_resolution_20261211'
RUNS = sorted(QUEUE.glob('expa_infrastructure_closure_v1_matched_*'))


def read(p):
    return json.loads(Path(p).read_text())


def metrics(run: Path):
    config = read(run / 'run_config.json')
    protocol = read(config['standing_protocol'])
    result = read(run / 'ordinary_skill_result.json')
    z = np.load(run / 'standing_trace.npz', allow_pickle=True)
    t, phase = z['time_s'], z['phase']
    final = phase == 'final_settle'
    tail = final & (t >= t[final].max() - 1.) if final.any() else np.zeros(len(t), bool)
    post = np.isin(phase, ['retract', 'final_settle'])
    p95 = lambda key, mask: float(np.percentile(np.linalg.norm(z[key][mask], axis=-1), 95)) if mask.any() else None
    root_speed = np.linalg.norm(z['root'][:, 7:10], axis=-1)
    root_angular_speed = np.linalg.norm(z['root'][:, 10:13], axis=-1)
    return dict(
        run=run.name, condition=protocol.get('matched_condition'), repeat=protocol.get('matched_repeat'),
        native_steps=result.get('native_steps'), physical_error=result.get('physical_error'),
        technical_error=result.get('technical_error'), full_return=result.get('acceptance', {}).get('full_return'),
        motion_quality=result.get('acceptance', {}).get('motion_quality'),
        retract_root_delta_x_m=float(z['root'][post][-1, 0] - z['root'][post][0, 0]),
        retract_root_ptp_x_m=float(np.ptp(z['root'][post, 0])),
        final_root_xy_span_m=float(np.max(np.ptp(z['root'][tail, :2], axis=0))),
        final_hand_link_speed_p95_mps=p95('hand_link_velocity', tail),
        final_hand_angular_speed_p95_rps=p95('hand_link_angular_velocity', tail),
        final_root_speed_p95_mps=float(np.percentile(root_speed[tail], 95)) if tail.any() else None,
        final_root_angular_speed_p95_rps=float(np.percentile(root_angular_speed[tail], 95)) if tail.any() else None,
        final_foot_speed_p95_mps=p95('foot_velocity', tail),
        max_air_time_s=float(np.max(z['foot_current_air_time'][post])) if post.any() else None,
        peak_depth_m=result.get('peak_depth_behind_initial_plane_m'),
        trace=str(run / 'standing_trace.npz'), result_path=str(run / 'ordinary_skill_result.json'),
    )


def write_timeline(rows):
    """Export one common time axis for loading, retract and final recovery."""
    import csv
    fields = [
        'run', 'condition', 'repeat', 'time_s', 'phase',
        'root_x_m', 'root_y_m', 'root_z_m', 'root_linear_speed_mps',
        'root_angular_speed_rps', 'max_hand_link_speed_mps',
        'max_hand_angular_speed_rps', 'max_foot_speed_mps',
        'max_air_time_s', 'tilt_rad', 'command_vx_mps', 'command_vy_mps',
        'left_palm_x_relative_root_m', 'right_palm_x_relative_root_m',
    ]
    path = OUT / 'S4_MATCHED_ABC_TIMELINE.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            z = np.load(row['trace'], allow_pickle=True)
            # Keep 50 Hz from the native 200 Hz record; all phases remain.
            for i in range(0, len(z['time_s']), 4):
                root = z['root'][i]
                palms = z['palm'][i]
                writer.writerow({
                    'run': row['run'], 'condition': row['condition'],
                    'repeat': row['repeat'], 'time_s': float(z['time_s'][i]),
                    'phase': str(z['phase'][i]),
                    'root_x_m': float(root[0]), 'root_y_m': float(root[1]),
                    'root_z_m': float(root[2]),
                    'root_linear_speed_mps': float(np.linalg.norm(root[7:10])),
                    'root_angular_speed_rps': float(np.linalg.norm(root[10:13])),
                    'max_hand_link_speed_mps': float(np.linalg.norm(z['hand_link_velocity'][i], axis=-1).max()),
                    'max_hand_angular_speed_rps': float(np.linalg.norm(z['hand_link_angular_velocity'][i], axis=-1).max()),
                    'max_foot_speed_mps': float(np.linalg.norm(z['foot_velocity'][i], axis=-1).max()),
                    'max_air_time_s': float(np.max(z['foot_current_air_time'][i])),
                    'tilt_rad': float(z['tilt'][i]),
                    'command_vx_mps': float(z['command'][i, 0]),
                    'command_vy_mps': float(z['command'][i, 1]),
                    'left_palm_x_relative_root_m': float(palms[0, 0] - root[0]),
                    'right_palm_x_relative_root_m': float(palms[1, 0] - root[0]),
                })
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'FIGURES').mkdir(exist_ok=True)
    rows = [metrics(p) for p in RUNS if (p / 'standing_trace.npz').exists()]
    with (OUT / 'S4_MATCHED_ABC_RESULTS.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    write_timeline(rows)
    # Common full timeline: loading before release and the post-retract
    # dynamics are visible on the same axes; C is the no-wall control.
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=False)
    colors = {'A_S4': '#b23a48', 'B_BARE_WALL': '#2563a8', 'C_NO_WALL': '#2a8c5a'}
    for row in rows:
        z = np.load(row['trace'], allow_pickle=True); t, ph = z['time_s'], z['phase']
        post = np.isin(ph, ['retract', 'final_settle'])
        label = f"{row['condition']} r{row['repeat']}"
        root0 = z['root'][0, 0]
        ax[0].plot(t, (z['root'][:, 0] - root0) * 1000., color=colors[row['condition']], alpha=.35, label=label)
        ax[1].plot(t, np.linalg.norm(z['hand_link_velocity'], axis=-1).max(axis=1), color=colors[row['condition']], alpha=.35)
        ax[2].plot(t, np.linalg.norm(z['foot_velocity'], axis=-1).max(axis=1), color=colors[row['condition']], alpha=.35)
        for x in (14.0, 15.46, 16.92):
            for a in ax: a.axvline(x, color='black', lw=.35, alpha=.25)
    ax[0].set_ylabel('root x change (mm)')
    ax[1].set_ylabel('max hand link speed (m/s)')
    ax[2].set_ylabel('max foot speed (m/s)'); ax[2].set_xlabel('time (s)')
    for a in ax:
        a.grid(alpha=.2)
    ax[0].legend(fontsize=7, ncol=3); fig.tight_layout(); fig.savefig(OUT / 'FIGURES/S4_MATCHED_ABC_RECOVERY.png', dpi=160); plt.close(fig)
    walk = QUEUE / 'expa_infrastructure_closure_v1_s6_recovery_walk_f64d7ec5dcf9d2e5'
    snapshot = dict(schema='EXPA_FINAL_TARGETED_RESOLUTION_ACTUAL_V1', matched_runs=rows,
                    recovery_walk_result=read(walk / 'recovery_walk_result.json'),
                    recovery_walk_result_path=str(walk / 'ordinary_skill_result.json'))
    (OUT / 'ACTUAL_RESULT_SNAPSHOT.json').write_text(json.dumps(snapshot, indent=2) + '\n')


if __name__ == '__main__':
    main()
