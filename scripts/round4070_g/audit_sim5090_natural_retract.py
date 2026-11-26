"""Check an executed STOP/retract without rewriting the original summary.

The phase boundary can precede the next 50 Hz target update by up to four
200 Hz samples. Keep the original target/tracking thresholds; find the actual
zero-target sample within that one control period instead of relaxing them.
This is telemetry evidence, not a scene-validity or passage certificate.
"""
import argparse
from pathlib import Path

import numpy as np

from collision_clearance import _rotations
from run_sim5090_v1 import ROOT, read, sha, write


def audit(run):
    summary_path = run / 'summary.json'
    raw_path = run / 'synchronized_bilateral_diagnostic.npz'
    summary = read(summary_path)
    events = summary['motion_phase_events']
    retract = next(event for event in events if event['phase'] == 'SAFETY_RETRACT')
    start = retract['control_step']
    decision = max(event['control_step'] for event in events
                   if event['phase'] == 'DECISION' and event['control_step'] <= start)
    boundary = next(event['control_step'] for event in events
                    if event['phase'] in ('WITHDRAW_BEFORE_DETOUR', 'V4_TERMINATED')
                    and event['control_step'] > start)
    with np.load(raw_path, allow_pickle=False) as raw:
        steps = raw['step']
        if not np.array_equal(steps, np.arange(len(steps))):
            raise ValueError('Requires complete same-tick physical samples')
        candidates = np.arange(boundary, min(boundary + 5, len(steps)))
        zero = candidates[np.max(abs(raw['q_cmd'][candidates, 15:]), axis=1) < 1e-5]
        endpoint = int(zero[0]) if len(zero) else boundary
        ids = np.array([start, endpoint])
        roots = raw['root'][ids]
        rotations, _ = _rotations(roots[:, 3:7], 1e-4)
        local = np.einsum('shi,sij->shj', raw['hand_pos'][ids] - roots[:, None, :3], rotations)
        backwards = local[0, :, 0] - local[1, :, 0]
        tracking = float(abs(raw['q_cmd'][endpoint, 15:] - raw['q'][endpoint, 15:]).max())
        neutral = float(abs(raw['q_cmd'][endpoint, 15:]).max())
        stand = float(abs(raw['base_velocity_command'][decision:boundary+1]).max())
        finite = all(np.isfinite(raw[key][decision:endpoint+1]).all()
                     for key in ('q', 'q_cmd', 'hand_pos', 'root', 'base_velocity_command'))
        native_time = float(raw['physics_time_s'][endpoint])
    checks = dict(no_reported_hard_stop=summary.get('hard_stop') is None,
                  finite_synchronized_states=bool(finite),
                  stop_through_retract_base_commands_zero=stand <= 1e-8,
                  actual_neutral_target_within_one_control_period=bool(len(zero)),
                  both_hands_withdraw_at_least_50mm=bool(np.min(backwards) >= .05),
                  upper_tracking_below_015rad=tracking < .15,
                  neutral_upper_target_below_1e_minus5_rad=neutral < 1e-5)
    return dict(schema='SIM5090_NATURAL_ACTUAL_RETRACT_TELEMETRY_V1',
        status='PASS' if all(checks.values()) else 'NOT_VERIFIED', checks=checks,
        source_run=str(run.relative_to(ROOT)), stop_step=decision, retract_start_step=start,
        phase_boundary_step=boundary, actual_neutral_target_step=endpoint,
        target_update_delay_s=(endpoint-boundary)*.005, actual_endpoint_native_time_s=native_time,
        actual_body_local_withdraw_each_m=backwards.tolist(), tracking_max_rad=tracking,
        actual_upper_target_max_rad=neutral, stop_base_command_max=stand,
        original_summary_retract_status=summary.get('v4_bounded_safety_retract_verified'),
        source_sha256={path.name: sha(path) for path in (summary_path, raw_path)},
        auditor_sha256=sha(__file__), original_summary_modified=False, new_physics_steps=0,
        scope='Executed STOP/retract telemetry only; no traversal label, full scene gate, '
              'continuous-time or PhysX internal RNG guarantee. Original thresholds unchanged.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Append-only telemetry audit output already exists')
    result = audit(args.run.resolve())
    import shutil
    archive = args.output.parent / 'audit_sources' / (result['auditor_sha256'] + '.py')
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copyfile(__file__, archive)
    result['auditor_archive'] = str(archive.resolve().relative_to(ROOT))
    write(args.output, result)
    print(result['status'], result['actual_body_local_withdraw_each_m'],
          'actual target update delay seconds', result['target_update_delay_s'])
