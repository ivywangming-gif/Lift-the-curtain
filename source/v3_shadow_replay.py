"""Compare Native shadow probabilities with an offline replay of legal inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from sim5090_core_v4_dataset import load_chunks, read
from sim5090_core_v4_online import CausalFeatureStream
from sim5090_expa_r5_models import make_model
from sim5090_falcon_foundation import ArmKinematics
from v3_features import sha, write


def replay(run, checkpoint):
    run, checkpoint = Path(run).resolve(), Path(checkpoint).resolve()
    protocol = read(run.parent / 'protocol.json')
    config = read(run / 'run_config.json')
    bank_path = Path(config['foundation_bank'])
    if not bank_path.is_absolute():
        bank_path = Path(__file__).resolve().parents[2] / bank_path
    bank = read(bank_path)
    index, rows, evidence = load_chunks(run, 'legal_proprio_200hz')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved.get('method') != 'R2-M' or saved.get('scope') != 'DEVELOPMENT_ONLY_NO_POLICY':
        raise ValueError('Requires the uncalibrated development R2-M checkpoint')
    model = make_model('R2-M', saved['feature_names'], saved['feature_groups'],
                       saved['mean'], saved['std'])
    model.load_state_dict(saved['model'])
    model.eval()
    encoder = CausalFeatureStream(saved['feature_names'], saved['feature_groups'],
        index['joint_names'], ArmKinematics(bank['urdf']), protocol)
    calibrated=bool(protocol.get('pointgoal_r2m'))
    shadow_path = run / ('pointgoal_r2m.json' if calibrated else 'r2m_shadow.json')
    shadow = read(shadow_path)
    identity=shadow['checkpoint_sha256'] if calibrated else shadow['checkpoint']['checkpoint_sha256']
    if identity!=sha(checkpoint):
        raise ValueError('SHADOW_CHECKPOINT_HASH_MISMATCH')
    if not calibrated and (shadow.get('model_commands_applied') != 0 or shadow.get('permission_to_pass') is not False):
        raise ValueError('Shadow output crossed the read-only boundary')
    online = {int(row['step']): float(row['score_P']) for row in shadow['rows']}
    if len(online)!=len(shadow['rows']) or not online:
        raise ValueError('DUPLICATE_OR_EMPTY_SHADOW_STEPS')
    fields = ('step', 'time', 'phase', 'own_pose', 'fk', 'q', 'qdot', 'q_cmd',
              'upper_ref', 'effort', 'imu_ang_vel', 'gravity', 'own_velocity',
              'own_height', 'base_command', 'planned_upper', 'candidate', 'valid')
    state, compared, errors = None, [], []
    with torch.inference_mode():
        for i, step in enumerate(rows['step']):
            row = {key: rows[key][i] for key in fields}
            vector = encoder.observe(row)
            if vector is None:
                continue
            output, state = model.step(torch.from_numpy(vector).reshape(1, 1, -1), state)
            score = float(output['p_trav'][0, -1])
            physical_step = int(step)
            if physical_step not in online:
                raise ValueError(f'No matching Native shadow row for legal step {physical_step}')
            diff = score - online[physical_step]
            errors.append(abs(diff))
            compared.append(dict(step=physical_step, time_s=float(rows['time'][i]),
                online_p_trav=online[physical_step], replay_p_trav=score,
                absolute_difference=abs(diff)))
    if set(online) != {row['step'] for row in compared}:
        raise ValueError('Online/offline shadow step set differs')
    report = dict(schema='R2M_NATIVE_SHADOW_OFFLINE_REPLAY_V1', formal=False,
        status=shadow['status'], run=str(run), run_registration_sha256=sha(run.parent/'registration.json'),
        online_shadow_sha256=sha(shadow_path), checkpoint=str(checkpoint),
        checkpoint_sha256=sha(checkpoint), legal_stream_index_sha256=sha(run/'legal_proprio_200hz'/'index.json'),
        legal_chunk_sources=evidence, compared_frames=len(compared),
        maximum_absolute_probability_difference=max(errors, default=0.),
        mean_absolute_probability_difference=float(np.mean(errors)) if errors else None,
        probability_match=bool(errors and max(errors) <= 2.e-6),
        model_commands_applied=0, permission_to_pass=False,
        feature_source='Same-step legal articulation, foot/IMU odometry, FK and applied command; no root truth, RGB-D, geometry or labels.')
    if calibrated:
        from v3_pointgoal_policy import simulate
        if protocol['pointgoal_r2m'].get('drop_rule'):
            from v3_pointgoal_drop import simulate_drop as simulate
        policy=Path(protocol['pointgoal_r2m']['policy'])
        if sha(policy)!=shadow['policy_sha256']:raise ValueError('FROZEN_POLICY_CHANGED')
        decision=simulate([dict(step=r['step'],score_P=r['replay_p_trav']) for r in compared],read(policy)['rule'])
        first=shadow['first_threshold'] or dict(decision='UNDECIDED')
        if any(decision.get(k)!=first.get(k) for k in ('step','frame','decision')):
            raise ValueError('ONLINE_DECISION_REPLAY_MISMATCH')
        report.update(schema='R2M_NATIVE_ONLINE_REPLAY_V1',decision=decision,
            model_commands_applied=shadow['model_commands_applied'],
            permission_to_pass=bool(shadow['applied'] and shadow['applied']['decision']=='PASSABLE'))
        report['online_trace_sha256']=report.pop('online_shadow_sha256')
    output = run.parent / ('r2m_online_replay.json' if calibrated else 'r2m_shadow_replay.json')
    write(output, report)
    with output.with_suffix('.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(compared[0]))
        writer.writeheader()
        writer.writerows(compared)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    if not replay(args.run, args.checkpoint)['probability_match']:
        raise SystemExit('SHADOW_REPLAY_MISMATCH')
