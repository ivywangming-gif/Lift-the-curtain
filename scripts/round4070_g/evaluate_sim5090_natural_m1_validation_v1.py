"""Causal, threshold-free validation inference for frozen Train-only V3 fits.

Reads Validation episodes only, never recalibrates or refits, and has no CUDA
context. It preserves the 20-episode training snapshot and every checkpoint.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import psutil
import torch

from run_sim5090_v1 import ROOT, read, sha, write
from sim5090_natural_gru import InputLayout, ActionConditionedBimanualGRU, ConcatenatedNaturalGRU


def main(cohort_path, training_run, output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cohort = read(cohort_path)
    manifest = read(training_run/'training_manifest.json')
    checkpoint = read(training_run/'checkpoint.json')
    if checkpoint['status'] != 'EXPLORATORY_TRAIN_ONLY_BATCH_COMPLETE_NOT_METHOD_COMPARISON':
        raise ValueError('Frozen exploratory Train-only model queue is incomplete')
    if sha(training_run/'training_manifest.json') != checkpoint['training_manifest_sha256']:
        raise ValueError('Training manifest hash mismatch')
    train_groups = set(manifest['train_configuration_groups'])
    heldout = [episode for episode in cohort['episodes'] if episode['split'] == 'validation']
    if not heldout or any(e['group'] in train_groups for e in heldout):
        raise ValueError('Validation set missing or physical group overlaps Train')
    if output.exists():
        raise FileExistsError('Validation inference is immutable and append-only')
    output.mkdir(parents=True)
    with np.load(training_run/'train_only_normalization.npz', allow_pickle=False) as z:
        mean, std = z['mean'].copy(), z['std'].copy()
        feature_names, feature_groups = z['feature_names'].copy(), z['feature_groups'].copy()
    layout = InputLayout.from_features(feature_names, feature_groups)
    model_results, episode_results = [], []
    rss_peak = 0.
    for episode in heldout:
        if sha(ROOT/episode['metadata_path']) != episode['metadata_sha256']:
            raise ValueError('Validation metadata changed')
        obs_path = ROOT/episode['observations_path']
        if sha(obs_path) != episode['observations_sha256']:
            raise ValueError('Validation observations changed')
        with np.load(obs_path, allow_pickle=False) as z:
            if (not np.array_equal(z['feature_names'], feature_names)
                    or not np.array_equal(z['feature_groups'], feature_groups)
                    or not np.all(z['prediction_mask'])):
                raise ValueError('Validation feature whitelist or legal mask differs')
            raw = z['observations'].astype(np.float64)
            time_s = z['time_from_extension_s'].copy()
        x = np.clip((raw-mean)/std, -10, 10).astype(np.float32)
        length = len(x)
        if not np.isfinite(x).all() or length < 4:
            raise ValueError('Invalid or incomplete legal Validation sequence')
        xt = torch.from_numpy(x)[None]
        lt = torch.tensor([length], dtype=torch.long)
        record = dict(run_id=episode['run_id'], scene_id=episode['scene_id'],
            physical_configuration_group_sha256=episode['group'], split='validation',
            independent_labels=episode['labels'], legal_samples=length,
            timestamps_sha256=hashlib.sha256(np.ascontiguousarray(time_s).tobytes()).hexdigest(),
            methods={})
        for method in ('M1_SHARED_HAND_ACTION', 'M1_CONCATENATION_ABLATION'):
            for seed in (40700, 40701, 40702, 40703, 40704):
                folder = training_run/f'{method}_{seed}'
                result = read(folder/'result.json')
                if result['training_manifest_sha256'] != sha(training_run/'training_manifest.json'):
                    raise ValueError('Checkpoint does not match the fixed Train-only manifest')
                if sha(folder/'model.pt') != result['artifact_sha256']['model.pt']:
                    raise ValueError('Model bytes changed')
                model = (ActionConditionedBimanualGRU(layout) if method == 'M1_SHARED_HAND_ACTION'
                         else ConcatenatedNaturalGRU(len(feature_names)))
                stored = torch.load(folder/'model.pt', map_location='cpu', weights_only=True)
                model.load_state_dict(stored['state_dict'])
                model.eval()
                with torch.inference_mode():
                    full = model(xt, lt, return_sequence=True)[0]
                    fraction_outputs, differences = {}, []
                    for fraction in (.25, .5, .75, 1.0):
                        k = max(1, int(length*fraction))
                        direct = model(xt[:, :k], torch.tensor([k]))[0]
                        causal = full[k-1]
                        differences.append(float((direct-causal).abs().max()))
                        fraction_outputs[str(fraction)] = dict(
                            end_time_s=float(time_s[k-1]),
                            logits=causal.numpy().tolist(),
                            sigmoid_scores=causal.sigmoid().numpy().tolist())
                if max(differences) > 1e-5:
                    raise ValueError('Causal prefix and full-history outputs differ')
                score = fraction_outputs['1.0']['sigmoid_scores']
                prediction = [int(v >= .5) for v in score]
                labels = [int(episode['labels'][target] == 'PASSABLE')
                          for target in ('left', 'right', 'overall')]
                model_row = dict(method=method, seed=seed,
                    model_sha256=result['artifact_sha256']['model.pt'],
                    training_manifest_sha256=result['training_manifest_sha256'],
                    fraction_outputs=fraction_outputs,
                    final_scores_at_fixed_unfitted_0_5_reference=score,
                    final_predictions_at_fixed_unfitted_0_5_reference=prediction,
                    actual_binary_labels=labels,
                    final_correctness_at_fixed_unfitted_0_5_reference=[a == b for a,b in zip(prediction,labels)],
                    maximum_prefix_recomputation_difference=max(differences),
                    threshold_scope='Descriptive 0.5 reference only; no calibration or fitted threshold.')
                record['methods'].setdefault(method, []).append(model_row)
                model_results.append(dict(run_id=episode['run_id'], **model_row))
                del model
                rss_peak = max(rss_peak, psutil.Process().memory_info().rss/1024**2)
        episode_results.append(record)
        print('ACTUAL_VALIDATION_INFERENCE', episode['scene_id'], episode['labels']['overall'],
              'samples', length, flush=True)
    predictions = output/'validation_predictions.json'
    write(predictions, dict(schema='SIM5090_NATURAL_M1_VALIDATION_PREDICTIONS_V1',
        capture_utc=datetime.now(timezone.utc).isoformat(), cohort_path=str(cohort_path.relative_to(ROOT)),
        cohort_sha256=sha(cohort_path), training_manifest_sha256=sha(training_run/'training_manifest.json'),
        frozen_training_cohort_sha256=manifest['cohort_sha256'], train_configuration_groups=sorted(train_groups),
        validation_configuration_groups=sorted({e['group'] for e in heldout}), episodes=episode_results,
        all_model_outputs_causal_prefix_verified=True, thresholds_fitted=False,
        calibration_validation_test_confirmation_observations_opened=False,
        model_ranking_claimed=False, population_performance_claimed=False,
        device='cpu', cuda_initialized=torch.cuda.is_initialized(), peak_rss_mib=rss_peak,
        source_sha256=sha(__file__), scope='Two frozen, previously assigned Validation physical configurations only. Full histories and exact 25/50/75/100% causal-prefix scores. 0.5 is an unfitted descriptive reference; no threshold or method was selected.'))
    print('VALIDATION_SOURCE_SHA256', sha(predictions), 'episodes', len(episode_results),
          'groups', len({e['group'] for e in heldout}), 'models', len(model_results),
          'cuda', torch.cuda.is_initialized(), 'rss_peak_mib', round(rss_peak,1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--training-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.cohort.resolve(), args.training_run.resolve(), args.output.resolve())
