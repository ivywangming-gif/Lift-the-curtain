"""Fit the existing natural-history M1 and concatenation ablation on Train only.

CPU-only exploratory fitting can coexist with the single GPU collector. It does
not select epochs, calibrate, evaluate held-out observations or control Isaac.
All legal 200 Hz samples are retained. These fits cannot establish a ranking.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shutil
import shlex
import sys
import time

# No CUDA context, even on a host with an active Isaac process.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import psutil
import torch
from torch import nn
import torch.nn.functional as F

from run_sim5090_v1 import ROOT, read, sha, write
from sim5090_natural_gru import (InputLayout, ActionConditionedBimanualGRU,
                                ConcatenatedNaturalGRU)

SEEDS = (40700, 40701, 40702, 40703, 40704)
METHODS = ('M1_SHARED_HAND_ACTION', 'M1_CONCATENATION_ABLATION')
TARGETS = ('left', 'right', 'overall')
EPOCHS = 80


def resource(started):
    p, mem = psutil.Process(), psutil.virtual_memory()
    sample = dict(wall_s=time.monotonic()-started,
        rss_mib=p.memory_info().rss/1024**2, available_ram_mib=mem.available/1024**2,
        cuda_context_initialized=torch.cuda.is_initialized())
    if sample['cuda_context_initialized']:
        raise RuntimeError('CPU_TRAINING_MUST_NOT_INITIALIZE_CUDA')
    if sample['rss_mib'] >= 12288 or sample['available_ram_mib'] < 8192:
        raise RuntimeError('CPU_TRAINING_RESOURCE_STOP')
    if sample['wall_s'] >= 3600:
        raise RuntimeError('REGISTERED_CPU_TRAINING_WALL_BUDGET')
    return sample


def train(cohort_path, destination):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    destination.mkdir(parents=True, exist_ok=True)
    lock = (destination/'cpu_training.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cohort = read(cohort_path)
    episodes = [e for e in cohort['episodes'] if e['split'] == 'train']
    # Other splits' actual observation files are deliberately never opened.
    if not episodes or {e['labels']['overall'] for e in episodes} != {'PASSABLE', 'BLOCKED'}:
        raise ValueError('Actual complete Train positive and negative outcomes required')
    if any(e['split'] != 'train' for e in episodes):
        raise ValueError('Held-out data entered exploratory fit')
    config = dict(schema='SIM5090_NATURAL_M1_TRAIN_ONLY_CPU_V1',
        owner_authorization='Existing project-owner virtual simulation and exploratory training instruction.',
        cohort_path=str(cohort_path.relative_to(ROOT)), cohort_sha256=sha(cohort_path),
        train_run_ids=[e['run_id'] for e in episodes], train_configuration_groups=sorted({e['group'] for e in episodes}),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in
            (Path(__file__).resolve(), Path(__file__).with_name('sim5090_natural_gru.py'))},
        device='cpu', cpu_threads=1, cuda_visible_devices='', maximum_rss_mib=12288,
        minimum_available_ram_mib=8192, maximum_wall_s=3600,
        seeds=list(SEEDS), methods=list(METHODS), epochs=EPOCHS,
        maximum_completed_model_epochs=len(SEEDS)*len(METHODS)*EPOCHS,
        learning_rate=.001, weight_decay=.01, gradient_clip=5., supervised_batch_max=16,
        history='Every exported legal 200 Hz sample, variable length, no resampling/truncation.',
        labels='Independent actual left/right and overall outcomes; final legal prefix loss only.',
        normalization='Train sample mean/std only; clip normalized features to [-10,10].',
        epoch_selection='Fixed final epoch 80. No validation or held-out checkpoint selection.',
        heldout_observation_files_opened=0, calibration_attempted=False, test_evaluated=False,
        no_method_ranking=True, physics_worker_or_falcon_modified=False,
        old_training_budgets_reset=False, torch_version=torch.__version__,
        exact_resume_command=shlex.join([sys.executable, str(Path(__file__).resolve()),
            '--cohort', str(cohort_path), '--run', str(destination)]))
    manifest = destination/'training_manifest.json'
    if manifest.exists() and read(manifest) != config:
        raise ValueError('Exploratory fit contract changed; keep previous artifacts')
    if not manifest.exists():
        write(manifest, config)
        for path in (Path(__file__), Path(__file__).with_name('sim5090_natural_gru.py')):
            archive = destination/'source_snapshot'/path.name
            archive.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, archive)
    observations, names, groups = [], None, None
    for e in episodes:
        metadata = ROOT/e['metadata_path']
        if sha(metadata) != e['metadata_sha256'] or sha(ROOT/e['observations_path']) != e['observations_sha256']:
            raise ValueError('Frozen Train observation bytes changed')
        with np.load(ROOT/e['observations_path'], allow_pickle=False) as raw:
            if names is None:
                names, groups = raw['feature_names'].copy(), raw['feature_groups'].copy()
            if not np.array_equal(names, raw['feature_names']) or not np.array_equal(groups, raw['feature_groups']):
                raise ValueError('Train feature schemas differ')
            x = raw['observations'].copy()
            if not np.isfinite(x).all() or not np.all(raw['prediction_mask']):
                raise ValueError('Incomplete legal history')
            if not np.allclose(np.diff(raw['timestamps']), .005, atol=1e-6, rtol=0):
                raise ValueError('Unexpected physical sampling interval')
            observations.append(x)
    layout = InputLayout.from_features(names, groups)
    pooled = np.concatenate(observations, 0).astype(np.float64)
    mean, std = pooled.mean(0), pooled.std(0).clip(1e-6)
    lengths = np.array([len(x) for x in observations], np.int64)
    z = np.zeros((len(episodes), int(lengths.max()), len(names)), np.float32)
    for i, x in enumerate(observations):
        z[i, :len(x)] = np.clip((x-mean)/std, -10, 10)
    normalizer = destination/'train_only_normalization.npz'
    if normalizer.exists():
        with np.load(normalizer, allow_pickle=False) as stored:
            if not np.array_equal(stored['mean'], mean) or not np.array_equal(stored['std'], std):
                raise ValueError('Train-only scaling changed')
    else:
        np.savez_compressed(normalizer, mean=mean, std=std, feature_names=names,
            feature_groups=groups, actual_lengths=lengths)
    xx, ll = torch.from_numpy(z), torch.from_numpy(lengths)
    yy = torch.tensor([[int(e['labels'][target] == 'PASSABLE') for target in TARGETS]
                       for e in episodes], dtype=torch.float32)
    started, completed = time.monotonic(), []
    checkpoint = destination/'checkpoint.json'

    def save(status, **details):
        write(checkpoint, dict(schema='SIM5090_NATURAL_M1_EXPLORATORY_CHECKPOINT_V1',
            status=status, time_utc=datetime.now(timezone.utc).isoformat(),
            training_manifest_sha256=sha(manifest), completed=completed,
            no_method_ranking=True, heldout_evaluated=False, research_complete=False, **details))

    for method in METHODS:
        for seed in SEEDS:
            folder = destination/(method+'_'+str(seed))
            result_path = folder/'result.json'
            if result_path.exists():
                result = read(result_path)
                if result['training_manifest_sha256'] != sha(manifest):
                    raise ValueError('Training result manifest differs')
                for name, digest in result['artifact_sha256'].items():
                    if sha(folder/name) != digest:
                        raise ValueError('Training artifact changed')
                completed.append(dict(method=method, seed=seed, result=str(result_path.relative_to(ROOT))))
                continue
            folder.mkdir(exist_ok=True)
            torch.manual_seed(seed)
            model = (ActionConditionedBimanualGRU(layout) if method == METHODS[0]
                     else ConcatenatedNaturalGRU(len(names)))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            rng, curve = np.random.default_rng(seed), []
            resume_path = folder/'epoch_resume.pt'
            if resume_path.exists():
                previous = torch.load(resume_path, map_location='cpu', weights_only=True)
                if previous['training_manifest_sha256'] != sha(manifest):
                    raise ValueError('Epoch checkpoint manifest changed')
                model.load_state_dict(previous['model'])
                optimizer.load_state_dict(previous['optimizer'])
                rng.bit_generator.state = previous['rng_state']
                curve = previous['curve']
            save('ACTUAL_CPU_TRAINING', method=method, seed=seed, epoch=len(curve))
            try:
                for epoch in range(len(curve), EPOCHS):
                    model.train()
                    losses = []
                    for offset in range(0, len(xx), 16):
                        # All current training examples fit one batch. Retain a
                        # bounded batch for a larger frozen snapshot as well.
                        ids = np.arange(len(xx))[offset:offset+16]
                        ids = rng.permutation(ids)
                        optimizer.zero_grad(set_to_none=True)
                        logits = model(xx[ids], ll[ids])
                        loss = F.binary_cross_entropy_with_logits(logits, yy[ids])
                        if not torch.isfinite(loss):
                            raise FloatingPointError('NONFINITE_TRAIN_LOSS')
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 5.)
                        optimizer.step()
                        losses.append(float(loss.detach()))
                    sample = resource(started)
                    curve.append(dict(epoch=epoch+1, training_bce=float(np.mean(losses)), resource=sample))
                    torch.save(dict(training_manifest_sha256=sha(manifest), model=model.state_dict(),
                        optimizer=optimizer.state_dict(), rng_state=rng.bit_generator.state,
                        curve=curve), folder/'epoch_resume.pt.tmp')
                    (folder/'epoch_resume.pt.tmp').replace(resume_path)
                    write(folder/'curves.json', curve)
                    save('ACTUAL_CPU_TRAINING', method=method, seed=seed, epoch=epoch+1)
                    if epoch % 10 == 9:
                        print('ACTUAL_TRAIN_EPOCH', method, seed, epoch+1, curve[-1]['training_bce'], flush=True)
                model.eval()
                probabilities, prefix_invariance = [], []
                with torch.no_grad():
                    for i, n in enumerate(lengths):
                        x = xx[i:i+1, :n]
                        sequence = model(x, ll[i:i+1], return_sequence=True)[0]
                        for fraction in (.25, .5, .75):
                            k = max(1, int(n*fraction))
                            prefix = model(x[:, :k], torch.tensor([k]))[0]
                            prefix_invariance.append(float((prefix-sequence[k-1]).abs().max()))
                        probabilities.append(sequence.sigmoid().numpy())
                if max(prefix_invariance) > 1e-5:
                    raise ValueError('Model full-history prefix invariance failed')
                torch.save(dict(state_dict=model.state_dict(), method=method, seed=seed,
                    training_manifest_sha256=sha(manifest), normalization_sha256=sha(normalizer),
                    completed_epochs=EPOCHS), folder/'model.pt')
                np.savez_compressed(folder/'train_predictions.npz', probabilities=np.concatenate(probabilities),
                    sequence_offsets=np.r_[0, np.cumsum(lengths)],
                    labels=yy.numpy(), run_ids=np.array([e['run_id'] for e in episodes]))
                torch.manual_seed(seed+100000)
                restored = (ActionConditionedBimanualGRU(layout) if method == METHODS[0]
                            else ConcatenatedNaturalGRU(len(names)))
                restored.load_state_dict(torch.load(folder/'model.pt', weights_only=True)['state_dict'])
                restored.eval()
                with torch.no_grad():
                    reloaded = restored(xx[:1, :lengths[0]], ll[:1]).sigmoid().numpy()[0]
                if not np.allclose(reloaded, probabilities[0][-1], atol=1e-7, rtol=0):
                    raise ValueError('Saved independent checkpoint prediction mismatch')
                result = dict(status='EXPLORATORY_TRAIN_ONLY_FIT_COMPLETE', method=method, seed=seed,
                    completed_epochs=EPOCHS, training_manifest_sha256=sha(manifest),
                    train_episodes=len(episodes), physical_configurations=len({e['group'] for e in episodes}),
                    parameter_count=sum(p.numel() for p in model.parameters()),
                    final_training_bce=curve[-1]['training_bce'], maximum_causal_prefix_difference=max(prefix_invariance),
                    independent_checkpoint_reload_verified=True, heldout_evaluated=False,
                    risk_calibrated=False, no_method_ranking=True, resource=resource(started),
                    artifact_sha256={name:sha(folder/name) for name in ('model.pt', 'curves.json', 'train_predictions.npz')})
                write(result_path, result)
                completed.append(dict(method=method, seed=seed, result=str(result_path.relative_to(ROOT))))
                save('ACTUAL_TRAIN_ONLY_FIT_RECORDED', method=method, seed=seed)
                print('ACTUAL_CPU_FIT_COMPLETE', method, seed, result['final_training_bce'], flush=True)
                del restored, model, optimizer
            except Exception as exc:
                save('TRAINING_STOP_RAW_AND_CURVES_PRESERVED', method=method, seed=seed,
                    completed_epochs=len(curve), failure=repr(exc))
                raise
    save('EXPLORATORY_TRAIN_ONLY_BATCH_COMPLETE_NOT_METHOD_COMPARISON')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    train(args.cohort.resolve(), args.run.resolve())
