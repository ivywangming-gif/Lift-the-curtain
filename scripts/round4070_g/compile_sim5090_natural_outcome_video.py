"""Compile verified, same-tick recorded views; never run physics or inference.

The immutable cohort supplies independently executed side labels. Labels appear
only on terminal source frames. Excerpts preserve 10 Hz and explicit source
indices; cuts do not synthesize robot, cloth, model or physical observations.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import cv2
import numpy as np

from run_sim5090_v1 import ROOT, read, sha, write

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
VIEWS = ('front', 'side', 'hand_closeup')


def text(frame, value, x, y, scale=.65, color=(230, 235, 240)):
    cv2.putText(frame, str(value), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)


def compose(cohort_path, destination):
    cv2.setNumThreads(1)
    cohort = read(cohort_path)
    episodes = [e for e in cohort['episodes'] if e['seed'] == 21
                and e['split'] in ('train', 'calibration')]
    if len(episodes) != 4:
        raise ValueError('This evidence compilation expects the first four completed physical groups')
    if destination.exists():
        raise FileExistsError('Video evidence is append-only')
    destination.mkdir(parents=True)
    (destination/'source_snapshot').mkdir()
    shutil.copyfile(__file__, destination/'source_snapshot'/Path(__file__).name)
    temporary = destination/'actual_density_outcomes_partial.mp4'
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), 10., (1920, 1080))
    if not writer.isOpened():
        raise RuntimeError('Could not open CPU MP4 encoder')
    sources, joins, count, contact_frames = [], [], 0, []
    try:
        for episode in episodes:
            run = OUT/'raw'/episode['run_id']
            summary, metadata = read(run/'summary.json'), read(ROOT/episode['metadata_path'])
            if sha(run/'summary.json') != episode['main_summary_sha256']:
                raise ValueError('Source summary changed')
            folders = list((OUT/'videos_v4').glob(episode['run_id']+'_render*'))
            if len(folders) != 1:
                raise ValueError('Ambiguous or absent verified video')
            folder = folders[0]
            quality_path = folder/'video_quality.json'
            quality = read(quality_path)
            if (quality['status'] != 'PASS' or quality['fps'] != 10
                    or quality['physics_steps_called'] != 0
                    or not quality['synchronized_cloth_replayed']):
                raise ValueError('No verified original robot/cloth replay')
            for side, audit_ref in episode['independent_side_audits'].items():
                if sha(ROOT/audit_ref['path']) != audit_ref['sha256']:
                    raise ValueError('Independent side evidence changed')
            video_sha = {}
            for view in VIEWS:
                video_sha[view] = sha(folder/(view+'.mp4'))
                if video_sha[view] != quality['views'][view]['mp4_sha256']:
                    raise ValueError('Original MP4 hash differs')
            indices = np.asarray(quality['source_indices'], dtype=int)
            with np.load(run/'synchronized_bilateral_diagnostic.npz', allow_pickle=False) as z:
                if sha(run/'synchronized_bilateral_diagnostic.npz') != quality['source_snapshots_sha256']:
                    raise ValueError('Original robot history changed')
                hands, roots, times = z['hand_pos'], z['root'], z['physics_time_s']
                steps = z['step']
            if not np.array_equal(steps[indices], indices):
                raise ValueError('This source cannot be indexed by exact control step')
            if not np.allclose(times[indices], quality['actual_source_physics_times_s'], atol=1e-8, rtol=0):
                raise ValueError('Video and telemetry clocks differ')
            events = summary['motion_phase_events']
            start = metadata['start_inclusive_control_step']
            cutoff = metadata['cutoff_exclusive_control_step']
            terminal = next(e['control_step'] for e in events if e['phase'] == 'GOAL_REACHED')
            retract = next(e['control_step'] for e in events if e['phase'] == 'SAFETY_RETRACT')
            # Explicit cuts: initial approach, extension+continuous exploration,
            # withdrawal, terminal evaluation. Within each excerpt: original Hz.
            windows = [(0, 800), (start-800, cutoff+400),
                       (retract, retract+1600), (terminal, len(steps)-1)]
            selected = np.flatnonzero(np.logical_or.reduce([
                (indices >= lo) & (indices <= hi) for lo, hi in windows]))
            captures = {view: cv2.VideoCapture(str(folder/(view+'.mp4'))) for view in VIEWS}
            begin = count
            try:
                expected = None
                for source_frame in selected:
                    if source_frame != expected:
                        for capture in captures.values():
                            capture.set(cv2.CAP_PROP_POS_FRAMES, int(source_frame))
                    images = []
                    for view in VIEWS:
                        ok, frame = captures[view].read()
                        if not ok or frame is None:
                            raise RuntimeError('Could not decode source frame '+str(source_frame))
                        images.append(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA))
                    expected = source_frame+1
                    step = int(indices[source_frame])
                    phase = [e['phase'] for e in events if e['control_step'] <= step][-1]
                    frame = np.zeros((1080, 1920, 3), np.uint8)
                    frame[:540, :960], frame[:540, 960:] = images[:2]
                    frame[540:, :960] = images[2]
                    x, y = 980, 580
                    text(frame, episode['scene_id'], x, y, .85)
                    text(frame, 'Density group '+episode['group'][:16]+' | seed '+str(episode['seed']), x, y+42)
                    text(frame, 'SOURCE PHYSICS t=%.3fs | step=%d' % (times[step], step), x, y+84)
                    text(frame, phase, x, y+126, .68, (100, 230, 255))
                    if step >= start:
                        progress = (hands[step, :, 0]-hands[start, :, 0])*1000
                        text(frame, 'World-X FK from extension: L %.1f / R %.1f mm' % tuple(progress), x, y+168)
                        text(frame, 'Body advance from extension: %.1f mm' % ((roots[step, 0]-roots[start, 0])*1000), x, y+210)
                    else:
                        text(frame, 'Approach from 5 m; FK reference begins at extension', x, y+168)
                    text(frame, 'M0-M6 comparison predictions: NOT COMPUTED', x, y+256, .62)
                    if step >= terminal:
                        labels = episode['labels']
                        text(frame, 'POSTHOC independently executed outcomes:', x, y+300, .7, (90, 230, 140))
                        text(frame, 'Left %s | Right %s' % (labels['left'], labels['right']), x, y+338, .65)
                        text(frame, 'Actual main route: '+summary['path_result'], x, y+376, .57)
                    else:
                        text(frame, 'Outcome hidden during recorded action', x, y+300, .7)
                    text(frame, 'EXCERPTS / explicit cuts / original 10 Hz / no interpolation', x, y+432, .57)
                    text(frame, 'Front (top left) | Side (top right) | Hands (bottom left)', x, y+467, .57)
                    writer.write(frame)
                    joins.append(dict(output_frame=count, run_id=episode['run_id'],
                        source_video_frame=int(source_frame), source_control_step=step,
                        source_physics_time_s=float(times[step]), recorded_phase=phase,
                        posthoc_label_visible=step >= terminal))
                    target_steps = (cutoff-100, terminal)
                    target_number = len(contact_frames)-len(sources)*2
                    if target_number < 2 and step >= target_steps[target_number]:
                        contact_frames.append(frame.copy())
                    count += 1
            finally:
                for capture in captures.values():
                    capture.release()
            sources.append(dict(run_id=episode['run_id'], group=episode['group'], split=episode['split'],
                labels=episode['labels'], outcome_audits=episode['independent_side_audits'],
                video_folder=str(folder.relative_to(ROOT)), original_mp4_sha256=video_sha,
                original_quality_sha256=sha(quality_path), output_frame_range=[begin, count],
                excerpt_windows_control_steps=windows, extension_step=start, cutoff_exclusive_step=cutoff,
                terminal_source_step=terminal, main_route=summary['path_result']))
            print('COMPILED_ACTUAL_SOURCE', episode['run_id'], count-begin, flush=True)
    finally:
        writer.release()
    final = destination/'actual_density_mesh_vs_wall_1080p.mp4'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(temporary), '-an',
        '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '20',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(final)], check=True)
    capture, decoded, black = cv2.VideoCapture(str(final)), 0, 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        decoded += 1
        black += float(frame.std()) < 2
    capture.release()
    if decoded != count or black:
        raise RuntimeError('Output full decode failed')
    temporary.unlink()
    if contact_frames:
        rows = [np.concatenate([cv2.resize(f, (960, 540)) for f in contact_frames[i:i+2]], axis=1)
                for i in range(0, len(contact_frames), 2)]
        cv2.imwrite(str(destination/'actual_source_contactsheet.jpg'), np.concatenate(rows, axis=0))
    write(destination/'source_frame_joins.json', joins)
    result = dict(schema='SIM5090_ACTUAL_DENSITY_OUTCOME_VIDEO_V1',
        status='PASS', cohort_path=str(cohort_path.relative_to(ROOT)), cohort_sha256=sha(cohort_path),
        source_code_sha256=sha(__file__), sources=sources, resolution=[1920, 1080], fps=10,
        duration_s=count/10, written_frames=count, decoded_frames=decoded, decoded_black_frames=black,
        video=str(final.relative_to(ROOT)), video_sha256=sha(final),
        exact_frame_joins_sha256=sha(destination/'source_frame_joins.json'),
        physics_steps_called=0, model_inferences_called=0, synthetic_physical_frames=0,
        final_labels_hidden_until_terminal_source_frame=True,
        scope='Real recorded robot and cloth states only; cuts explicit. Independent side follow-ups provide posthoc labels. Main detour success is not PASSABLE evidence. No V3 method claims.')
    write(destination/'video_evidence.json', result)
    print('ACTUAL_VIDEO_PASS', count, 'frames', count/10, 'seconds', sha(final), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compose(args.cohort.resolve(), args.output.resolve())
