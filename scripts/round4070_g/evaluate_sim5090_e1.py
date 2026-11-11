"""Actual frozen-E1 candidate diagnostics, explicitly outside formal screening."""
import argparse
from pathlib import Path

import numpy as np

from run_sim5090_v1 import ROOT,read,write,sha
from if_else_baseline import Reference,load_thresholds
from sim5090_observation import e1_bilateral
from admit_sim5090_candidates import validate,OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default='e1_adapter_diagnostic02')
    args = parser.parse_args()
    if Path(args.name).name!=args.name:
        raise ValueError('Use a basename')
    output = OUT/(args.name+'.json')
    report = ROOT/'research/round4070_comprehensive_traversability/sim5090_v2'/(args.name.upper()+'.json')
    if output.exists() or report.exists():
        raise FileExistsError('Diagnostic versions are append-only')
    reference_path = OUT/'e1_adapter_diagnostic01.json'
    frozen = read(reference_path)
    for name,digest in frozen['reference_hashes'].items():
        if sha(OUT/'g1'/name/'synchronized_bilateral_diagnostic.npz')!=digest:
            raise ValueError('Frozen EMPTY reference changed')
    refs = {side:Reference(side,tuple(frozen['reference_hashes']),v['progress_m'],
        np.asarray(v['effort_mean']),v['tracking_rms']) for side,v in frozen['references'].items()}
    thresholds = load_thresholds(ROOT/'configs/proprioceptive_thresholds.json')
    rows = []
    counts = dict(tp=0,tn=0,fp=0,fn=0,uncertain=0)
    for metadata_path in sorted((OUT/'dataset_pilots_v1').glob('*/metadata.json')):
        e = validate(metadata_path.parent)
        with np.load(metadata_path.parent/'observations.npz',allow_pickle=False) as raw:
            decisions = e1_bilateral({k:raw[k] for k in raw.files},refs,thresholds)
        side = next(s for s in ('left','right') if e['supervision_mask'][s])
        y = e['labels'][side]
        d = decisions[side]
        key = 'uncertain' if d=='UNCERTAIN' else ('tp' if y=='PASSABLE' else 'fp') if d=='RESPONSIVE' else ('tn' if y=='BLOCKED' else 'fn')
        counts[key] += 1
        rows.append(dict(run_id=e['run_id'],scene_id=read(OUT/'g1'/e['run_id']/'run_config.json')['scene_id'],
            physical_configuration_group=e['physical_configuration_group'],candidate_side=side,
            truth=y,decision=d,decisions=decisions,count_key=key,metadata_sha256=sha(metadata_path)))
    result = dict(status='EXPLORATORY_DIAGNOSTICS_ONLY_NOT_FORMAL_SCREENING',rows=rows,counts=counts,
        independent_physical_configurations=len({r['physical_configuration_group'] for r in rows}),
        frozen_reference_path=str(reference_path.relative_to(ROOT)),frozen_reference_sha256=sha(reference_path),
        unchanged_e1_sha256=sha(ROOT/'scripts/round4070_g/if_else_baseline.py'),
        unchanged_threshold_sha256=sha(ROOT/'configs/proprioceptive_thresholds.json'),
        evaluator_sha256=sha(__file__),scope='Selected-candidate raw counts on partial-label synchronous bilateral histories. '
            'Includes two retrospective interface diagnostics. No training/test split, no grouped uncertainty, '
            'no population risk estimate, no method ranking and no OOD claim; other candidate UNKNOWN is masked.')
    write(output,result)
    write(report,dict(result,raw_output_sha256=sha(output)))
    print(result['status'],len(rows),counts)


if __name__=='__main__':
    main()
