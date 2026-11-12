"""Evaluate frozen cohort01 models on newly collected physical configurations."""
import argparse
import fcntl
from pathlib import Path
import shutil

import numpy as np
import torch

from freeze_sim5090_cohort import episodes
from train_sim5090_screening import (ROOT, OUTPUT, read, sha, write, load_data,
    selected_inputs, frozen_e1, model, predict, evaluate, resource_check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,required=True)
    parser.add_argument('--screening',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prefix',default='paired_dr')
    args = parser.parse_args()
    lock = (OUTPUT/'campaign.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cohort,run = read(args.cohort),args.screening.resolve()
    manifest = read(run/'training_manifest.json')
    if sha(args.cohort)!=manifest['cohort_sha256']:
        raise ValueError('Original screening cohort changed')
    for name,key in (('train_sim5090_screening.py','source_sha256'),
            ('sim5090_observation.py','observation_adapter_sha256'),
            ('run_gru_ts2vec_exploratory.py','reused_encoder_loss_source_sha256')):
        if sha(Path(__file__).with_name(name))!=manifest[key]:
            raise ValueError('Frozen training implementation changed: '+name)
    groups = set(cohort['group_roles'])
    external = [e for e in episodes() if e['run_id'].startswith(args.prefix) and e['group'] not in groups]
    if not external:
        raise ValueError('No new independently validated physical configurations')
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('External evaluation artifacts are append-only')
    for e in external:
        e['split'] = 'test'
    combined = dict(cohort,episodes=cohort['episodes']+external)
    _,valid,z,y,_,observations,feature_groups,mean,std = load_data(combined)
    with np.load(run/'train_only_normalization.npz',allow_pickle=False) as stored:
        if not np.array_equal(mean,stored['mean']) or not np.array_equal(std,stored['std']):
            raise ValueError('Original train-only normalization changed')
    offset = len(cohort['episodes'])
    xx = selected_inputs(z[offset:],valid[offset:],feature_groups,'Left+Right+Body',external)
    yy,obs = y[offset:],observations[offset:]
    output.mkdir(parents=True)
    shutil.copyfile(__file__,output/Path(__file__).name)
    contract = dict(schema='round4070-g.sim5090.external-configurations.v1',
        source_sha256=sha(__file__),training_manifest_sha256=sha(run/'training_manifest.json'),
        original_cohort_sha256=sha(args.cohort),episodes=external,
        episode_count=len(external),physical_configurations=len({e['group'] for e in external}),
        train_only_normalization_sha256=sha(run/'train_only_normalization.npz'),
        view='Left+Right+Body',fitting_and_threshold_changes=False,
        scope='New actual configurations collected after exploratory screening; purposively selected DR, '
            'not a randomized population sample or untouched confirmatory test.')
    write(output/'manifest.json',contract)
    rows = []
    torch.set_num_threads(1)
    for path in sorted(run.glob('*_left_right_body_*/result.json')):
        source = read(path)
        if source['status']!='EXPLORATORY_EVALUATED' or source['training_manifest_sha256']!=sha(run/'training_manifest.json'):
            raise ValueError('Original primary model result is not valid')
        for name,digest in source['artifact_sha256'].items():
            if sha(path.parent/name)!=digest:
                raise ValueError('Original model artifact changed')
        if source['method']=='M0':
            pp,_ = frozen_e1(obs,'Left+Right+Body')
        else:
            kind = 'GRU' if source['method'] in ('M1','M3','M4') else 'CNN'
            fitted = model(kind,xx.shape[-1])
            fitted.load_state_dict(torch.load(path.parent/'model.pt',map_location='cpu',weights_only=True))
            pp = predict(fitted,xx)
            del fitted
        result = evaluate(yy,pp,{'test':np.arange(len(external))},external,source['thresholds'])
        result.update(method=source['method'],seed=source['seed'],
            frozen_result_path=str(path.relative_to(ROOT)),frozen_result_sha256=sha(path),
            external_manifest_sha256=sha(output/'manifest.json'),resource=resource_check(),
            fitting_and_threshold_changes=False)
        dest = output/path.parent.name
        dest.mkdir()
        np.savez_compressed(dest/'predictions.npz',probabilities=pp,labels=yy,
            run_ids=np.array([e['run_id'] for e in external]))
        result['predictions_sha256'] = sha(dest/'predictions.npz')
        write(dest/'result.json',result)
        rows.append(dict(method=source['method'],seed=source['seed'],
            metrics=result['metrics'],result_path=str((dest/'result.json').relative_to(ROOT)),
            result_sha256=sha(dest/'result.json')))
        print('EXTERNAL_EVALUATED',source['method'],source['seed'],result['metrics'][-1],flush=True)
    write(output/'summary.json',dict(contract,result_manifest_sha256=sha(output/'manifest.json'),
        evaluated_jobs=len(rows),results=rows,statistical_winner_established=False))


if __name__=='__main__':
    main()
