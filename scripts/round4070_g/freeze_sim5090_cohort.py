"""Freeze complete actual shared-probe episodes and whole-configuration splits."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from export_sim5090_paired import validate
from admit_sim5090_candidates import canonical_physical_group
from run_sim5090_v1 import ROOT, read, sha, write

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'
ROLES = ('train','validation','calibration','test')


def episodes():
    rows = []
    for path in sorted((OUT/'paired_dataset_v1').glob('*/metadata.json')):
        m = read(path)
        if not m['fully_labeled_left_right_overall']:
            continue
        run = ROOT/m['raw_run']
        labels, _ = validate(run)
        if canonical_physical_group(run)!=m['physical_configuration_group']:
            raise ValueError('Physical configuration grouping changed')
        if sha(run/'episode_labels_paired_v1.json') != m['independent_outcome_sha256'] or labels['labels'] != m['labels']:
            raise ValueError('Independent outcome changed')
        if sha(path.parent/'observations.npz') != m['observations_sha256']:
            raise ValueError('Common history changed')
        with np.load(path.parent/'observations.npz', allow_pickle=False) as a:
            if (a['observations'].shape != a['validity'].shape or not np.isfinite(a['observations']).all()
                    or len(a['timestamps']) < 4 or np.ptp(a['timestamps']) > 2.+1e-9
                    or not np.allclose(np.diff(a['timestamps']),.005,rtol=0,atol=1e-7)):
                raise ValueError('Common observation clock/validity failed')
        scene = read(run/'effective_scene.json')['asset']['scene_config']
        nuisance = {k:scene[k] for k in ('geometry','physics','topology','sheets') if k in scene}
        nuisance = json.loads(json.dumps(nuisance))
        nuisance.get('geometry',{}).pop('center_x_m',None)
        rows.append(dict(run_id=m['run_id'], labels=m['labels'],
            group=m['physical_configuration_group'], scene_id=read(run/'run_config.json')['scene_id'],
            seed=m['initial_condition_seed'], metadata_path=str(path.relative_to(ROOT)), metadata_sha256=sha(path),
            observations_sha256=m['observations_sha256'],
            nuisance_match_key=hashlib.sha256(json.dumps(nuisance,sort_keys=True).encode()).hexdigest()))
    return rows


def assign_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['group']].append(row)
    strata = defaultdict(list)
    for group, items in groups.items():
        signature = tuple(sorted({tuple(r['labels'][k] for k in ('left','right','overall')) for r in items}))
        strata[signature].append(group)
    roles = {}
    for signature, members in strata.items():
        forced_train = [g for g in members if any(r['scene_id']=='BI_A03_EMPTY_CONTROL' for r in groups[g])]
        remaining = sorted(set(members)-set(forced_train), key=lambda g:hashlib.sha256(('5090:'+g).encode()).hexdigest())
        if len(members)<4 or len(remaining)<3:
            for group in remaining:
                digest = hashlib.sha256(('5090:rare:'+group).encode()).digest()
                roles[group] = ROLES[digest[0]%len(ROLES)]
            for group in forced_train:
                roles[group] = 'train'
            continue
        held_out = max(1,min(len(members)//5,(len(remaining)-1)//3))
        for index,role in enumerate(('test','calibration','validation')):
            for group in remaining[index*held_out:(index+1)*held_out]:
                roles[group] = role
        for group in forced_train+remaining[3*held_out:]:
            roles[group] = 'train'
    for role in ROLES:
        selected = [r for r in rows if roles[r['group']]==role]
        for target in ('left','right','overall'):
            if {r['labels'][target] for r in selected} != {'PASSABLE','BLOCKED'}:
                raise ValueError('Both classes required in each role/target: '+role+'/'+target)
    return roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='exploratory_cohort01')
    args = parser.parse_args()
    if Path(args.name).name != args.name:
        raise ValueError('Cohort name must be a basename')
    target = OUT/(args.name+'.json')
    if target.exists():
        raise FileExistsError('Do not replace a frozen cohort')
    rows = episodes()
    if len(rows) < 120:
        raise ValueError(f'Exploratory minimum is 120 real episodes, found {len(rows)}')
    roles = assign_groups(rows)
    for row in rows:
        row['split'] = roles[row['group']]
    pairs = []
    train = [r for r in rows if r['split']=='train' and r['scene_id']!='BI_A03_EMPTY_CONTROL']
    for i,a in enumerate(train):
        for b in train[i+1:]:
            if a['group']==b['group'] or a['nuisance_match_key']!=b['nuisance_match_key']:
                continue
            same = a['labels']==b['labels']
            pairs.append(dict(a=a['run_id'],b=b['run_id'],
                kind='cross_configuration_positive' if same else 'hard_negative',
                evidence='Both actual candidate branches audited; equal geometry (except approach distance), '
                    'surface dynamics, topology and sheet layout; differing wall presence/gap or approach distance. '
                    'Training labels only; physical metadata never enters deployed tensors.'))
    pair_counts = Counter(p['kind'] for p in pairs)
    result = dict(schema='round4070-g.sim5090.cohort.v1', episodes=rows,group_roles=roles,
        role_counts={role:dict(episodes=sum(r['split']==role for r in rows),
            configurations=sum(v==role for v in roles.values())) for role in ROLES},
        matched_pairs=pairs,matched_pair_counts=dict(pair_counts),
        training_seeds=[40700,40701,40702,40703,40704],
        observation_contract='SIM5090_BI_OBSERVATION_V1',group_contract='SIM5090_PHYSICAL_FIELDS_ONLY_V1',
        split_rule='Fixed SHA256(5090:canonical_group) ordering within label-pattern strata; approximately '
            '20% of configurations each to test/calibration/validation, remaining train (at least one '
            'configuration in each role). Each split must separately contain both '
            'classes for left/right/overall. Strata with fewer than four groups use first byte of '
            'SHA256(5090:rare:canonical_group) modulo four roles; their groups remain intact. '
            'EMPTY reference configuration forced into train.',
        status='EXPLORATORY_ONLY',formal_400_episode_target_met=len(rows)>=400,
        source_sha256=sha(__file__),
        limitations=['A small number of held-out configurations cannot support strong OOD conclusions.',
            'Initial-condition seeds are not independent physical configurations or PhysX internal RNG seeds.',
            'Candidate actions execute left then right after verified explicit-state restoration; '
                'unexposed solver caches are not restored, so action-order effects are not ruled out.',
            'Symmetric candidate outcomes cannot establish left-versus-right information advantage.'])
    write(target,result)
    report = ROOT/'research/round4070_comprehensive_traversability/sim5090_v2'/(args.name.upper()+'.json')
    write(report,dict(result,raw_cohort_path=str(target.relative_to(ROOT)),raw_cohort_sha256=sha(target)))
    print('COHORT_FROZEN', len(rows), result['role_counts'], result['matched_pair_counts'])


if __name__=='__main__':
    main()
