"""Freeze a larger cohort with genuinely new test configurations reserved in advance."""
from collections import Counter,defaultdict
import argparse
import hashlib
from pathlib import Path

from freeze_sim5090_cohort import episodes,ROLES,OUT
from run_sim5090_v1 import ROOT,read,sha,write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=OUT/'recovery400_manifest_v1.json')
    args = parser.parse_args()
    target = OUT/'screening400_cohort_v1.json'
    if target.exists():
        raise FileExistsError('Never replace a frozen cohort')
    plan_path = args.manifest.resolve()
    plan = read(plan_path)
    rows = episodes()
    if len(rows)<400 or any(sum(r['labels']['overall']==label for r in rows)<120
            for label in ('PASSABLE','BLOCKED')):
        raise ValueError('Need >=400 complete episodes and >=120 each overall class')
    for row in rows:
        run = ROOT/read(ROOT/row['metadata_path'])['raw_run']
        variant_path = run/'solver_order_variant_v1.json'
        row['numerical_variant'] = read(variant_path)['id'] if variant_path.exists() else 'LEGACY_SOLVER_ORDER'
        row['geometry_material_nuisance_key'] = row['nuisance_match_key']
        row['nuisance_match_key'] = hashlib.sha256((row['nuisance_match_key']+':'+
            row['numerical_variant']).encode()).hexdigest()
    old = read(OUT/'exploratory_cohort01.json')['group_roles']
    observed = set(plan['baseline_observed_groups'])
    roles = {}
    for row in rows:
        group = row['group']
        fixture_path = ROOT/read(ROOT/row['metadata_path'])['raw_run']/'recovery_fixture_v1.json'
        config = read(fixture_path) if fixture_path.exists() else None
        if config:
            role = plan['new_profile_roles'][config['profile']]
            if role=='test' and group in observed:
                raise ValueError('Previously observed physical configuration cannot be blind test')
        elif group in old:
            # Prior test predictions influenced selection, so this is a new development cohort.
            role = 'train' if old[group]=='test' else old[group]
        else:
            digest = hashlib.sha256(('5090:recovery400:development:'+group).encode()).digest()[0]%5
            role = ('train','train','train','validation','calibration')[digest]
        if group in roles and roles[group]!=role:
            raise ValueError('One physical configuration assigned conflicting roles')
        roles[group] = role
        row['split'] = role
    for role in ROLES:
        for label in ('left','right','overall'):
            if {r['labels'][label] for r in rows if r['split']==role}!={'PASSABLE','BLOCKED'}:
                raise ValueError('Each role and target must contain both classes: '+role+'/'+label)
    if sum(role=='test' for role in roles.values())<8:
        raise ValueError('Need at least eight independently new valid test configurations')
    train = [r for r in rows if r['split']=='train' and r['scene_id']!='BI_A03_EMPTY_CONTROL']
    pairs = []
    for i,a in enumerate(train):
        for b in train[i+1:]:
            if a['group']==b['group'] or a['nuisance_match_key']!=b['nuisance_match_key']:
                continue
            pairs.append(dict(a=a['run_id'],b=b['run_id'],kind='cross_configuration_positive'
                if a['labels']==b['labels'] else 'hard_negative',
                evidence='Actual audited train labels, equal physical nuisance fields and numerical '
                    'solver variant, distinct physical groups'))
    counts = dict(Counter(p['kind'] for p in pairs))
    if any(counts.get(k,0)<2 for k in ('cross_configuration_positive','hard_negative')):
        raise ValueError('Insufficient actual training matched pairs')
    result = dict(schema='round4070-g.sim5090.cohort.v1',episodes=rows,group_roles=roles,
        role_counts={role:dict(episodes=sum(r['split']==role for r in rows),
            configurations=sum(r==role for r in roles.values())) for role in ROLES},
        matched_pairs=pairs,matched_pair_counts=counts,training_seeds=[40700,40701,40702,40703,40704],
        observation_contract='SIM5090_BI_OBSERVATION_V1',group_contract='SIM5090_PHYSICAL_FIELDS_ONLY_V1',
        split_rule='Recovery manifest fixes new fixture roles before collection/model predictions. '
            'Old development roles retained, old inspected test reassigned train. Other observed '
            'groups use fixed SHA ordering across train/validation/calibration; none are blind test.',
        baseline_observed_groups=sorted(observed),status='400_EPISODE_SCREENING_WITH_RESERVED_NEW_TEST',
        formal_400_episode_target_met=True,source_sha256=sha(__file__),
        reservation_manifest_sha256=sha(plan_path),
        numerical_variant_counts={role:dict(Counter(r['numerical_variant'] for r in rows if r['split']==role))
            for role in ROLES},
        limitations=['400 episodes do not establish statistical sufficiency.',
            'Initial condition repeats are not new physical configurations or internal PhysX RNG seeds.',
            'Fixed left-then-right branch order and unserialized solver caches remain limitations.',
            'Only successful independent physical audits qualify; failed reserved fixtures remain excluded.',
            'The supported contact-last solver variant addresses observed ankle velocity stops; '
                'its setting is recorded per episode. A solver change does not create a new independent '
                'physical configuration or split. Matched pairs never cross numerical variants; '
                'reported test errors are also stratified by numerical variant.',
            'Physics-valid no-contact controls can have identical legal histories with different '
                'outcomes. The separate observability audit records empirical ambiguity and rigid '
                'contact timing; neither labels nor the frozen cutoff are changed to improve scores.',
            'Old external16 and old test results already informed method selection.'])
    write(target,result)
    write(ROOT/'research/round4070_comprehensive_traversability/sim5090_v2/SCREENING400_COHORT_V1.json',
        dict(result,raw_cohort_path=str(target.relative_to(ROOT)),raw_cohort_sha256=sha(target)))
    print('RECOVERY_COHORT_FROZEN',len(rows),result['role_counts'],counts,flush=True)


if __name__=='__main__':
    main()
