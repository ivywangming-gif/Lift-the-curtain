"""Report actual cohort-bound model artifacts, retaining counts per initialization."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from run_sim5090_v1 import ROOT, read, sha, write

DEST = ROOT/'research/round4070_comprehensive_traversability/sim5090_v2'
PRIMARY = 'Left+Right+Body'


def csv_report(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (DEST/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(run, cohort_path):
    manifest_path = run/'training_manifest.json'
    manifest, cohort = read(manifest_path), read(cohort_path)
    selection_split = ('validation' if cohort.get('formal_400_episode_target_met') else 'test')
    observability_path = cohort_path.with_name('screening400_observability_v1.json')
    observability = read(observability_path) if cohort.get('formal_400_episode_target_met') and observability_path.exists() else None
    if observability and observability['cohort_sha256']!=sha(cohort_path):
        raise ValueError('Observability audit uses a different cohort')
    if sha(cohort_path) != manifest['cohort_sha256']:
        raise ValueError('Screening cohort hash mismatch')
    results = []
    for path in sorted(run.glob('*/result.json')):
        result = read(path)
        if result['status'] != 'EXPLORATORY_EVALUATED':
            continue
        if result['training_manifest_sha256'] != sha(manifest_path):
            raise ValueError('Result contract mismatch: '+str(path))
        for name, digest in result['artifact_sha256'].items():
            if sha(path.parent/name) != digest:
                raise ValueError('Model artifact hash mismatch: '+str(path.parent/name))
        with np.load(path.parent/'predictions.npz', allow_pickle=False) as artifact:
            expected = [e['run_id'] for e in cohort['episodes']]
            if artifact['run_ids'].tolist() != expected:
                raise ValueError('Predictions do not use the common ordered cohort')
            if not np.isfinite(artifact['probabilities']).all():
                raise ValueError('Nonfinite model prediction')
        result['raw_result_path'] = str(path.relative_to(ROOT))
        result['raw_result_sha256'] = sha(path)
        results.append(result)
    if not results:
        return None
    screening, per_scene, ablations, ood, risk, group_risk = [], [], [], [], [], []
    errors,scene_choices,numerical_results = [],[],[]
    for result in results:
        identity = {k:result[k] for k in ('method','view','seed','status','raw_result_path','raw_result_sha256')}
        with np.load((ROOT/result['raw_result_path']).with_name('predictions.npz'), allow_pickle=False) as artifact:
            labels = artifact['labels']
            probabilities = artifact['probabilities']
        decisions = np.asarray(result['decisions'])
        test_ids = [i for i,e in enumerate(cohort['episodes']) if e['split']=='test']
        for i in test_ids:
            e = cohort['episodes'][i]
            for j,target in enumerate(('left','right','overall')):
                if decisions[i,j]>=0 and decisions[i,j]!=labels[i,j]:
                    errors.append(dict(identity,run_id=e['run_id'],physical_configuration=e['group'],
                        scene_id=e['scene_id'],target=target,truth=int(labels[i,j]),
                        numerical_variant=e.get('numerical_variant','LEGACY_SOLVER_ORDER'),
                        decision=int(decisions[i,j]),probability=float(probabilities[i,j]),
                        error='FALSE_PASS' if decisions[i,j]==1 else 'FALSE_REJECT'))
        if cohort.get('numerical_variant_counts'):
            from train_sim5090_screening_v2 import metrics
            variants = sorted({cohort['episodes'][i]['numerical_variant'] for i in test_ids})
            for variant in variants:
                ids = [i for i in test_ids if cohort['episodes'][i]['numerical_variant']==variant]
                for j,target in enumerate(('left','right','overall')):
                    m = metrics(labels[ids,j],probabilities[ids,j],decisions[ids,j])
                    if result['method']=='M0':
                        m.update(brier='',ece='')
                    numerical_results.append(dict(identity,numerical_variant=variant,target=target,
                        configurations=len({cohort['episodes'][i]['group'] for i in ids}),**m))
        for sid in sorted({cohort['episodes'][i]['scene_id'] for i in test_ids}):
            ids = [i for i in test_ids if cohort['episodes'][i]['scene_id']==sid and labels[i,0]!=labels[i,1]]
            chosen = [i for i in ids if decisions[i,int(np.argmax(probabilities[i,:2]))]==1]
            correct = sum(labels[i,int(np.argmax(probabilities[i,:2]))]==1 for i in chosen)
            scene_choices.append(dict(identity,scene_id=sid,asymmetric_episodes=len(ids),
                covered=len(chosen),correct=int(correct),accuracy=correct/len(chosen) if chosen else None))
        for target_index,target in enumerate(('left','right','overall')):
            for label,error_name,wrong in ((0,'false_pass',1),(1,'false_reject',0)):
                by_group = {}
                for i in test_ids:
                    if labels[i,target_index]==label:
                        group = cohort['episodes'][i]['group']
                        by_group[group] = by_group.get(group,False) or bool(decisions[i,target_index]==wrong)
                n,k = len(by_group),sum(by_group.values())
                upper = float(beta.ppf(.95,k+1,n-k)) if k<n else 1. if n else None
                group_risk.append(dict(identity,target=target,error=error_name,
                    configurations_with_class=n,configurations_with_any_error=k,
                    one_sided_95pct_upper_under_iid_configuration_assumption=upper,
                    scope='Any observed error per physical configuration at the calibration-chosen point. '
                        'Exact binomial upper bound assumes independent identically sampled configurations; '
                        'these purposive simulation fixtures do not establish a population risk guarantee. '
                        'Abstention reduces coverage and is not an error. Never pool model seeds.'))
        costs = {k:result[k] for k in ('parameter_count','algorithm_training_seconds',
            'end_to_end_inference_ms_per_episode')}
        for metric in result['metrics']:
            row = dict(identity, **metric, **costs)
            row['count_scope'] = 'Actual episodes within this initialization; never sum across training seeds'
            if result['method']=='M0':
                row.update(brier='', ece='')
            screening.append(row)
            if metric['split']=='test' and metric['target']=='overall':
                ablations.append(row)
        for metric in result['per_scene']:
            row = dict(identity, **metric)
            if result['method']=='M0':
                row.update(brier='', ece='')
            per_scene.append(row)
        uncertainty = result['uncertainty']
        ood.append(dict(identity, train_configurations=cohort['role_counts']['train']['configurations'],
            test_configurations=cohort['role_counts']['test']['configurations'],
            interval_status=uncertainty['interval_status'],
            valid_two_class_bootstrap_replicates=uncertainty['valid_two_class_bootstrap_replicates'],
            balanced_accuracy_95pct=json.dumps(uncertainty['balanced_accuracy_95pct']),
            scope='Whole-configuration held-out exploratory test; not a claim of held-out-family generalization',
            **{k:v for k,v in result['choice'].items() if k!='reason'}))
        risk.extend(dict(identity, **point, scope='Descriptive test curve; no test threshold selection')
            for point in result['risk_coverage'])
    for name, rows in (('BIMANUAL_MODEL_SCREENING.csv',screening),
            ('PER_SCENE_MODEL_RESULTS.csv',per_scene),('SINGLE_VS_BIMANUAL_ABLATION.csv',ablations),
            ('OOD_SCREENING_RESULTS.csv',ood),('RISK_COVERAGE_RESULTS.csv',risk),
            ('CONFIGURATION_RISK_LIMITS.csv',group_risk)):
        csv_report(name, rows)
    csv_report('METHOD_ERROR_CASES.csv',errors)
    csv_report('PER_SCENE_SIDE_CHOICE.csv',scene_choices)
    csv_report('PER_NUMERICAL_VARIANT_RESULTS.csv',numerical_results)
    aggregates = []
    for method in ('M0','M1','M2','M3','M4','M5','M6'):
        selected = [r for r in results if r['method']==method and r['view']==PRIMARY]
        expected_seeds = [0] if method=='M0' else cohort['training_seeds']
        complete = sorted(r['seed'] for r in selected)==sorted(expected_seeds)
        metric = [next(m for m in r['metrics'] if m['split']=='test' and m['target']=='overall') for r in selected]
        row = dict(method=method,view=PRIMARY,complete_requested_initializations=complete,
            evaluated_initializations=len(selected),test_episodes=cohort['role_counts']['test']['episodes'],
            test_configurations=cohort['role_counts']['test']['configurations'])
        for key in ('tp','tn','fp','fn','uncertain','false_pass','false_reject','coverage','balanced_accuracy'):
            values = [m[key] for m in metric if m[key] is not None]
            row[key+'_mean'] = float(np.mean(values)) if values else None
            row[key+'_std_training_initializations'] = float(np.std(values)) if values else None
        row['all_seeds_empirical_test_risk_within_5pct'] = bool(complete and all(
            m['false_pass'] is not None and m['false_reject'] is not None
            and m['false_pass']<=.05 and m['false_reject']<=.05 for m in metric))
        row['all_targets_all_seeds_empirical_risk_within_5pct'] = bool(complete and all(
            m['false_pass'] is not None and m['false_reject'] is not None and
            m['false_pass']<=.05 and m['false_reject']<=.05
            for r in selected for m in r['metrics'] if m['split']=='test'))
        selection = [m for r in selected for m in r['metrics'] if m['split']==selection_split]
        selection_overall = [m for m in selection if m['target']=='overall']
        row['selection_split'] = selection_split
        row['all_targets_all_seeds_selection_risk_within_5pct'] = bool(complete and all(
            m['false_pass'] is not None and m['false_reject'] is not None and
            m['false_pass']<=.05 and m['false_reject']<=.05 for m in selection))
        for key in ('coverage','balanced_accuracy'):
            values = [m[key] for m in selection_overall if m[key] is not None]
            row['selection_'+key+'_mean'] = float(np.mean(values)) if values else None
        row['parameter_count'] = selected[0]['parameter_count'] if selected else None
        aggregates.append(row)
    csv_report('METHOD_INITIALIZATION_SUMMARY.csv',aggregates)
    all_complete = all(r['complete_requested_initializations'] for r in aggregates)
    eligible = [r for r in aggregates if r['method']!='M0'
        and r['all_targets_all_seeds_selection_risk_within_5pct'] and r['selection_coverage_mean']>0]
    ordered = sorted(eligible,key=lambda r:(-r['selection_coverage_mean'],
        -r['selection_balanced_accuracy_mean'],r['parameter_count']))
    provisional = [r['method'] for r in ordered[:2]] if all_complete else []
    tied = [r['method'] for r in ordered if ordered and
        (r['selection_coverage_mean'],r['selection_balanced_accuracy_mean']) ==
        (ordered[0]['selection_coverage_mean'],ordered[0]['selection_balanced_accuracy_mean'])] if all_complete else []
    test_ids = [e for e in cohort['episodes'] if e['split']=='test']
    asymmetric = sum(e['labels']['left']!=e['labels']['right'] for e in test_ids)
    summary = dict(status='EXPLORATORY_EVALUATED' if all_complete else 'PARTIAL_ACTUAL_MODEL_RESULTS',
        cohort_path=str(cohort_path.relative_to(ROOT)),cohort_sha256=sha(cohort_path),
        training_manifest_path=str(manifest_path.relative_to(ROOT)),training_manifest_sha256=sha(manifest_path),
        episodes=len(cohort['episodes']),role_counts=cohort['role_counts'],
        numerical_variant_counts=cohort.get('numerical_variant_counts'),
        primary_view=PRIMARY,method_initialization_summary=aggregates,
        evaluated_model_jobs=len(results),methods_trained=len({r['method'] for r in results if r['method']!='M0'}),
        evaluated_jobs_by_view=dict(Counter(r['view'] for r in results)),
        asymmetric_test_episodes=asymmetric,
        provisional_learning_candidates=provisional,primary_metric_tied_top_methods=tied,
        statistical_winner_established=False,
        observability_audit=dict(path=str(observability_path.relative_to(ROOT)),sha256=sha(observability_path),
            conflicting_history_cells=observability['conflicting_history_cells'],
            episodes_in_conflicting_history_cells=observability['episodes_in_conflicting_history_cells'],
            test_episodes_with_history_seen_in_development=len(observability['test_episodes_with_history_seen_in_development']),
            deterministic_full_coverage_bounds=observability['deterministic_full_coverage_bounds']) if observability else None,
        selection_split=selection_split,
        ranking_scope='Descriptive '+selection_split+' primary-view coverage at each calibration-chosen operating point, '
            'requiring all five seeds and all three targets to satisfy empirical '+selection_split+
            ' false-pass/reject <=5%; no population risk guarantee. '
            +('Candidate selection uses validation only; reserved new test is confirmation only. '
                'No test thresholds or candidate selection.' if selection_split=='validation' else
                'Selection uses this exploratory test and needs new independent confirmation.'),
        limitations=['Training seeds are repeated fits on the same test episodes, not new physical samples.',
            'Abstentions count against coverage-aware balanced accuracy.',
            'M0 scores are fixed three-valued decisions; Brier/ECE are not reported as probability calibration.',
            'Left-then-right action order and unexposed solver caches limit causal interpretation of side differences.',
            'Physical configuration separation does not guarantee new causal-history tensors. '
                'Identical inputs with conflicting labels and cross-split input equivalence are '
                'reported separately; no contact truth is added and no difficult label is removed.',
            'Perfect observed predictions can produce a degenerate bootstrap interval; this does not establish '
                'zero population risk. Configuration class counts and assumption-dependent binomial bounds '
                'are reported separately in CONFIGURATION_RISK_LIMITS.csv.',
            'No asymmetric test outcomes means left/right choice cannot be assessed.'],
        source_sha256=sha(__file__),
        raw_results=[dict(path=r['raw_result_path'],sha256=r['raw_result_sha256']) for r in results])
    write(DEST/'MODEL_SCREENING_ACTUAL_STATUS.json',summary)
    text = (f'# 方法筛选实际结果\n\n状态：{summary["status"]}。共同 cohort 有 {len(cohort["episodes"])} 条真实双手 episode；'
        f'分组为 {cohort["role_counts"]}。已完成 {len(results)} 个方法、视图和初始化组合。'
        '原始 TP/TN/FP/FN 按每个训练初始化分别报告，未把五次训练重复计为五倍独立样本。\n\n')
    for row in aggregates:
        text += (f'- {row["method"]}：完成 {row["evaluated_initializations"]} 个初始化；'
            f'测试覆盖率均值 {row["coverage_mean"]}，False-pass {row["false_pass_mean"]}，'
            f'False-reject {row["false_reject_mean"]}，coverage-aware BA {row["balanced_accuracy_mean"]}。\n')
    text += (f'\n最多两个探索候选：{provisional if provisional else "尚无满足完整比较和经验风险条件的选择"}。'
        f'候选选择仅依据 {selection_split}，按其覆盖率、BA、参数量顺序截取；并列方法为 {tied}，'
        '不表示自监督或 Matched SupCon 已证明额外收益。'
        f'测试中的左右结果不对称 episode 为 {asymmetric}；为零时不能评价左右位置选择。'
        '单手与双手消融见 SINGLE_VS_BIMANUAL_ABLATION.csv；未完成视图不能推断优势。'
        '这是探索筛选，尚未建立有统计依据的最终优胜方法；训练 seed 不代表新的物理配置。'
        '400–600 条、类别和独立配置覆盖目标仍须单独核对。\n')
    text += '\n单手与时序消融的实际测试均值（仍为同一批测试 episode）：\n\n'
    for method in ('M1','M2','M3','M4','M5','M6'):
        text += '- '+method+'：'
        for view in ('Left only','Right only','Left+Right','Left+Right+Body','Time-order permutation'):
            selected = [r for r in results if r['method']==method and r['view']==view]
            metric = [next(m for m in r['metrics'] if m['split']=='test' and m['target']=='overall') for r in selected]
            if len(metric)==len(cohort['training_seeds']):
                text += f'{view} 覆盖率 {np.mean([m["coverage"] for m in metric]):.4f}；'
            else:
                text += f'{view} 未完成；'
        text += '\n'
    text += ('\n打乱时间顺序后仍正确，不能证明模型依赖时序结构；'
        '单手与双手在少量对称测试配置上的接近结果，不能证明双手信息优势。'
        '配置级风险样本数及假设独立同分布时的精确二项上界见 CONFIGURATION_RISK_LIMITS.csv；'
        '零错误或退化到 [1,1] 的 bootstrap 区间不代表总体零风险。\n')
    (DEST/'METHOD_SCREENING_DECISION_ZH.md').write_text(text)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cohort',type=Path,required=True)
    args = parser.parse_args()
    result = summarize(args.run.resolve(),args.cohort.resolve())
    print(json.dumps({k:v for k,v in (result or {}).items() if k not in ('raw_results','method_initialization_summary')}))


if __name__=='__main__':
    main()
