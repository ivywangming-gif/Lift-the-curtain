"""Saved Validation probabilities and frozen-rule diagnostics; no model fitting."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_sim5090_core_v4 import V, REP, read, write, sha
from evaluate_sim5090_core_v4_frozen import load_validation_histories, validation_episodes
import train_sim5090_core_v4 as trainer


def main():
    pointer = read(V / 'LATEST_FROZEN_VALIDATION.json')
    result_path = Path(pointer['summary_path'])
    assert sha(result_path) == pointer['summary_sha256']
    result = read(result_path)
    assert sha(result['manifest']['path']) == result['manifest']['sha256']
    # Pin the evaluated cohort, rather than a rolling cohort that may have grown.
    cohort_path = Path(pointer['output']) / 'evaluation_cohort.json'
    cohort = read(cohort_path)
    assert sha(cohort_path) == pointer['cohort_sha256']
    training = read(pointer['training_manifest_path'])
    assert sha(pointer['training_manifest_path']) == pointer['training_manifest_sha256']
    grouped = defaultdict(list)
    predictions = defaultdict(dict)
    for fit in result['methods']:
        evaluation = read(fit['evaluation']['path'])
        assert sha(fit['evaluation']['path']) == fit['evaluation']['sha256']
        prediction_source = evaluation['predictions']['json']
        assert sha(prediction_source['path']) == prediction_source['sha256']
        saved = read(prediction_source['path'])
        rows = saved['rows'] if isinstance(saved, dict) else saved
        grouped[fit['method']].append(fit)
        predictions[fit['method']][fit['seed']] = rows
    records = []
    for method, fits in grouped.items():
        final = [f['metrics']['final_prefix_per_history'] for f in fits]
        record = dict(method=method, initializations=len(fits),
                      validation_histories=result['validation_counts']['histories'],
                      validation_configs=result['validation_counts']['configurations'],
                      validation_families=result['validation_counts']['families'],
                      mean_final_history_log_loss=float(np.mean([f['history_balanced_mean_log_loss'] for f in final])),
                      mean_final_config_log_loss=float(np.mean([f['metrics']['final_prefix_configuration_balanced']['log_loss'] for f in fits])),
                      ci95=None, ci_status=fits[0]['metrics']['ci_status'], certified=False)
        for key in ('TP', 'TN', 'FP', 'FN'):
            values = [f['diagnostic_confusion_0p5'][key] for f in final]
            record[key + '_min'] = min(values)
            record[key + '_max'] = max(values)
        record['B_prefixes_above_0p5_by_seed'] = [f['metrics']['all_prefixes']['diagnostic_confusion_0p5']['FP'] for f in fits]
        records.append(record)
    all_final_correct = all(r['FP_max'] == 0 and r['FN_max'] == 0 for r in records)
    support = result['validation_counts']
    interpretation = ('所有方法末次判断均正确，包括单帧MLP和单手消融。因此当前证据不能证明完整时序、选择性记忆、响应预测或双手融合有独立收益。'
                      if all_final_correct else
                      '不同方法存在末次判断错误，逐方法及初始化结果见表。少量开发配置尚不能建立完整时序、选择性记忆、响应预测或双手融合的独立收益。')
    selected = validation_episodes(cohort, training)
    data, names, _ = load_validation_histories(selected, cohort_path)
    frozen_rules_path = Path(pointer['training_manifest_path']).parent / 'rules_frozen_default.json'
    assert read(frozen_rules_path)['settings'] == trainer.RULE_DEFAULT
    rules = trainer.rule_baselines(data, names)
    rule_output = Path(pointer['output']) / 'posthoc_rules_frozen_default.json'
    if rule_output.exists():
        assert read(rule_output) == rules
    else:
        write(rule_output, rules)
    rules_summary = [dict(kind=r['kind'], window_s=r['window_s'], coverage=r['coverage']['validation'])
                     for r in rules['results']]
    fig_path = REP / 'CORE_V4_FIGURES' / 'VALIDATION_PREFIX_PROBABILITIES.png'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(selected), figsize=(16, 8), squeeze=False)
    method_rows = [('MLP-S', 'R1', 'R2'), ('R1_LEFT_ONLY', 'R1_RIGHT_ONLY', 'R1')]
    for j, episode in enumerate(selected):
        for k, methods in enumerate(method_rows):
            ax = axes[k, j]
            for method in methods:
                runs = [[r for r in predictions[method][seed] if r['episode_id'] == episode['episode_id']]
                        for seed in sorted(predictions[method])]
                times = np.asarray([r['prefix_elapsed_s'] for r in runs[0]])
                assert all(np.array_equal(times, [r['prefix_elapsed_s'] for r in run]) for run in runs)
                values = np.asarray([[r['p_trav'] for r in run] for run in runs])
                ax.plot(times, values.mean(0), '.-', label=method)
                ax.fill_between(times, values.min(0), values.max(0), alpha=.12)
            label = {0: 'B', 1: 'P', -1: 'U'}[episode['label']]
            ax.set_title(('6cm wall' if '06CM' in episode['scene_id'] else 'No wall') +
                         ' / ' + episode['role'] + ' / post-hoc truth ' + label)
            ax.axhline(.5, color='grey', ls='--', lw=.8)
            ax.set_ylim(-.03, 1.03)
            ax.set_ylabel('p_trav (UNCERTIFIED)')
            ax.set_xlabel('Recorded seconds from ADVANCE')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    fig.suptitle(f"Frozen Validation: {support['histories']} histories, {support['configurations']} configurations, {support['families']} outer-cloth families\n"
                 'Markers are saved causal prefixes; bands are 5-initialization ranges, NOT confidence intervals', fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    summary = dict(schema='CORE_V4_FROZEN_VALIDATION_POSTHOC_V1',
                   evaluator_result=dict(path=str(result_path), sha256=sha(result_path)),
                   script=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
                   support=support, methods=records, frozen_rules=rules_summary,
                   rule_predictions=dict(path=str(rule_output), sha256=sha(rule_output)),
                   figure=str(fig_path), threshold=.5, threshold_is_diagnostic=True,
                   winner_selection=False, certified=False, test_calibration_confirmation_histories_opened=False,
                   all_neural_final_prefixes_correct=all_final_correct, interpretation=interpretation)
    write(REP / 'CORE_V4_FROZEN_VALIDATION_SUMMARY.json', summary)
    with (REP / 'CORE_V4_FROZEN_VALIDATION_METHODS.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    lines = ['Core V4 冻结模型首次Validation结果', '',
             f"当前为{support['families']}个外层物理家族、P/B各{support['by_label']['1']['configurations']}/{support['by_label']['0']['configurations']}个物理配置、{support['histories']}条历史。P的配对reference/probe是同一配置，不能算两个独立配置。{result['checkpoint_count']}个冻结checkpoint只做CPU推理；未重训、未重估归一化、未调阈值，未读取Test/Calibration/Confirmation历史。", '',
             '| 方法 | 初始化 | 末次TP/TN/FP/FN（每初始化） | 平均末次log-loss |',
             '|---|---:|---|---:|']
    for row in records:
        confusion = '/'.join(str(row[k + '_min']) if row[k + '_min'] == row[k + '_max'] else str((row[k + '_min'], row[k + '_max'])) for k in ('TP', 'TN', 'FP', 'FN'))
        lines.append(f"| {row['method']} | {row['initializations']} | {confusion} | {row['mean_final_history_log_loss']:.6f} |")
    lines += ['', interpretation + '不能据此给出最终方法排名。', '',
              '部分B早期前缀概率大于0.5；这是一条B历史上的多个时间点，不是多个独立错误试验。阈值0.5只作诊断，全部输出仍为UNCERTIFIED。尚不具备5%风险认证或在线提前放行条件。', '',
              '单手消融仍保留共同身体和双侧已执行/计划动作；图中阴影仅为五初始化范围，不是配置级置信区间。独立配置不足，CI未估计。', '',
              '冻结If–else及历史规则分别保存候选判断及CONTINUE/UNCERTIFIED语义，不把规则候选覆盖率当成认证导航覆盖率：']
    for item in rules_summary:
        lines.append(f"\n- {item['kind']}，窗口{item['window_s']}s：{item['coverage']}。")
    lines += ['', f"原始冻结评估：`{result_path}`。", '',
              '[保存的概率曲线](CORE_V4_FIGURES/VALIDATION_PREFIX_PROBABILITIES.png)；[逐方法数据](CORE_V4_FROZEN_VALIDATION_METHODS.csv)。']
    (REP / 'CORE_V4_FROZEN_VALIDATION_RESULTS_ZH.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(support=summary['support'], methods=len(records), rule_candidates=rules_summary,
                         no_independent_complex_model_gain_established=True), ensure_ascii=False))


if __name__ == '__main__':
    main()
