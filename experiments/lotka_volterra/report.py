"""Summarize the settings chosen on independent pilot series."""
from pathlib import Path
import json

import numpy as np

from ..shared import read_npz, write_json, write_csv
from .data import source_manifest
from .protocol import METHODS

FIELDS = ('accuracy', 'balanced_accuracy', 'ba_pos', 'ba_neg', 'mean_sign_ba',
          'f1', 'auroc', 'auprc', 'auprc_trapezoid', 'training_mse', 'edges', 'runtime_seconds')


def aggregate(path):
    from .run import completed
    path = Path(path)
    config = json.loads((path/'manifest.json').read_text(encoding='utf-8'))['config']
    selection = json.loads((path/'selection.json').read_text(encoding='utf-8'))['profiles']
    all_tasks = json.loads((path/'main_tasks.json').read_text(encoding='utf-8'))
    rows = [completed(path, task) for task in all_tasks]
    if any(row is None for row in rows):
        raise ValueError('Cannot aggregate an incomplete main experiment.')
    main = [r for r in rows if r['profile'] == selection[r['method']]]
    summaries = []
    for method in METHODS:
        part = [r for r in main if r['method'] == method]
        if {r['replicate'] for r in part} != set(config['main_replicates']):
            raise ValueError(f'Missing selected main replicate: {method}')
        row = dict(method=method, n=len(part))
        for key in FIELDS:
            values = [r[key] for r in part]
            row[key+'_mean'] = float(np.mean(values))
            row[key+'_sd'] = float(np.std(values, ddof=0))
        summaries.append(row)
    write_csv(path/'main_metrics.csv', main)
    write_csv(path/'summary.csv', summaries)
    write_json(path/'gvar_selected_setting.json', dict(
        criterion=config['selection_metric'], data='independent simulated pilot series',
        profile=selection['GVAR'],
        **next(r for r in summaries if r['method']=='GVAR')))
    comparison = []
    if config['mode'] == 'full':
        for method in ('GVAR', 'Linear-VAR'):
            actual = next(r for r in summaries if r['method'] == method)
            for key, (mean, sd) in source_manifest()['paper_table3'][method].items():
                comparison.append(dict(method=method, metric=key,
                                       selection='independent pilot mean sign BA' if method=='GVAR' else 'fixed FDR 0.05',
                                       reproduced_mean=actual[key+'_mean'],
                                       reproduced_sd=actual[key+'_sd'], paper_mean=mean, paper_sd=sd,
                                       mean_difference=actual[key+'_mean']-mean))
        write_csv(path/'paper_table3_comparison.csv', comparison)
    render(path, main, summaries, config)
    write_json(path/'completion.json', dict(complete=True, expected_jobs=len(all_tasks),
        completed_jobs=len(rows), selected_evaluations=len(main), mode=config['mode']))
    for row in summaries:
        print(f"{row['method']}: BA+={row['ba_pos_mean']:.4f}+/-{row['ba_pos_sd']:.4f}, "
              f"BA-={row['ba_neg_mean']:.4f}+/-{row['ba_neg_sd']:.4f}, F1={row['f1_mean']:.4f}")
    return summaries


def render(path, main, summaries, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = path/'figures'
    output.mkdir(exist_ok=True)
    colors = ['#087F8C', '#D55E00', '#777777']
    def save(fig, name):
        for ext in ('pdf', 'png'):
            fig.savefig(output/f'{name}.{ext}', dpi=180, bbox_inches='tight')
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    for ax, key, title in zip(axes, ['ba_pos', 'ba_neg', 'balanced_accuracy'],
                              ['Positive effects', 'Negative effects', 'Graph recovery']):
        ax.bar(range(3), [r[key+'_mean'] for r in summaries], color=colors,
               yerr=[r[key+'_sd'] for r in summaries], capsize=4)
        ax.set_xticks(range(3), METHODS, rotation=15)
        ax.set_ylim(0, 1.04)
        ax.set_title(title)
        ax.set_ylabel('Balanced accuracy')
    save(fig, 'signed_recovery')
    representative = min(config['main_replicates'])
    selected = [next(r for r in main if r['method'] == method and r['replicate'] == representative)
                for method in METHODS]
    arrays = [read_npz(path/'jobs'/r['id']/'evaluation.npz') for r in selected]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), constrained_layout=True)
    for ax, name, matrix in zip(axes, ['Truth', *METHODS], [arrays[0]['truth_signed'], *[a['signed'] for a in arrays]]):
        matrix = matrix.copy()
        np.fill_diagonal(matrix, 0)
        ax.imshow(matrix, vmin=-1, vmax=1, cmap='RdBu')
        ax.set_title(name)
        ax.set_xlabel('Source')
        ax.set_ylabel('Target')
    save(fig, 'signed_structures')
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.2), constrained_layout=True)
    source, target = 0, 10
    for column, (method, data) in enumerate(zip(METHODS, arrays)):
        for row, (s, t, label) in enumerate([(source, target, 'Prey → predator'), (target, source, 'Predator → prey')]):
            ax = axes[row, column]
            ax.plot(np.arange(len(data['coefficients']))+1, data['coefficients'][:, 0, t, s], color=colors[column], lw=.8)
            ax.axhline(0, color='#999999', lw=.7)
            ax.set_title(f'{method}: {label}')
            ax.set_xlabel('Time')
            ax.set_ylabel('Coefficient')
    save(fig, 'coefficient_traces')
