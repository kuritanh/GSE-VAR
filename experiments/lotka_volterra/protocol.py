"""Study configuration, exact reference inference, and per-fit persistence."""
from pathlib import Path
import random

import numpy as np
import torch

from ..shared import (Run, digest, lagged, read_npz, write_npz, write_csv,
                      state_arrays, graph_metrics, sign_metrics, fit_gse, gse_profile)
from ..reference.gvar.senn import SENNGC
from ..reference.gvar.epoch import run_epoch
from ..reference.gvar.linvar import LinVAR
from .data import source_manifest

METHODS = ('GSE-VAR', 'GVAR', 'Linear-VAR')


def configuration(mode='full'):
    if mode not in ('full', 'smoke'):
        raise ValueError(mode)
    small = mode == 'smoke'
    reference = source_manifest()['published_gvar_grid']
    return dict(mode=mode, length=64 if small else 2000, p=20, order=1,
                pilot_seeds=[10000] if small else [10000, 10001, 10002],
                main_replicates=[0, 1] if small else list(range(5)),
                pilot_training_seed=142, selection_metric='mean_sign_ba',
                hidden=[4] if small else [32],
                budgets=[.003, .03] if small else [.003, .01, .03, .1, .2],
                gse_smooths=[.01, .1], gse_main_selected_only=True, gvar_main_selected_only=True,
                epochs=3 if small else 10000, check_every=1 if small else 1000,
                gvar_hidden=4 if small else 50, gvar_layers=1 if small else 2,
                gvar_epochs=2 if small else 500, gvar_check_every=1 if small else 100,
                gvar_batch=32 if small else 256, gvar_lr=.0001,
                gvar_lambdas=[0., .25] if small else reference['lambdas'],
                gvar_gammas=[0.] if small else reference['gammas'],
                gvar_quantiles=20, preprocessing='published full-series standardization',
                matrix_axes=['target', 'source'], exclude_self=True)


def profiles(config, method):
    if method == 'GSE-VAR':
        return [gse_profile(method, 1, 20, width, budget, config['epochs'], smooth=smooth)
                for width in config['hidden'] for budget in config['budgets']
                for smooth in config.get('gse_smooths', [.01])]
    if method == 'GVAR':
        return [dict(order=1, hidden=config['gvar_hidden'], layers=config['gvar_layers'],
                     epochs=config['gvar_epochs'], lam=lam, smooth=gamma,
                     lr=config['gvar_lr'], batch=config['gvar_batch'], grid_i=i, grid_j=j)
                for i, lam in enumerate(config['gvar_lambdas'])
                for j, gamma in enumerate(config['gvar_gammas'])]
    if method == 'Linear-VAR':
        return [dict(order=1, estimator='statsmodels VAR + joint F tests + BH(.05)')]
    raise ValueError(method)


def tasks(config, phase, selection=None):
    records = []
    if phase not in ('pilot', 'main'):
        raise ValueError(phase)
    replicates = config['pilot_seeds'] if phase == 'pilot' else config['main_replicates']
    for method in METHODS:
        if phase == 'pilot' and method == 'Linear-VAR':
            continue
        candidates = profiles(config, method)
        if phase == 'main' and method == 'GSE-VAR':
            candidates = ([selection[method]] if config.get('gse_main_selected_only', False) else
                          [p for p in candidates if p['hidden'] == selection[method]['hidden']])
        if phase == 'main' and method == 'GVAR' and config.get('gvar_main_selected_only', False):
            candidates = [selection[method]]
        for profile in candidates:
            for replicate in replicates:
                seed = (42+profile['grid_i']+profile['grid_j'] if method == 'GVAR' else
                        config['pilot_training_seed'] if phase == 'pilot' else 42+replicate)
                record = dict(phase=phase, method=method, replicate=replicate,
                              profile=profile, training_seed=seed)
                record['id'] = digest(record)[:24]
                records.append(record)
    return records


def select(config, records):
    choices = {'Linear-VAR': profiles(config, 'Linear-VAR')[0]}
    for method in METHODS[:2]:
        ranked = []
        for profile in profiles(config, method):
            rows = [r for r in records if r['method'] == method and r['profile'] == profile]
            if {r['replicate'] for r in rows} != set(config['pilot_seeds']):
                raise ValueError(f'Incomplete independent pilot fits: {method}, {profile}')
            score = float(np.mean([r[config['selection_metric']] for r in rows]))
            if not np.isfinite(score):
                raise ValueError('Nonfinite pilot selection score.')
            ranked.append((-score, np.mean([r['edges'] for r in rows]), profile.get('hidden', 0),
                           digest(profile), profile))
        choices[method] = sorted(ranked, key=lambda r:r[:-1])[0][-1]
    return choices


def reference_trgc(forward, reverse, quantiles=20):
    """Author TRGC, including total-edge guards and first-maximum tie rule."""
    p = len(forward)
    mask = ~np.eye(p, dtype=bool)
    backward = reverse.T
    agreements, graphs = [], []
    def balanced(a, b):
        # sklearn balanced_accuracy_score ignores classes absent from y_true.
        return np.mean([np.mean(b[a == cls] == cls) for cls in (False, True) if (a == cls).any()])
    for alpha in np.linspace(0, 1, quantiles):
        a = forward >= np.quantile(forward, alpha)
        b = backward >= np.quantile(backward, alpha)
        score = .5*(balanced(a[mask], b[mask])+balanced(b[mask], a[mask]))
        if a.sum() <= p or b.sum() <= p or a.all() or b.all():
            score = 0.
        graphs.append(a)
        agreements.append(float(score))
    best = int(np.argmax(agreements))
    return graphs[best].astype(np.int8), np.asarray(agreements), best


class JobRun:
    """Use the established fit cache inside one independently scheduled job."""
    cached = Run.cached
    log = Run.log

    def __init__(self, folder, device, config, retry):
        self.path = Path(folder)
        self.path.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.config = dict(config, retry_errors=retry, run_experiments=True)


def fit_reference_gvar(run, case, profile, seed, reverse=False):
    key = dict(method='GVAR', profile=profile, seed=seed, reverse=reverse, dataset=case['id'])
    def compute(ident):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        x, y = lagged(case['train'][::-1].copy() if reverse else case['train'], 1)
        device = torch.device(run.device)
        model = SENNGC(20, 1, profile['hidden'], profile['layers'], device).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=profile['lr'], betas=(.9, .999))
        history = []
        for epoch in range(1, profile['epochs']+1):
            run_epoch(epoch, model, optimizer, x, y, np.arange(1, len(x)+1), torch.nn.MSELoss(),
                      profile['lam'], profile['smooth'], profile['batch'], device, verbose=False)
            if not all(torch.isfinite(v).all() for v in model.parameters()):
                raise FloatingPointError(f'GVAR nonfinite: epoch={epoch}')
            if epoch % run.config['gvar_check_every'] == 0 or epoch == profile['epochs']:
                with torch.no_grad():
                    coefficients, loss, mse, penalty, smooth = run_epoch(
                        epoch, model, optimizer, x, y, np.arange(1, len(x)+1), torch.nn.MSELoss(),
                        profile['lam'], profile['smooth'], profile['batch'], device,
                        verbose=False, train=False)
                row = dict(epoch=epoch, loss=float(loss), mse=float(mse),
                           penalty=float(penalty), smooth=float(smooth))
                history.append(row)
                write_npz(run.path/'checkpoints'/ident/f'{epoch:06d}.npz', **state_arrays(model))
                run.log(f'GVAR checkpoint {ident} epoch={epoch} mse={mse:g}')
        # CUDA median with indices is unavailable in strict deterministic mode.
        # CPU retains the author's lower-median convention, including even sample counts.
        score = coefficients.cpu().abs().median(dim=0).values.max(dim=0).values.numpy()
        coefficient = coefficients.cpu().numpy()
        predicted = np.einsum('bkij,bkj->bi', coefficient, x)
        write_csv(run.path/'tables'/f'{ident}_history.csv', history)
        return dict(coefficients=coefficient, predictions=predicted, strength=score,
                    history=np.array([list(row.values()) for row in history]),
                    history_fields=np.array(list(history[0])), **state_arrays(model))
    return run.cached(key, compute)


def execute_task(folder, data_folder, config, task, device, retry=False):
    folder = Path(folder)
    run = JobRun(folder, 'cpu' if task['method'] == 'Linear-VAR' else device, config, retry)
    case = read_npz(Path(data_folder)/f"{task['phase']}_{task['replicate']}.npz")
    case['id'] = f"{task['phase']}_{task['replicate']}"
    case['x_eval'], case['y_eval'] = lagged(case['train'], 1)
    method, profile, seed = task['method'], task['profile'], task['training_seed']
    if method == 'GSE-VAR':
        arrays = fit_gse(run, case, method, profile, seed, score=False)
        graph = arrays['gate'].any(0).astype(np.int8)
        score = arrays['gate_probabilities'].max(0)
        scores = graph_metrics(case['truth'], graph, score)
    elif method == 'GVAR':
        forward = fit_reference_gvar(run, case, profile, seed)
        reverse = fit_reference_gvar(run, case, profile, seed, reverse=True)
        graph, agreement, selected = reference_trgc(forward['strength'], reverse['strength'], config['gvar_quantiles'])
        arrays = dict(forward, reverse_strength=reverse['strength'], trgc_agreement=agreement,
                      trgc_quantile=np.array(np.linspace(0, 1, config['gvar_quantiles'])[selected]),
                      runtime_seconds=forward['runtime_seconds']+reverse['runtime_seconds'])
        scores = graph_metrics(case['truth'], graph, forward['strength'])
    else:
        def compute(_):
            model = LinVAR(case['train'], K=1)
            pvalues, selected, signed = model.infer_causal_structure(adjust=True, signed=True)
            coefficient = model.model_results.coefs
            return dict(predictions=np.asarray(model.model_results.fittedvalues),
                        coefficients=np.broadcast_to(coefficient, (len(case['y_eval']), *coefficient.shape)).copy(),
                        pvalues=pvalues, graph=selected.astype(np.int8), signed=signed,
                        beta=model.model_results.params, intercept=model.model_results.intercept)
        arrays = run.cached(dict(method=method, dataset=case['id'], profile=profile), compute)
        graph = arrays['graph']
        scores = graph_metrics(case['truth'], graph, -arrays['pvalues'])
    signed_metrics, signed = sign_metrics(case['truth_signed'], arrays, graph)
    scores.update(signed_metrics, accuracy=(scores['tp']+scores['tn'])/(20*19),
                  training_mse=float(np.mean((arrays['predictions']-case['y_eval'])**2)),
                  runtime_seconds=float(arrays['runtime_seconds']))
    # Upstream calls average precision AUPRC; preserve both definitions explicitly.
    scores['auprc_trapezoid'] = scores['auprc']
    scores['auprc'] = scores['average_precision']
    if not all(np.isfinite(v) for v in scores.values()):
        raise FloatingPointError('Nonfinite evaluation metric.')
    write_npz(folder/'evaluation.npz', **dict(arrays, graph=graph, signed=signed,
                                            truth=case['truth'], truth_signed=case['truth_signed']))
    return dict(task, **scores, status='ok', device=run.device)
