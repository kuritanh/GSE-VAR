"""Candidate fitting, exact optimizer resume, and held-out evaluation."""
import itertools
import json
import time

import numpy as np
import torch

from gse_var import GSEVARX, GSEVARXTrainingConfig
from gse_var.training import _make_optimizer
from gse_var.varx import _epoch, _to_torch_varx_dataset, _validate_varx_config
from experiments.shared import read_npz, write_csv, write_json, write_npz
from .data import dataset, load
from . import linear

METHODS = ('GSE-VARX', 'Linear-VARX')


def candidates(config, method):
    if method == 'Linear-VARX':
        return [dict(group=value, l1=config['linear_l1']) for value in config['linear_groups']]
    if method != 'GSE-VARX':
        raise ValueError(method)
    return [dict(scale=value, **rates) for rates, value in itertools.product(
        config['learning_rates'], config['disarm_budgets'])]


def check_epoch(epoch, config):
    return (epoch == 1 or epoch == config['epochs'] or epoch % config['check_every'] == 0 or
            (epoch <= config['early_check_until'] and epoch % config['early_check_every'] == 0))


def make_model(config, arrays, layout, profile, device):
    p = len(arrays['names'])
    cfg = GSEVARXTrainingConfig(
        order=config['order'], hidden_layer_size=config['hidden'], num_hidden_layers=config['layers'],
        max_epochs=config['epochs'], batch_size=len(arrays['train__y']),
        learning_rate=profile['lr'], gate_learning_rate=profile['gate_lr'],
        # Preserve the original endogenous scale; every external route has the same cost.
        lambda_l0=profile['scale']/(config['order']*p*p),
        lambda_smooth=config['smooth'], coefficient_weight_decay=config['decay'],
        gate_probability_init=config['probability_init'], seed=config['seed'],
        shuffle=False, verbose=0, device=device,
    )
    _validate_varx_config(cfg)
    model = GSEVARX(p, len(layout.features), cfg.order, 0, True, cfg.hidden_layer_size,
                    num_hidden_layers=cfg.num_hidden_layers,
                    gate_probability_init=cfg.gate_probability_init, exogenous_layout=layout).to(device)
    return model, cfg


def state_arrays(model, prefix):
    return {prefix+key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}


def restore(model, arrays, prefix, device):
    model.load_state_dict({key[len(prefix):]: torch.as_tensor(value, device=device)
                           for key, value in arrays.items() if key.startswith(prefix)}, strict=True)


def optimizer_arrays(optimizer):
    state = optimizer.state_dict()
    arrays, saved_state = {}, {}
    for ident, fields in state['state'].items():
        saved_state[str(ident)] = {}
        for name, value in fields.items():
            if torch.is_tensor(value):
                key = f'optimizer__{ident}__{name}'
                arrays[key] = value.detach().cpu().numpy()
                saved_state[str(ident)][name] = {'array': key}
            else:
                saved_state[str(ident)][name] = value
    arrays['optimizer_metadata'] = np.array(json.dumps(dict(state=saved_state, param_groups=state['param_groups'])))
    return arrays


def restore_optimizer(optimizer, arrays):
    saved = json.loads(str(arrays['optimizer_metadata']))
    state = {int(ident): {name: torch.as_tensor(arrays[value['array']])
                         if isinstance(value, dict) and 'array' in value else value
                         for name, value in fields.items()}
             for ident, fields in saved['state'].items()}
    optimizer.load_state_dict(dict(state=state, param_groups=saved['param_groups']))


def fit_neural(folder, arrays, layout, config, profile, device):
    torch.manual_seed(config['seed'])
    model, cfg = make_model(config, arrays, layout, profile, device)
    optimizer = _make_optimizer(cfg, model)
    generator = torch.Generator(device=device).manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed'])
    training = _to_torch_varx_dataset(dataset(arrays, 'train', layout), torch.device(device))
    vx = torch.as_tensor(arrays['validation__endog'], device=device)
    ve = torch.as_tensor(arrays['validation__exog'], device=device)
    vy = torch.as_tensor(arrays['validation__y'], device=device)
    resume_identity = dict(torch=str(torch.__version__), device_type=torch.device(device).type,
                           config=config, profile=profile)
    path = folder/'checkpoint.npz'
    start, best_epoch, best_mse, best_state, history = 0, 0, float('inf'), {}, []
    if path.exists():
        saved = read_npz(path)
        if json.loads(str(saved['resume_identity'])) != resume_identity:
            raise ValueError(f'Checkpoint environment/config differs: {path}. Use a new output directory.')
        restore(model, saved, 'last__', device)
        restore_optimizer(optimizer, saved)
        generator.set_state(torch.as_tensor(saved['generator_state'], dtype=torch.uint8))
        start, best_epoch, best_mse = int(saved['epoch']), int(saved['best_epoch']), float(saved['best_mse'])
        best_state = {key: value for key, value in saved.items() if key.startswith('best__')}
        history = json.loads(str(saved['history']))
        print(f'RESUME {folder.name}: epoch={start}', flush=True)
    for epoch in range(start+1, config['epochs']+1):
        metrics = _epoch(model, training, cfg, optimizer, rng, generator)
        if not check_epoch(epoch, config):
            continue
        model.eval()
        with torch.no_grad():
            value = float((model(vx, ve)[0]-vy).square().mean().cpu())
        if not np.isfinite(value) or not all(np.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f'Nonfinite loss at epoch {epoch}: {folder}')
        history.append(dict(epoch=epoch, validation_mse=value, training_mse=metrics['mse'], loss=metrics['loss']))
        if value < best_mse:
            best_epoch, best_mse, best_state = epoch, value, state_arrays(model, 'best__')
        write_npz(path, **state_arrays(model, 'last__'), **best_state, **optimizer_arrays(optimizer),
                  epoch=np.array(epoch), best_epoch=np.array(best_epoch), best_mse=np.array(best_mse),
                  generator_state=generator.get_state().cpu().numpy(),
                  resume_identity=np.array(json.dumps(resume_identity, sort_keys=True)),
                  history=np.array(json.dumps(history)))
        write_csv(folder/'history.csv', history)
        print(f'{folder.parent.name}/{folder.name} epoch={epoch} val_mse={value:.7g} best={best_epoch}', flush=True)
    return dict(validation_mse=best_mse, best_epoch=best_epoch)


def fit_candidate(folder, arrays, layout, config, method, number, profile, device):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'fit.json'
    identity = dict(method=method, candidate=number, profile=profile)
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        if any(saved[key] != value for key, value in identity.items()):
            raise ValueError(f'Cached candidate identity differs: {path}')
        weights = folder/('checkpoint.npz' if method == 'GSE-VARX' else 'linear.npz')
        from experiments.favorita.data import fingerprint
        if saved['weights_sha256'] != fingerprint(weights):
            raise ValueError(f'Cached candidate checksum differs: {weights}')
        print(f'CACHED {method}/{number:02}', flush=True)
        return saved
    started = time.perf_counter()
    if method == 'GSE-VARX':
        result = fit_neural(folder, arrays, layout, config, profile, device)
        weights = folder/'checkpoint.npz'
    else:
        fitted = linear.fit(arrays['train__endog'], arrays['train__exog'], arrays['train__y'], layout,
                            **profile, tolerance=config['linear_tolerance'],
                            max_iterations=config['linear_max_iterations'])
        predicted = linear.evaluate(fitted, arrays['validation__endog'], arrays['validation__exog'])['predictions']
        result = dict(validation_mse=float(np.mean((predicted-arrays['validation__y'])**2)), best_epoch=0,
                      iterations=int(fitted['iterations']), residual=float(fitted['residual']))
        weights = folder/'linear.npz'
        write_npz(weights, **fitted)
    if not np.isfinite(result['validation_mse']):
        raise FloatingPointError('Nonfinite validation MSE.')
    from experiments.favorita.data import fingerprint
    record = dict(**identity, **result, runtime_seconds=time.perf_counter()-started,
                  weights_sha256=fingerprint(weights), device=device)
    write_json(path, record)
    return record


def select(rows):
    if not rows or any(not np.isfinite(row['validation_mse']) for row in rows):
        raise ValueError('Finite validation candidate results are required.')
    return min(rows, key=lambda row: (row['validation_mse'], row['best_epoch'], row['candidate']))


def evaluate_selected(study, arrays, metadata, layout, config, method, chosen, device):
    folder = study/method/f'{chosen["candidate"]:02}'
    if method == 'GSE-VARX':
        model, _ = make_model(config, arrays, layout, chosen['profile'], device)
        restore(model, read_npz(folder/'checkpoint.npz'), 'best__', device)
        model.eval()
        vx, ve = (torch.as_tensor(arrays[f'validation__{field}'], device=device) for field in ('endog', 'exog'))
        with torch.no_grad():
            validation_mse = float(np.mean((model(vx, ve)[0].cpu().numpy()-arrays['validation__y'])**2))
        y, x = (torch.as_tensor(arrays[f'test__{field}'], device=device) for field in ('endog', 'exog'))
        pred, yc, xc, yj, xj, _, _ = model.forward_with_jacobians(y, x)
        result = dict(predictions=pred.detach().cpu().numpy(),
                      endogenous_coefficients=yc.detach().cpu().numpy(),
                      exogenous_coefficients=xc.detach().cpu().numpy(),
                      endogenous_jacobian=yj.detach().cpu().numpy(),
                      exogenous_jacobian=xj.detach().cpu().numpy(),
                      endogenous_gate=model.endogenous_gate.cpu().numpy(),
                      exogenous_gate=model.exogenous_gate.cpu().numpy(), **state_arrays(model, 'state__'))
    else:
        fitted = read_npz(folder/'linear.npz')
        vp = linear.evaluate(fitted, arrays['validation__endog'], arrays['validation__exog'])['predictions']
        validation_mse = float(np.mean((vp-arrays['validation__y'])**2))
        result = linear.evaluate(fitted, arrays['test__endog'], arrays['test__exog'])
        result.update(endogenous_jacobian=result['endogenous_coefficients'].copy(),
                      exogenous_jacobian=result['exogenous_coefficients'].copy(), **fitted)
    if not np.isclose(validation_mse, chosen['validation_mse'], rtol=1e-6, atol=1e-8):
        raise RuntimeError('Selected weights do not reproduce validation MSE.')
    result.update(observed=arrays['test__y'], dates=arrays['test__dates'], names=arrays['names'],
                  labels=arrays['labels'], selected_epoch=np.array(chosen['best_epoch']),
                  endogenous_lags=np.arange(config['order'], 0, -1),
                  external_features=np.array(json.dumps(metadata['features'], ensure_ascii=False)))
    import pandas as pd
    weekday = pd.DatetimeIndex(result['dates']).day_of_week.to_numpy()
    with np.errstate(over='raise', invalid='raise'):
        result['raw_predictions'] = np.maximum(np.expm1(result['predictions']*arrays['sales_scale']+
                                                       arrays['weekday_mean'][weekday]), 0.)
    result['raw_observed'] = arrays['test__raw']
    for key, value in result.items():
        if np.asarray(value).dtype.kind in 'fc' and not np.isfinite(value).all():
            raise FloatingPointError(f'Nonfinite evaluation output: {key}')
    out = study/method
    eg, xg = result['endogenous_gate'] != 0, result['exogenous_gate'][0] != 0
    graph = eg.any(0)
    external_graph = np.stack([xg[:, group].any(-1) for group in layout.groups], axis=-1)
    result.update(endogenous_graph=graph.astype(np.int8), exogenous_graph=external_graph.astype(np.int8),
                  exogenous_sources=np.array(layout.sources))
    write_npz(out/'evaluation.npz', **result)
    offdiag = ~np.eye(len(graph), dtype=bool)
    mse = np.mean((result['predictions']-result['observed'])**2, axis=0)
    metrics = dict(method=method, seed=config['seed'], validation_mse=validation_mse,
                   test_mse=float(mse.mean()), standardized_rmse=float(np.sqrt(mse.mean())),
                   raw_rmse=float(np.sqrt(np.mean((result['raw_predictions']-result['raw_observed'])**2))),
                   endogenous_nonself_edges=int(graph[offdiag].sum()),
                   external_source_edges=int(external_graph.sum()),
                   endogenous_lag_routes=int(eg.sum()), external_lag_routes=int(xg.sum()),
                   selected_epoch=chosen['best_epoch'], test_points=len(result['dates']))
    write_csv(out/'target_metrics.csv', [dict(target=str(name), test_mse=float(value))
                                        for name, value in zip(arrays['names'], mse)])
    routes = [dict(branch='endogenous', target=str(arrays['names'][i]), source=str(arrays['names'][j]),
                   lag=int(config['order']-k), selected=int(eg[k, i, j]))
              for k in range(config['order']) for i in range(len(graph)) for j in range(len(graph))]
    routes += [dict(branch='exogenous', target=str(arrays['names'][i]), source=f.source,
                    lag=f.lag, selected=int(xg[i, j])) for i in range(len(graph))
               for j, f in enumerate(layout.features)]
    write_csv(out/'lag_routes.csv', routes)
    write_json(out/'selection.json', dict(chosen, criterion='minimum validation MSE',
                                         test_used_for_selection=False, refit=False))
    write_json(out/'metrics.json', metrics)
    return metrics


def run_method(study, data_path, config, method, device, candidate_ids=None):
    arrays, metadata, layout = load(data_path, config)
    rows = []
    for number, profile in enumerate(candidates(config, method)):
        if candidate_ids is not None and number not in candidate_ids:
            continue
        rows.append(fit_candidate(study/method/f'{number:02}', arrays, layout, config,
                                  method, number, profile, device))
    return rows


def finish_method(study, data_path, config, method, device):
    arrays, metadata, layout = load(data_path, config)
    rows = []
    for number, profile in enumerate(candidates(config, method)):
        folder = study/method/f'{number:02}'
        if not (folder/'fit.json').exists():
            raise RuntimeError(f'Incomplete validation search: {folder}')
        rows.append(fit_candidate(folder, arrays, layout, config, method, number, profile, device))
    write_csv(study/method/'validation_candidates.csv', rows)
    chosen = select(rows)
    return evaluate_selected(study, arrays, metadata, layout, config, method, chosen, device)
