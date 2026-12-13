"""Frozen Favorita inputs, using the original VAR experiment's exact dates."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from gse_var import ExogenousFeature, ExogenousLayout, VARXLaggedDataset
from experiments.shared import read_npz, write_json, write_npz


def build_inputs(panel, promotion, config, provenance):
    import pandas as pd
    from experiments.favorita.data import make_cases

    _, original, processing = make_cases(panel, config)
    dates = pd.DatetimeIndex(panel['dates'])
    promotion = np.asarray(promotion, dtype=float)
    if promotion.shape != panel['raw'].shape:
        raise ValueError('Promotion and sales panels must have identical shapes.')
    observed = processing['known']
    if not np.isfinite(promotion[observed]).all() or (promotion[observed] < 0).any():
        raise ValueError('Every observed sales day needs nonnegative finite promotion counts.')
    train = processing['train'] & observed
    logged = np.log1p(promotion)
    mean, scale = logged[train].mean(0), logged[train].std(0)
    # Constant training features stay defined; the same transform is used later.
    scale = np.where(scale < 1e-8, 1., scale)
    standardized = (logged - mean) / scale
    payday = ((dates.day == 15) | dates.is_month_end).astype(float)
    sources = [f'promotion:{name}' for name in panel['names']] + ['payday']
    features = [ExogenousFeature(source, lag, known_ahead=True)
                for source in sources[:-1] for lag in config['promotion_lags']]
    features += [ExogenousFeature('payday', lag, known_ahead=True)
                 for lag in config['payday_lags']]
    layout = ExogenousLayout(tuple(features))
    source_values = np.column_stack([standardized, payday])
    source_index = {source: i for i, source in enumerate(sources)}
    k = config['order']
    valid = np.array([t for t in range(k, len(dates)) if observed[t-k:t+1].all()])
    train_ids = valid[processing['train'][valid]]
    assert len(train_ids) == processing['training_samples']
    arrays = dict(names=panel['names'], labels=panel['labels'],
                  promotion_mean=mean, promotion_scale=scale,
                  weekday_mean=processing['weekday_mean'], sales_scale=processing['scale'])
    for name, ids in [('train', train_ids), ('validation', original['validation']['indices']),
                      ('test', original['test']['indices'])]:
        if any(np.any(ids-f.lag < 0) or np.any(ids-f.lag >= len(dates)) for f in features):
            raise ValueError('External lag/lead is outside the available calendar; keep the specified evaluation dates.')
        external = np.stack([[source_values[t-f.lag, source_index[f.source]]
                              for f in features] for t in ids]).astype(np.float32)[:, None, :]
        endogenous = np.stack([processing['z'][t-k:t] for t in ids])
        if not np.isfinite(external).all():
            raise ValueError(f'Nonfinite external inputs in {name}; do not change evaluation dates.')
        if name != 'train':
            np.testing.assert_array_equal(endogenous, original[name]['x'])
        arrays.update({f'{name}__y': processing['z'][ids],
                       f'{name}__endog': endogenous, f'{name}__exog': external,
                       f'{name}__indices': ids, f'{name}__dates': panel['dates'][ids],
                       f'{name}__raw': panel['raw'][ids]})
    metadata = dict(schema=1, data=provenance, config={key: config[key] for key in DATA_KEYS},
                    features=[asdict(f) for f in features],
                    information='one-day-ahead; target-day promotion plan and calendar known',
                    transform='sales: training weekday log means/residual SD; promotion: training log1p mean/SD',
                    counts={name: len(arrays[f'{name}__y']) for name in ('train', 'validation', 'test')})
    arrays['metadata'] = np.array(json.dumps(metadata, ensure_ascii=False, sort_keys=True))
    return arrays


DATA_KEYS = ('start', 'train_end', 'validation_end', 'end', 'min_nonzero_fraction',
             'order', 'promotion_lags', 'payday_lags')


def prepare(project, config, destination=None):
    from experiments.favorita.data import prepare_data, _read_source

    project = Path(project)
    destination = Path(destination or project/'data/favorita_varx/inputs.npz')
    if destination.exists():
        load(destination, config)
        return destination
    panel, manifest, _ = prepare_data(project, config)
    store = manifest['store']['store_nbr']
    chunks, _, hashes = _read_source(project/'data/favorita/raw')
    pieces = []
    for chunk in chunks:
        if 'onpromotion' not in chunk:
            raise ValueError('train.csv needs the onpromotion column.')
        take = ((chunk.store_nbr == store) & chunk.family.isin(panel['names']) &
                chunk.date.between(config['start'], config['end']))
        pieces.append(chunk.loc[take, ['date', 'family', 'onpromotion']])
    import pandas as pd
    frame = pd.concat(pieces, ignore_index=True)
    if frame.duplicated(['date', 'family']).any():
        raise ValueError('Duplicate promotion records.')
    promotion = frame.pivot(index='date', columns='family', values='onpromotion').reindex(
        index=panel['dates'], columns=panel['names']).to_numpy()
    arrays = build_inputs(panel, promotion, config, dict(sales=manifest, promotion_files=hashes))
    write_npz(destination, **arrays)
    write_json(destination.with_suffix('.json'), json.loads(str(arrays['metadata'])))
    return destination


def load(path, config):
    arrays = read_npz(path)
    metadata = json.loads(str(arrays['metadata']))
    if metadata['config'] != {key: config[key] for key in DATA_KEYS}:
        raise ValueError('Frozen input configuration differs; use a separate input file.')
    layout = ExogenousLayout(tuple(ExogenousFeature(**f) for f in metadata['features']))
    p, k = len(arrays['names']), config['order']
    for name in ('train', 'validation', 'test'):
        n = len(arrays[f'{name}__y'])
        expected = {'y': (n, p), 'endog': (n, k, p), 'exog': (n, 1, len(layout.features))}
        for field, shape in expected.items():
            values = arrays[f'{name}__{field}']
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f'Invalid frozen {name}/{field} inputs.')
        if len(arrays[f'{name}__dates']) != n or not n:
            raise ValueError('Empty/misaligned dates.')
    if not (arrays['train__dates'][-1] < arrays['validation__dates'][0] and
            arrays['validation__dates'][-1] < arrays['test__dates'][0]):
        raise ValueError('Training, validation and test dates must be disjoint and ordered.')
    return arrays, metadata, layout


def dataset(arrays, name, layout):
    ids = arrays[f'{name}__indices']
    blocks = np.cumsum(np.r_[0, np.diff(ids) != 1])
    return VARXLaggedDataset(arrays[f'{name}__endog'], arrays[f'{name}__exog'],
                            arrays[f'{name}__y'], ids, blocks, layout.lags, layout)
