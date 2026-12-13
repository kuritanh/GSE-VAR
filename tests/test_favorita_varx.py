"""Matched VARX data, sparse baseline, restart and remote protocol contracts."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.favorita_varx import data, linear, protocol
from experiments.favorita_varx.run import assignments, configuration, launch
from experiments.shared import read_npz, write_npz


def fixture_inputs():
    config = configuration('smoke')
    config.update(start='2016-01-01', train_end='2016-02-29', validation_end='2016-03-31',
                  end='2016-04-30', order=2, hidden=2, epochs=4, check_every=1,
                  early_check_every=1, disarm_budgets=[2], linear_groups=[.001])
    dates = np.arange(np.datetime64(config['start']), np.datetime64('2016-05-01')).astype(str)
    rng = np.random.default_rng(71)
    sales = rng.uniform(1, 40, (len(dates), 2))
    sales[20] = np.nan
    panel = dict(dates=dates, raw=sales, names=np.array(['a', 'b']), labels=np.array(['A', 'B']))
    promotion = rng.integers(0, 15, sales.shape).astype(float)
    arrays = data.build_inputs(panel, promotion, config, {'fixture': True})
    return config, panel, promotion, arrays


def test_original_search_sizes_and_gpu_partitions():
    config = configuration()
    assert len(protocol.candidates(config, 'GSE-VARX')) == 30
    assert len(protocol.candidates(config, 'Linear-VARX')) == 10
    assert config['payday_lags'] == [0, 1, 2]
    jobs = assignments(['cuda:0', 'cuda:2'], config, protocol.METHODS)
    assert jobs[-1] == ('Linear-VARX', 'cpu', list(range(10)))
    neural = [i for method, _, ids in jobs if method == 'GSE-VARX' for i in ids]
    assert sorted(neural) == list(range(30)) and len(set(neural)) == 30
    assert {device for method, device, _ in jobs if method == 'GSE-VARX'} == {'cuda:0', 'cuda:2'}
    assert 'cMLP' not in protocol.METHODS


def test_external_alignment_and_training_only_transforms():
    config, panel, promotion, arrays = fixture_inputs()
    metadata = json.loads(str(arrays['metadata']))
    features = metadata['features']
    assert len(features) == 7
    lookup = {source: j for j, source in enumerate(['promotion:a', 'promotion:b', 'payday'])}
    dates = pd.DatetimeIndex(panel['dates'])
    flag = ((dates.day == 15) | dates.is_month_end).astype(float)
    values = np.column_stack([(np.log1p(promotion)-arrays['promotion_mean'])/arrays['promotion_scale'], flag])
    for name in ('train', 'validation', 'test'):
        for sample, t in enumerate(arrays[f'{name}__indices']):
            expected = [values[t-f['lag'], lookup[f['source']]] for f in features]
            np.testing.assert_allclose(arrays[f'{name}__exog'][sample, 0], expected, rtol=1e-6)
            assert np.isfinite(panel['raw'][t-config['order']:t+1]).all()
    future = panel['dates'] > config['train_end']
    changed = dict(panel, raw=panel['raw'].copy())
    changed['raw'][future] *= 100
    changed_promotion = promotion.copy()
    changed_promotion[future] += 1000
    other = data.build_inputs(changed, changed_promotion, config, {})
    for key in ('weekday_mean', 'sales_scale', 'promotion_mean', 'promotion_scale',
                'train__endog', 'train__exog', 'train__y'):
        np.testing.assert_array_equal(arrays[key], other[key])


def test_linear_unpenalized_fit_matches_least_squares_and_strong_penalty_removes_inputs(tmp_path):
    config, _, _, arrays = fixture_inputs()
    path = tmp_path/'inputs.npz'
    write_npz(path, **arrays)
    _, _, layout = data.load(path, config)
    rng = np.random.default_rng(12)
    y, x = rng.normal(size=(100, 2, 2)), rng.normal(size=(100, 1, 7))
    design = np.column_stack([y.reshape(100, -1), x[:, 0]])
    target = design@rng.normal(size=(11, 2)) + np.array([2., -3.])
    fitted = linear.fit(y, x, target, layout, 0., 0., tolerance=1e-9)
    np.testing.assert_allclose(linear.evaluate(fitted, y, x)['predictions'], target, atol=1e-7)
    shrunk = linear.fit(y, x, target, layout, 100., 0.)
    assert np.count_nonzero(shrunk['beta']) == 0
    np.testing.assert_allclose(shrunk['intercept'], target.mean(0))
    groups = linear.groups(2, 2, layout)
    assert sorted(np.concatenate(groups).tolist()) == list(range(11))


def test_neural_resume_restores_adam_masks_and_random_state(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    config, _, _, arrays = fixture_inputs()
    path = tmp_path/'inputs.npz'
    write_npz(path, **arrays)
    _, _, layout = data.load(path, config)
    profile = protocol.candidates(config, 'GSE-VARX')[0]
    complete, interrupted = tmp_path/'complete', tmp_path/'interrupted'
    complete.mkdir(); interrupted.mkdir()
    expected = protocol.fit_neural(complete, arrays, layout, config, profile, 'cpu')
    original_epoch, calls = protocol._epoch, [0]

    def stop(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError('simulated interruption')
        return original_epoch(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(protocol, '_epoch', stop)
        with pytest.raises(RuntimeError, match='simulated'):
            protocol.fit_neural(interrupted, arrays, layout, config, profile, 'cpu')
    assert int(read_npz(interrupted/'checkpoint.npz')['epoch']) == 2
    actual = protocol.fit_neural(interrupted, arrays, layout, config, profile, 'cpu')
    assert actual == expected
    a, b = read_npz(complete/'checkpoint.npz'), read_npz(interrupted/'checkpoint.npz')
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_complete_comparison_uses_cached_candidates_without_refitting(tmp_path, monkeypatch):
    config, _, _, arrays = fixture_inputs()
    path = tmp_path/'inputs.npz'
    write_npz(path, **arrays)
    # Worker subprocesses must use this study's recorded settings, not defaults.
    study = launch(tmp_path, path, config, ['cpu'])
    completed = json.loads((study/'completed.json').read_text())
    assert completed['total_fits'] == 2 and not completed['refit']
    assert (study/'comparison_metrics.csv').exists()
    for method in protocol.METHODS:
        selection = json.loads((study/method/'selection.json').read_text())
        assert not selection['test_used_for_selection'] and not selection['refit']
        result = read_npz(study/method/'evaluation.npz')
        assert result['predictions'].shape == arrays['test__y'].shape == (30, 2)
        assert result['exogenous_gate'].shape == (1, 2, 7)
        assert result['exogenous_jacobian'].shape == (30, 1, 2, 7)
        assert result['endogenous_graph'].shape == (2, 2)
        assert result['exogenous_graph'].shape == (2, 3)
    def forbidden(*args, **kwargs):
        raise AssertionError('Completed candidate must not be refitted.')
    monkeypatch.setattr(protocol, 'fit_neural', forbidden)
    monkeypatch.setattr(linear, 'fit', forbidden)
    for method in protocol.METHODS:
        protocol.run_method(study, path, config, method, 'cpu')


def test_selection_uses_validation_only():
    rows = [dict(candidate=0, validation_mse=.2, best_epoch=100, test_mse=100),
            dict(candidate=1, validation_mse=.3, best_epoch=1, test_mse=0)]
    assert protocol.select(rows)['candidate'] == 0
