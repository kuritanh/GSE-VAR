"""Fixed-setting seed evaluation, graph counting, and remote input contracts."""

import json

import numpy as np
import pytest

from experiments.favorita import seeds
from experiments.favorita.data import make_cases, save_json, save_npz, fingerprint


def fixture_inputs(tmp_path):
    dates = np.arange(np.datetime64('2016-01-01'), np.datetime64('2016-06-01')).astype(str)
    rng = np.random.default_rng(61)
    raw = rng.uniform(1, 20, (len(dates), 2))
    raw[20] = np.nan
    panel = dict(raw=raw, dates=dates, names=np.array(['a', 'b']), labels=np.array(['A', 'B']))
    options = dict(order=7, train_end='2016-03-31', validation_end='2016-04-30', end='2016-05-31')
    segments, cases, processing = make_cases(panel, options)
    support = np.ones((7, 2, 2), np.int8)
    data = dict(**panel, **processing, validation_indices=cases['validation']['indices'],
                test_indices=cases['test']['indices'], linear__gate=support,
                linear__predictions=np.zeros_like(cases['test']['y']),
                linear__observed=cases['test']['y'], linear__dates=cases['test']['dates'])
    path = tmp_path / 'inputs.npz'
    save_npz(path, **data)
    save_json(path.with_suffix('.json'), dict(order=7, input_sha256=fingerprint(path)))
    return path, data, segments, cases


def test_fixed_settings_have_exactly_ten_fits_and_exclude_tuning_seed():
    config = seeds.configuration()
    assert seeds.tasks(config) == [(method, seed) for method in seeds.METHODS for seed in range(43, 48)]
    assert config['GSE-VAR']['epochs'] == 3000
    assert config['cMLP']['epochs'] == 10000
    assert config['checkpoint_selection'] == 'minimum_validation_mse'
    assert config['GSE-VAR']['budget'] == 2
    assert config['cMLP']['lambda_ngc'] == .1
    assert config['cMLP']['regularizer'] == 'hierarchical_group_lasso'
    assert config['GSE-VAR']['hidden'] == 8 and config['cMLP']['hidden'] == 100
    assert 42 not in config['seeds']


def test_edges_collapse_lags_and_exclude_self_edges():
    gate = np.zeros((3, 2, 2))
    gate[:, 0, 0] = 1
    gate[:2, 1, 0] = 1
    assert seeds.edge_counts(gate) == dict(nonself_edges=1, nonself_lag_routes=2, total_lag_routes=5)


def test_frozen_input_checksum_and_reference_alignment(tmp_path):
    path, _, _, _ = fixture_inputs(tmp_path)
    arrays, _, _, _ = seeds.load_inputs(path, seeds.configuration())
    arrays['linear__dates'] = arrays['linear__dates'][::-1]
    save_npz(path, **arrays)
    with pytest.raises(ValueError, match='checksum'):
        seeds.load_inputs(path, seeds.configuration())
    save_json(path.with_suffix('.json'), dict(order=7, input_sha256=fingerprint(path)))
    with pytest.raises(AssertionError):
        seeds.load_inputs(path, seeds.configuration())


def test_each_model_trains_to_cap_and_saves_validation_best(tmp_path, monkeypatch):
    path, arrays, segments, cases = fixture_inputs(tmp_path)
    config = seeds.configuration('smoke')
    rows = []
    for method in seeds.METHODS:
        for seed in config['seeds']:
            rows.append(seeds.evaluate_one(tmp_path, method, seed, arrays, segments, cases, config, 'cpu'))
    assert len(rows) == 4 and all(row['epochs'] == 2 for row in rows)
    assert all(1 <= row['selected_epoch'] <= 2 and np.isfinite(row['validation_mse']) for row in rows)
    for row in rows:
        folder = tmp_path / 'jobs' / row['method'] / f'seed_{row["seed"]}'
        saved = np.load(folder / 'evaluation.npz')
        best = np.load(folder / 'best_model.npz')
        assert int(saved['selected_epoch']) == row['selected_epoch']
        for key in best.files:
            if key.startswith('state__'):
                np.testing.assert_array_equal(saved[key], best[key])
        assert np.mean((saved['validation_predictions'] - saved['validation_observed'])**2) == pytest.approx(row['validation_mse'])
    assert all(np.isfinite(row['test_mse']) for row in rows)

    def no_more_training(*args, **kwargs):
        raise AssertionError('A completed seed must not be fitted again.')
    monkeypatch.setattr(seeds, 'fit_one', no_more_training)
    assert seeds.evaluate_one(tmp_path, 'GSE-VAR', 43, arrays, segments, cases, config, 'cpu') == rows[0]
    summary = seeds.summarize(tmp_path, arrays, cases, config)
    assert summary[-1]['result_type'] == 'frozen_publication_reference'
    assert summary[-1]['n_seeds'] == 1 and summary[-1]['test_mse_sd'] is None
    assert summary[0]['test_mse_sd'] == pytest.approx(abs(rows[0]['test_mse'] - rows[1]['test_mse']) / 2)
    assert json.loads((tmp_path / 'completed.json').read_text())['standard_deviation_ddof'] == 0
    assert summary[0]['nonself_edges_mean'] == pytest.approx(np.mean([r['nonself_edges'] for r in rows[:2]]))
    assert (tmp_path / 'target_metrics.csv').exists()
    assert tmp_path.with_suffix('.zip').exists()


@pytest.mark.parametrize('method', seeds.METHODS)
def test_validation_best_is_restored_even_when_final_or_test_prefers_other_epoch(tmp_path, monkeypatch, method):
    import torch
    from types import SimpleNamespace
    _, arrays, segments, cases = fixture_inputs(tmp_path)
    config = seeds.configuration('smoke')
    config[method]['epochs'] = 3
    config['check_every'] = 1
    cases['validation']['y'] = np.zeros_like(cases['validation']['y'])
    cases['test']['y'] = np.full_like(cases['test']['y'], 2.)
    p, k = segments[0].shape[1], config['order']

    class Predictor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.))
            self.register_buffer('causal_gate', torch.ones(k, p, p))
            self.register_buffer('gate_probabilities', torch.ones(k, p, p))

        def forward(self, x):
            pred = self.bias.expand(len(x), p)
            return (pred, torch.zeros(len(x), k, p, p)) if method == 'GSE-VAR' else pred

        def gc_strength(self, ignore_lag):
            return torch.ones(p, p, k)

    def controlled_fit(method, seed, segments, config, device, progress):
        model = Predictor()
        for epoch, bias in enumerate((1., 0., 2.), 1):
            with torch.no_grad():
                model.bias.fill_(bias)
            progress(epoch, model, {'mse': bias**2})
        return SimpleNamespace(model=model, history={'mse': [1., 0., 4.]})

    monkeypatch.setattr(seeds, 'fit_one', controlled_fit)
    row = seeds.evaluate_one(tmp_path, method, 43, arrays, segments, cases, config, 'cpu')
    assert row['selected_epoch'] == 2
    assert row['validation_mse'] == 0
    assert row['test_mse'] == 4  # The test-optimal final epoch must not be selected.


def test_cmlp_chunking_preserves_uninterrupted_ista_updates(tmp_path):
    from gse_var import CMLPTrainingConfig, fit_cmlp
    _, _, segments, _ = fixture_inputs(tmp_path)
    config = seeds.configuration('smoke')
    config['cMLP']['epochs'] = 5
    config['check_every'] = 2
    profile = config['cMLP']
    seen = []
    chunked = seeds.fit_one('cMLP', 43, segments, config, 'cpu', lambda e, m, r: seen.append(e))
    cfg = CMLPTrainingConfig(order=7, hidden_layer_size=profile['hidden'], max_epochs=5,
        batch_size=sum(len(s)-7 for s in segments), learning_rate=profile['lr'], seed=43,
        lambda_ngc=profile['lambda_ngc'], ridge_lambda=profile['ridge'], shuffle=False,
        optimizer='ista', regularizer=profile['regularizer'], causal_threshold=0., verbose=0, device='cpu')
    uninterrupted = fit_cmlp(segments, cfg)
    assert seen == [1, 2, 4, 5]
    assert len(chunked.history['mse']) == 5
    for key, value in chunked.model.state_dict().items():
        np.testing.assert_array_equal(value.detach().numpy(), uninterrupted.model.state_dict()[key].detach().numpy())


def test_test_targets_do_not_affect_fitted_weights(tmp_path):
    _, arrays, segments, cases = fixture_inputs(tmp_path)
    config = seeds.configuration('smoke')
    for method in seeds.METHODS:
        seeds.evaluate_one(tmp_path / 'original', method, 43, arrays, segments, cases, config, 'cpu')
        changed = dict(cases, test=dict(cases['test'], y=cases['test']['y'] + 1000))
        seeds.evaluate_one(tmp_path / 'changed', method, 43, arrays, segments, changed, config, 'cpu')
        from experiments.favorita.data import load_npz
        first = load_npz(tmp_path / 'original/jobs' / method / 'seed_43/evaluation.npz')
        second = load_npz(tmp_path / 'changed/jobs' / method / 'seed_43/evaluation.npz')
        for name, value in first.items():
            if name.startswith('state__') or name == 'predictions':
                np.testing.assert_array_equal(value, second[name])


def test_cpu_worker_pipeline_and_lock_release(tmp_path):
    path, _, _, _ = fixture_inputs(tmp_path)
    config = seeds.configuration('smoke')
    folder = seeds.launch(tmp_path, path, config, ['cpu'])
    assert json.loads((folder / 'completed.json').read_text())['fits'] == 4
    assert json.loads((folder / 'worker_0_environment.json').read_text())['visible_devices'] == ''
    with seeds.study_lock(folder):
        with pytest.raises(RuntimeError, match='already active'):
            with seeds.study_lock(folder):
                pass
    with seeds.study_lock(folder):
        pass
