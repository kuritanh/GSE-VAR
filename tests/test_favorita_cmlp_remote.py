"""Canonical cMLP search duration and checkpoint reuse."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.favorita import cmlp
from experiments.favorita.data import fingerprint, save_json, save_npz


def frozen_inputs(tmp_path):
    z = np.random.default_rng(62).uniform(.1, .5, (32, 2)).astype(np.float32)
    train = np.arange(len(z)) < 18
    data = tmp_path / 'inputs.npz'
    save_npz(data, z=z, raw=np.expm1(z), dates=np.arange(
        np.datetime64('2016-01-01'), np.datetime64('2016-02-02')).astype(str),
        names=np.array(['a', 'b']), labels=np.array(['A', 'B']),
        train=train, known=np.ones(len(z), bool), training_samples=np.array(16),
        validation_indices=np.arange(18, 25), test_indices=np.arange(25, 32),
        scale=np.ones(2), weekday_mean=np.zeros((7, 2)))
    save_json(data.with_suffix('.json'), dict(order=2, baseline_metrics=[], input_sha256=fingerprint(data)))
    return data


def test_canonical_full_grid_runs_every_combination_for_ten_thousand_epochs(tmp_path):
    args = cmlp.parser().parse_args([])
    assert args.epochs == 10000
    assert args.seed == 42
    assert len(args.lrs) * len(args.lambdas) == 20
    assert cmlp.checkpoints(args.epochs, args.check_every)[-1] == 10000
    data = frozen_inputs(tmp_path)
    # Check that the public entry point accepts the full duration.
    cmlp.main(['--project', str(tmp_path), '--data', str(data),
               '--epochs', '10000', '--device', 'cpu', '--check-data'])


def test_cmlp_only_smoke_and_completed_checkpoint_resume(tmp_path, monkeypatch):
    import gse_var
    data = frozen_inputs(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError('GSE-VAR must not run in the cMLP-only entry point.')
    monkeypatch.setattr(gse_var, 'fit_gse_var', forbidden)
    args = ['--project', str(tmp_path), '--data', str(data), '--device', 'cpu', '--smoke']
    folder = cmlp.main(args)
    with np.load(folder / 'cMLP_evaluation.npz', allow_pickle=False) as saved:
        expected = saved['predictions'].copy()
    assert (folder / 'candidates/00/history.csv').exists()
    assert (folder / 'candidates/01/history.csv').exists()
    assert json.loads((folder / 'completion.json').read_text())['expected'] == 2
    monkeypatch.setattr(gse_var, 'fit_cmlp', forbidden)
    assert cmlp.main(args) == folder
    with np.load(folder / 'cMLP_evaluation.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['predictions'], expected)


def test_multi_gpu_partition_covers_the_twenty_candidates_once():
    from experiments.favorita.cmlp_parallel import partitions
    allocation = partitions(20, ['cuda:0', 'cuda:2'])
    assert [len(ids) for _, ids in allocation] == [10, 10]
    assert sorted(i for _, ids in allocation for i in ids) == list(range(20))


def test_partitioned_search_matches_serial_and_defers_test_evaluation(tmp_path, monkeypatch):
    import gse_var
    data = frozen_inputs(tmp_path)
    common = ['--data', str(data), '--device', 'cpu', '--smoke']
    serial = cmlp.main([*common, '--project', str(tmp_path / 'serial')])
    parallel = [*common, '--project', str(tmp_path / 'parallel')]
    folder = cmlp.main([*parallel, '--prepare-only'])
    cmlp.main([*parallel, '--candidate-ids', '0', '--search-only'])
    assert not (folder / 'cMLP_evaluation.npz').exists()
    with pytest.raises(RuntimeError, match='incomplete'):
        cmlp.main([*parallel, '--finalize'])
    cmlp.main([*parallel, '--candidate-ids', '1', '--search-only'])
    assert not (folder / 'cMLP_evaluation.npz').exists()

    def forbidden(*args, **kwargs):
        raise AssertionError('Final aggregation must not refit candidates.')
    monkeypatch.setattr(gse_var, 'fit_cmlp', forbidden)
    cmlp.main([*parallel, '--finalize'])
    with np.load(serial / 'cMLP_evaluation.npz', allow_pickle=False) as reference:
        with np.load(folder / 'cMLP_evaluation.npz', allow_pickle=False) as actual:
            np.testing.assert_array_equal(actual['predictions'], reference['predictions'])


def test_parallel_launcher_cpu_pipeline(tmp_path):
    from experiments.favorita.cmlp_parallel import run
    data = frozen_inputs(tmp_path)
    folder = run(['--devices', 'cpu', '--project', str(tmp_path),
                  '--data', str(data), '--smoke'])
    assert json.loads((folder / 'completion.json').read_text())['expected'] == 2
    assignment = json.loads((folder / 'worker_assignment.json').read_text())
    assert assignment[0]['candidates'] == [0, 1]
