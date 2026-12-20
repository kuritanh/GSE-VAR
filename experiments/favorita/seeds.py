"""Evaluate fixed hyperparameters with validation selection for each seed."""

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import zipfile

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np

from .data import fingerprint, identity, load_npz, save_json, save_npz

METHODS = ('GSE-VAR', 'cMLP')


def configuration(mode='full'):
    """Read the fixed settings; keep pipeline checks separate from full runs."""
    config = json.loads(Path(__file__).with_name('seeds_config.json').read_text(encoding='utf-8'))
    config['mode'] = mode
    if mode == 'smoke':
        config['seeds'] = config['seeds'][:2]
        for method in METHODS:
            config[method].update(epochs=2, hidden=3)
    if len(set(config['seeds'])) != len(config['seeds']) or config['tuning_seed'] in config['seeds']:
        raise ValueError('Evaluation seeds must be distinct and exclude the tuning seed.')
    if config['checkpoint_selection'] != 'minimum_validation_mse':
        raise ValueError('Select each seed checkpoint using minimum validation MSE.')
    return config


def load_inputs(path, config):
    """Verify frozen inputs and reconstruct the original training segments."""
    from .cmlp import prepare
    path = Path(path)
    metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if fingerprint(path) != metadata['input_sha256']:
        raise ValueError('Frozen input checksum mismatch.')
    arrays = load_npz(path)
    if metadata['order'] != config['order']:
        raise ValueError('Input lag order differs from the fixed configuration.')
    segments, cases = prepare(arrays, metadata)
    np.testing.assert_array_equal(arrays['linear__observed'], cases['test']['y'])
    np.testing.assert_array_equal(arrays['linear__dates'], cases['test']['dates'])
    return arrays, metadata, segments, cases


def tasks(config):
    """Return exactly one fit per method and evaluation seed."""
    return [(method, seed) for method in METHODS for seed in config['seeds']]


def edge_counts(gate):
    """Count nonself variable pairs and nonself lag-specific routes."""
    active = np.asarray(gate) != 0
    offdiagonal = ~np.eye(active.shape[1], dtype=bool)
    return dict(nonself_edges=int(active.any(0)[offdiagonal].sum()),
                nonself_lag_routes=int(active[:, offdiagonal].sum()),
                total_lag_routes=int(active.sum()))


def prediction_metrics(predictions, observed):
    """Compute errors on the original standardized evaluation scale."""
    if predictions.shape != observed.shape or not np.isfinite(predictions).all():
        raise ValueError('Predictions must be finite and match the observed targets.')
    mse = float(np.mean(np.square(predictions - observed)))
    return dict(test_mse=mse, test_rmse_standardized=float(np.sqrt(mse)))


def validation_epochs(config, method):
    """Use the original validation schedule, including the final epoch."""
    return sorted({1, config[method]['epochs'],
                   *range(config['early_check_every'],
                          min(config[method]['epochs'], config['early_check_until']) + 1,
                          config['early_check_every']),
                   *range(config['check_every'], config[method]['epochs'] + 1,
                          config['check_every'])})


def fit_one(method, seed, segments, config, device, progress):
    """Train one initialization to its cap and observe validation checkpoints."""
    from dataclasses import replace
    import torch
    from gse_var import CMLP, CMLPTrainingConfig, GSEVARTrainingConfig, fit_cmlp, fit_gse_var
    profile = config[method]
    shared = dict(order=config['order'], hidden_layer_size=profile['hidden'],
                  num_hidden_layers=profile['layers'], max_epochs=profile['epochs'],
                  batch_size=sum(len(s) - config['order'] for s in segments),
                  learning_rate=profile['lr'], seed=seed, shuffle=False, device=device,
                  verbose=0, log_every=500)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if method == 'GSE-VAR':
        p = segments[0].shape[1]
        cfg = GSEVARTrainingConfig(**shared, gate_learning_rate=profile['gate_lr'],
            lambda_l0=profile['budget'] / (config['order'] * p * p),
            lambda_smooth=profile['smooth'], coefficient_weight_decay=profile['decay'],
            gate_probability_init=profile['probability_init'])
        return fit_gse_var(segments, cfg, epoch_callback=progress)
    cfg = CMLPTrainingConfig(**shared, lambda_ngc=profile['lambda_ngc'],
        ridge_lambda=profile['ridge'], regularizer=profile['regularizer'],
        optimizer=profile['optimizer'], causal_threshold=0.)
    if profile['optimizer'] != 'ista':
        raise ValueError('Chunked cMLP training requires momentum-free ISTA.')
    model = CMLP(segments[0].shape[1], config['order'], profile['hidden'], profile['layers']).to(device)
    previous, history = 0, {}
    # Full-batch SGD without momentum has no optimizer state to carry between chunks.
    for stop in validation_epochs(config, method):
        fitted = fit_cmlp(segments, replace(cfg, max_epochs=stop-previous), model=model)
        model = fitted.model
        for key, values in fitted.history.items():
            history.setdefault(key, []).extend(values)
        progress(stop, model, {key: values[-1] for key, values in fitted.history.items()})
        previous = stop
    fitted.history = history
    return fitted


def evaluate_one(study, method, seed, arrays, segments, cases, config, device):
    """Restore each seed's validation-best state before evaluating the test set."""
    from experiments.shared import state_arrays, write_csv
    import torch
    folder = study / 'jobs' / method / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    completed = folder / 'completed.json'
    output = folder / 'evaluation.npz'
    if completed.exists():
        row = json.loads(completed.read_text(encoding='utf-8'))
        if row['evaluation_sha256'] != fingerprint(output):
            raise ValueError(f'Cached evaluation checksum mismatch: {output}')
        print(f'CACHED {method} seed={seed}', flush=True)
        return row
    started = time.monotonic()
    print(f'START {method} seed={seed} epochs={config[method]["epochs"]} device={device}', flush=True)
    checks = set(validation_epochs(config, method))
    validation_x = torch.as_tensor(cases['validation']['x'], device=device)
    best_mse, best_epoch, best_state = float('inf'), 0, None
    validation_history = []

    def progress(epoch, model, record):
        nonlocal best_mse, best_epoch, best_state
        if epoch not in checks:
            return
        was_training = model.training
        model.eval()
        with torch.no_grad():
            prediction = model(validation_x)
            if method == 'GSE-VAR':
                prediction = prediction[0]
            prediction = prediction.cpu().numpy()
        model.train(was_training)
        mse = float(np.mean((prediction - cases['validation']['y']) ** 2))
        if not np.isfinite(mse):
            raise FloatingPointError(f'Nonfinite validation MSE at epoch {epoch}.')
        validation_history.append(dict(epoch=epoch, training_mse=record['mse'], validation_mse=mse))
        if mse < best_mse:
            best_mse, best_epoch, best_state = mse, epoch, state_arrays(model)
            save_npz(folder / 'best_model.npz', **best_state,
                     selected_epoch=np.array(epoch), validation_mse=np.array(mse))
        write_csv(folder / 'validation_history.csv', validation_history)
        save_json(folder / 'progress.json', dict(epoch=epoch, training_mse=record['mse'],
                  validation_mse=mse, selected_epoch=best_epoch, best_validation_mse=best_mse))
        print(f'{method} seed={seed} epoch={epoch} validation_mse={mse:.7f} '
              f'best_epoch={best_epoch}', flush=True)

    fitted = fit_one(method, seed, segments, config, device, progress)
    if best_state is None:
        raise RuntimeError('Training produced no validation checkpoint.')
    fitted.model.load_state_dict({key.removeprefix('state__'): torch.as_tensor(value, device=device)
                                  for key, value in best_state.items()})
    model = fitted.model.eval()
    with torch.no_grad():
        validation_prediction = model(validation_x)
        if method == 'GSE-VAR':
            validation_prediction = validation_prediction[0]
        validation_prediction = validation_prediction.cpu().numpy()
    restored_mse = float(np.mean((validation_prediction - cases['validation']['y']) ** 2))
    if not np.isclose(restored_mse, best_mse, rtol=1e-6, atol=1e-8):
        raise RuntimeError('Restored weights do not reproduce the best validation MSE.')
    with torch.no_grad():
        predictions = model(torch.as_tensor(cases['test']['x'], device=device))
        if method == 'GSE-VAR':
            predictions, coefficients = predictions
            support = model.causal_gate.detach().cpu().numpy()
            extras = dict(coefficients=coefficients.cpu().numpy(),
                          gate_probabilities=model.gate_probabilities.detach().cpu().numpy())
        else:
            support = (model.gc_strength(False).detach().cpu().numpy().transpose(2, 0, 1) > 0)
            extras = {}
        predictions = predictions.cpu().numpy()
    metrics = prediction_metrics(predictions, cases['test']['y'])
    save_npz(output, predictions=predictions, observed=cases['test']['y'], lag_support=support,
             graph=support.astype(bool).any(0), names=arrays['names'], dates=cases['test']['dates'],
             validation_predictions=validation_prediction, validation_observed=cases['validation']['y'],
             selected_epoch=np.array(best_epoch), validation_mse=np.array(best_mse),
             target_mse=np.mean((predictions - cases['test']['y']) ** 2, axis=0),
             **extras, **state_arrays(model))
    save_json(folder / 'history.json', fitted.history)
    row = dict(method=method, seed=seed, epochs=config[method]['epochs'], **metrics,
               selected_epoch=best_epoch, validation_mse=best_mse,
               checkpoint_selection=config['checkpoint_selection'],
               **edge_counts(support), seconds=time.monotonic() - started,
               evaluation_sha256=fingerprint(output))
    save_json(completed, row)
    (folder / 'failure.json').unlink(missing_ok=True)
    print(f'DONE {method} seed={seed} best_epoch={best_epoch} '
          f'MSE={metrics["test_mse"]:.7f} edges={row["nonself_edges"]}', flush=True)
    return row


def summarize(study, arrays, cases, config):
    """Aggregate the independent seeds and report the frozen linear reference."""
    from experiments.shared import write_csv
    rows, targets, summary = [], [], []
    for method in METHODS:
        method_rows = []
        for seed in config['seeds']:
            folder = study / 'jobs' / method / f'seed_{seed}'
            row = json.loads((folder / 'completed.json').read_text(encoding='utf-8'))
            evaluation = load_npz(folder / 'evaluation.npz')
            if row['evaluation_sha256'] != fingerprint(folder / 'evaluation.npz'):
                raise ValueError('Evaluation changed after completion.')
            rows.append(row)
            method_rows.append(row)
            for index, name in enumerate(arrays['names']):
                targets.append(dict(method=method, seed=seed, target=str(name),
                                    test_mse=float(evaluation['target_mse'][index])))
        aggregate = dict(method=method, n_seeds=len(method_rows), result_type='fixed_setting_seed_evaluation')
        for key in ('test_mse', 'test_rmse_standardized', 'nonself_edges', 'nonself_lag_routes'):
            values = [row[key] for row in method_rows]
            aggregate[key + '_mean'] = float(np.mean(values))
            aggregate[key + '_sd'] = float(np.std(values, ddof=0))
        summary.append(aggregate)
    baseline = dict(method='Linear-SGL', result_type='frozen_publication_reference', n_seeds=1)
    reference = {**prediction_metrics(arrays['linear__predictions'], cases['test']['y']),
                 **edge_counts(arrays['linear__gate'])}
    for key in ('test_mse', 'test_rmse_standardized', 'nonself_edges', 'nonself_lag_routes'):
        baseline[key + '_mean'] = reference[key]
        baseline[key + '_sd'] = None
    summary.append(baseline)
    write_csv(study / 'per_seed_metrics.csv', rows)
    write_csv(study / 'target_metrics.csv', targets)
    write_csv(study / 'summary.csv', summary)
    save_json(study / 'completed.json', dict(fits=len(rows), summary=summary,
                                            standard_deviation_ddof=0, selection_on_test=False))
    for row in summary:
        if row['n_seeds'] > 1:
            print(f'{row["method"]}: Test MSE={row["test_mse_mean"]:.7f} +/- {row["test_mse_sd"]:.7f}; '
                  f'Mean Edge Count={row["nonself_edges_mean"]:.2f} +/- {row["nonself_edges_sd"]:.2f}', flush=True)
        else:
            print(f'Linear-SGL reference: Test MSE={row["test_mse_mean"]:.7f}; '
                  f'Edge Count={row["nonself_edges_mean"]}', flush=True)
    archive = study.with_suffix('.zip')
    temporary = archive.with_suffix('.zip.pending')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(study.rglob('*')):
            if path.is_file() and path.name != 'RUNNING.lock':
                bundle.write(path, path.relative_to(study).as_posix())
    temporary.replace(archive)
    print('RESULT_ZIP', archive, flush=True)
    return summary


@contextmanager
def study_lock(study):
    """Release the operating-system lock automatically when the process exits."""
    with (study / 'RUNNING.lock').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.write(b'0')
            stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f'A run is already active in {study}') from error
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError(f'A run is already active in {study}') from error
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def worker(study, path, config, index, count, device):
    import torch
    arrays, _, segments, cases = load_inputs(path, config)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.startswith('cuda'):
        torch.ones(1, device=device).sum().item()
    save_json(study / f'worker_{index}_environment.json',
              dict(device=device, visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                   gpu=torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
                   cuda=torch.version.cuda))
    for method, seed in tasks(config)[index::count]:
        try:
            evaluate_one(study, method, seed, arrays, segments, cases, config, device)
        except Exception:
            save_json(study / 'jobs' / method / f'seed_{seed}' / 'failure.json',
                      dict(traceback=traceback.format_exc()))
            raise


def check_environment(devices):
    """Probe only requested devices using an isolated process for each GPU."""
    if not devices or len(set(devices)) != len(devices):
        raise ValueError('Select one or more distinct devices.')
    if 'cpu' in devices and devices != ['cpu']:
        raise ValueError('Use cpu alone or a list of CUDA devices.')
    for device in devices:
        if device != 'cpu' and not (device.startswith('cuda:') and device[5:].isdigit()):
            raise ValueError('Devices must be cpu or cuda:N.')
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = '' if device == 'cpu' else device.split(':')[1]
        code = ('import numpy,scipy,pandas,torch; '
                'print("Python",__import__("sys").executable,"torch",torch.__version__); ')
        if device != 'cpu':
            code += 'torch.ones(1,device="cuda:0").sum().item(); print(torch.cuda.get_device_name(0))'
        subprocess.run([sys.executable, '-c', code], env=env, check=True)


def launch(project, path, config, devices, output=None):
    project, path = Path(project).resolve(), Path(path).resolve()
    arrays, metadata, _, cases = load_inputs(path, config)
    check_environment(devices)
    source_root = Path(__file__).resolve().parents[2]
    paths = [*sorted((source_root / 'gse_var').glob('*.py')),
             *sorted((source_root / 'experiments/favorita').glob('*.py')),
             source_root / 'experiments/shared.py']
    sources = {p.relative_to(source_root).as_posix(): p.read_text(encoding='utf-8') for p in paths}
    spec = dict(schema=2, config=config, input_sha256=metadata['input_sha256'],
                sources_sha256=identity(sources), python=platform.python_version(),
                software={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'pandas', 'torch')})
    study = Path(output).resolve() if output else project / 'results/favorita/seeds' / f'{config["mode"]}_{identity(spec)[:16]}'
    study.mkdir(parents=True, exist_ok=True)
    active_devices = devices[:min(len(devices), len(tasks(config)))]
    print('Study:', study, flush=True)
    print('Fixed settings:', config, flush=True)
    print('Fits:', len(tasks(config)), '; linear reference reused; no parameter search.', flush=True)
    print('Workers:', dict(enumerate(active_devices)), flush=True)
    with study_lock(study):
        manifest = study / 'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != spec:
            raise ValueError(f'Output belongs to different settings or software: {study}')
        save_json(manifest, spec)
        save_json(study / 'source_snapshot.json', sources)
        save_json(study / 'input_metadata.json', metadata)
        save_json(study / 'worker_assignment.json', [dict(worker=i, physical_device=device,
                  tasks=[dict(method=m, seed=s) for m, s in tasks(config)[i::len(active_devices)]])
                  for i, device in enumerate(active_devices)])
        workers = []
        try:
            for index, device in enumerate(active_devices):
                env = os.environ.copy()
                env['PYTHONPATH'] = str(source_root)
                env['CUDA_VISIBLE_DEVICES'] = '' if device == 'cpu' else device.split(':')[1]
                log = (study / f'worker_{index}.log').open('a', encoding='utf-8')
                command = [sys.executable, '-u', '-m', 'experiments.favorita.seeds',
                           '--worker-index', str(index), '--workers', str(len(active_devices)),
                           '--devices', 'cpu' if device == 'cpu' else 'cuda:0',
                           '--mode', config['mode'], '--project', str(project),
                           '--data', str(path), '--output', str(study)]
                process = subprocess.Popen(command, cwd=source_root, env=env, stdout=log,
                    stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                workers.append((process, log))
            if any([process.wait() != 0 for process, _ in workers]):
                raise RuntimeError(f'Worker failed. Inspect {study}/worker_*.log and jobs/*/*/failure.json. '
                                   'Rerun the same command to reuse completed seeds.')
        finally:
            for process, log in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
        summarize(study, arrays, cases, config)
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--mode', choices=['full', 'smoke'], default='full')
    parser.add_argument('--devices', nargs='+', default=['cuda:0'])
    parser.add_argument('--check-environment', action='store_true')
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--worker-index', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--workers', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = configuration(args.mode)
    path = args.data or args.project / 'data/favorita/fixed_seed_inputs.npz'
    if args.check_environment:
        check_environment(args.devices)
    elif args.check_data:
        _, _, segments, cases = load_inputs(path, config)
        print('Training samples:', sum(len(s) - config['order'] for s in segments),
              'validation:', len(cases['validation']['y']), 'test:', len(cases['test']['y']), flush=True)
    elif args.worker_index is not None:
        worker(args.output, path, config, args.worker_index, args.workers, args.devices[0])
    else:
        print(launch(args.project, path, config, args.devices, args.output), flush=True)


if __name__ == '__main__':
    main()
