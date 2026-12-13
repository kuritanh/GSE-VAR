"""Run the matched Favorita VARX comparison with explicit GPU assignment."""
import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch
from experiments.shared import digest, write_csv, write_json
from experiments.favorita.data import fingerprint
from .data import load, prepare
from .protocol import METHODS, candidates, run_method, finish_method


def configuration(mode='full'):
    config = json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8'))
    config['mode'] = mode
    if mode == 'smoke':
        config.update(epochs=3, hidden=4, check_every=1, disarm_budgets=[0, 2],
                      learning_rates=[config['learning_rates'][0]], linear_groups=[0, .001],
                      linear_tolerance=1e-5)
    return config


def software():
    return dict(python=platform.python_version(), **{
        name: importlib.metadata.version(name) for name in ('numpy', 'torch', 'scipy', 'pandas')})


def check_devices(devices):
    if len(set(devices)) != len(devices) or not devices:
        raise ValueError('Provide distinct devices; one worker per selected GPU.')
    if 'cpu' in devices and len(devices) != 1:
        raise ValueError('Use cpu alone, or an explicit list of CUDA devices.')
    for name in devices:
        device = torch.device(name)
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('Use cpu or cuda:N.')
        if device.type == 'cuda':
            if device.index is None or not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
                raise ValueError(f'Unavailable CUDA device: {name}')
            # Fail before launching training if the selected runtime cannot run on this GPU.
            torch.ones(1, device=device).sum().item()


def assignments(devices, config, methods):
    jobs = []
    if 'GSE-VARX' in methods:
        count = len(candidates(config, 'GSE-VARX'))
        jobs += [('GSE-VARX', device, list(range(index, count, len(devices))))
                 for index, device in enumerate(devices) if index < count]
    if 'Linear-VARX' in methods:
        jobs.append(('Linear-VARX', 'cpu', list(range(len(candidates(config, 'Linear-VARX'))))))
    return jobs


def numerics():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@contextmanager
def lock(study):
    path = study/'RUNNING.lock'
    try:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(host=platform.node(), pid=os.getpid())))
    except FileExistsError:
        raise RuntimeError(f'Another run may be active: {path}; inspect its host/PID before removing the lock.') from None
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def launch(project, data_path, config, devices, output=None, methods=METHODS):
    project, data_path = Path(project).resolve(), Path(data_path).resolve()
    arrays, metadata, layout = load(data_path, config)
    check_devices(devices)
    numerics()
    source_root = Path(__file__).resolve().parents[2]
    sources = {}
    paths = list((source_root/'gse_var').glob('*.py'))
    paths += list((source_root/'experiments/favorita_varx').glob('*.py'))
    paths += [source_root/'experiments/shared.py', source_root/'experiments/favorita/data.py']
    for path in sorted(paths):
        sources[path.relative_to(source_root).as_posix()] = path.read_text(encoding='utf-8')
    spec = dict(schema=1, config=config, data_sha256=fingerprint(data_path), software=software(),
                sources_sha256=digest(sources))
    study = Path(output) if output else project/'results/15_FavoritaVARX'/f"{config['mode']}_{digest(spec)[:16]}"
    study = study.resolve()
    study.mkdir(parents=True, exist_ok=True)
    manifest = study/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != spec:
        raise ValueError(f'Output belongs to a different study: {study}')
    allocation = assignments(devices, config, methods)
    print('Study:', study, flush=True)
    print('Inputs:', metadata['counts'], 'external routes:', len(layout.features), flush=True)
    print('Fits:', {method: len(candidates(config, method)) for method in methods}, flush=True)
    print('Workers:', [dict(method=method, device=device, candidates=ids)
                       for method, device, ids in allocation], flush=True)
    with lock(study):
        write_json(manifest, spec)
        write_json(study/'source_snapshot.json', sources)
        write_json(study/'data_manifest.json', metadata)
        workers = []
        try:
            for number, (method, device, ids) in enumerate(allocation):
                log = (study/f'worker_{number}_{device.replace(":", "_")}.log').open('a', encoding='utf-8')
                command = [sys.executable, '-u', '-m', 'experiments.favorita_varx.run',
                           '--worker', method, '--candidate-ids', *map(str, ids),
                           '--devices', device, '--mode', config['mode'],
                           '--project', str(project), '--data', str(data_path), '--output', str(study)]
                flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
                process = subprocess.Popen(command, cwd=source_root, stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=flags)
                workers.append((process, log, device))
            failed = [device for process, _, device in workers if process.wait()]
            if failed:
                raise RuntimeError(f'Workers failed on {failed}; see {study}/worker_*.log and failure_*.json. '
                                   'Rerun the same command to reuse completed fits and resume checkpoints.')
        finally:
            for process, log, _ in workers:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
        # No test predictions are computed until every validation search is complete.
        rows = [finish_method(study, data_path, config, method,
                              devices[0] if method == 'GSE-VARX' else 'cpu') for method in methods]
        write_csv(study/'comparison_metrics.csv', rows)
        write_json(study/'completed.json', dict(methods=list(methods), total_fits=sum(
            len(candidates(config, method)) for method in methods), refit=False, data_sha256=spec['data_sha256']))
        for row in rows:
            print(f"{row['method']}: test MSE={row['test_mse']:.7f}; "
                  f"endogenous nonself edges={row['endogenous_nonself_edges']}; "
                  f"external routes={row['external_lag_routes']}", flush=True)
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--mode', choices=['full', 'smoke'], default='full')
    parser.add_argument('--devices', nargs='+', default=['cpu'])
    parser.add_argument('--method', choices=['all', *METHODS], default='all')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--check-environment', action='store_true')
    parser.add_argument('--worker', choices=METHODS, nargs='+', help=argparse.SUPPRESS)
    parser.add_argument('--candidate-ids', type=int, nargs='+', help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = configuration(args.mode)
    if args.worker:
        if args.output is None:
            parser.error('--worker requires --output')
        config = json.loads((args.output/'manifest.json').read_text(encoding='utf-8'))['config']
    if args.check_environment:
        check_devices(args.devices)
        print(json.dumps(dict(software=software(), python=sys.executable,
                              source_root=str(Path(__file__).resolve().parents[2])), indent=2), flush=True)
        return
    data_path = args.data or args.project/'data/favorita_varx/inputs.npz'
    if not data_path.exists():
        prepare(args.project, config, data_path)
    if args.prepare_only or args.check_data:
        arrays, metadata, layout = load(data_path, config)
        print(json.dumps(dict(path=str(data_path), sha256=fingerprint(data_path),
                              counts=metadata['counts'], external_features=len(layout.features)), indent=2))
        return
    if args.worker:
        numerics()
        for method in args.worker:
            try:
                run_method(args.output, data_path, config, method, args.devices[0], args.candidate_ids)
            except Exception as error:
                write_json(args.output/f'failure_{method}_{os.getpid()}.json',
                           dict(error=repr(error), traceback=traceback.format_exc()))
                raise
        return
    methods = METHODS if args.method == 'all' else (args.method,)
    print(launch(args.project, data_path, config, args.devices, args.output, methods), flush=True)


if __name__ == '__main__':
    main()
