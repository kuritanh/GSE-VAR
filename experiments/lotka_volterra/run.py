"""Remote Lotka–Volterra study with a persistent multi-GPU work queue."""
from pathlib import Path
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
import zipfile

# Set before importing PyTorch or starting spawned GPU workers.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

from ..shared import digest, environment, write_json, write_csv
from .data import prepare, source_manifest
from .protocol import configuration, tasks, select, execute_task


def software():
    return dict(python=platform.python_version(), **{
        name: importlib.metadata.version(name)
        for name in ('numpy', 'scipy', 'torch', 'statsmodels', 'pandas', 'matplotlib')})


def study_identity(config):
    source_root = Path(__file__).resolve().parents[2]
    sources = {}
    for directory in ('gse_var', 'experiments'):
        for path in sorted((source_root/directory).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.json'):
                sources[path.relative_to(source_root).as_posix()] = path.read_text(encoding='utf-8')
    spec = dict(schema=1, experiment='14_LotkaVolterra', config=config,
                sources_sha256=digest(sources), software=software(),
                upstream_commit=source_manifest()['commit'],
                input_files=source_manifest()['files'])
    return spec, sources


@contextmanager
def study_lock(path):
    lock = Path(path)/'RUNNING.lock'
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'Study is locked: {lock}. Check the recorded host/PID before removing a stale lock.') from None
    with os.fdopen(handle, 'w') as stream:
        stream.write(f'{platform.node()} pid={os.getpid()}\n')
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def completed(path, task):
    folder = Path(path)/'jobs'/task['id']
    result = folder/'metrics.json'
    if not result.exists():
        return None
    record = json.loads(result.read_text(encoding='utf-8'))
    if any(record.get(k) != v for k, v in task.items()):
        raise ValueError(f'Cached task specification mismatch: {result}')
    array = folder/'evaluation.npz'
    if not array.exists() or hashlib.sha256(array.read_bytes()).hexdigest() != record['evaluation_sha256']:
        raise ValueError(f'Cached evaluation checksum mismatch: {array}')
    return record


def worker(path, data_path, config, device, queue, number, retry):
    path = Path(path)
    with (path/f'worker_{number}.log').open('a', encoding='utf-8', buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            write_json(path/f'worker_{number}_environment.json', environment(device))
            while True:
                task = queue.get()
                if task is None:
                    return
                folder = path/'jobs'/task['id']
                folder.mkdir(parents=True, exist_ok=True)
                try:
                    write_json(folder/'task.json', task)
                    record = execute_task(folder, data_path, config, task, device, retry)
                    record['evaluation_sha256'] = hashlib.sha256((folder/'evaluation.npz').read_bytes()).hexdigest()
                    write_json(folder/'metrics.json', record)
                except Exception as error:
                    write_json(folder/'failure.json', dict(task=task, error=repr(error), traceback=traceback.format_exc()))
                    traceback.print_exc()


def run_stage(path, data_path, config, stage_tasks, devices, retry=False):
    pending = []
    for task in stage_tasks:
        if completed(path, task) is not None:
            continue
        failure = Path(path)/'jobs'/task['id']/'failure.json'
        if failure.exists() and not retry:
            raise RuntimeError(f'Previously failed task: {failure}. Inspect it, then use --retry-failed.')
        pending.append(task)
    print(f"{stage_tasks[0]['phase']}: {len(stage_tasks)-len(pending)}/{len(stage_tasks)} cached; {len(pending)} pending", flush=True)
    if pending:
        context = mp.get_context('spawn')
        queue = context.Queue()
        # Every persistent worker can consume the next candidate on its own GPU.
        for task in pending:
            queue.put(task)
        processes = []
        for number, device in enumerate(devices[:len(pending)]):
            queue.put(None)
            process = context.Process(target=worker,
                args=(str(path), str(data_path), config, device, queue, number, retry))
            process.start()
            processes.append(process)
        try:
            last_report = time.monotonic()
            while any(p.is_alive() for p in processes):
                if any(p.exitcode not in (None, 0) for p in processes):
                    raise RuntimeError('A worker terminated unexpectedly; inspect worker logs and rerun.')
                if time.monotonic()-last_report >= 20:
                    count = sum((Path(path)/'jobs'/t['id']/'metrics.json').exists() for t in stage_tasks)
                    print(f"{stage_tasks[0]['phase']}: {count}/{len(stage_tasks)} completed", flush=True)
                    last_report = time.monotonic()
                time.sleep(.25)
            if any(p.exitcode != 0 for p in processes):
                raise RuntimeError('Worker process failed; inspect worker logs.')
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join()
            queue.cancel_join_thread()
            queue.close()
    records = [completed(path, task) for task in stage_tasks]
    if any(r is None for r in records):
        failed = [task['id'] for task, row in zip(stage_tasks, records) if row is None]
        raise RuntimeError(f'Incomplete {stage_tasks[0]["phase"]} stage: {failed}; inspect jobs/*/failure.json.')
    write_csv(Path(path)/f"{stage_tasks[0]['phase']}_all_candidates.csv", records)
    return records


def launch(project, mode='full', devices=('cuda:0', 'cuda:1'), output=None,
           retry=False, download=True, reuse_baselines_from=None, reuse_from=None):
    if reuse_baselines_from is not None and reuse_from is not None:
        raise ValueError('Use either --reuse-from or --reuse-baselines-from.')
    project = Path(project).resolve()
    config = configuration(mode)
    # Fail before creating a study or starting expensive simulations if a requested GPU is absent.
    for device in devices:
        environment(device)
    spec, sources = study_identity(config)
    path = Path(output).resolve() if output else project/'results/lotka_volterra'/f'{mode}_{digest(spec)[:16]}'
    path.mkdir(parents=True, exist_ok=True)
    with study_lock(path):
        manifest = path/'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != spec:
            raise ValueError('Study configuration/source/environment changed; use a new output directory.')
        write_json(manifest, spec)
        write_json(path/'source_snapshot.json', sources)
        write_json(path/'launch.json', dict(devices=list(devices), host=platform.node(), pid=os.getpid()))
        data_path = prepare(project, config, download=download)
        input_hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(data_path.glob('*.npz'))}
        inputs = dict(directory=str(data_path.relative_to(project)), sha256=input_hashes)
        previous = path/'inputs.json'
        if previous.exists() and json.loads(previous.read_text(encoding='utf-8')) != inputs:
            raise ValueError('Cached study input data changed.')
        write_json(previous, inputs)
        reuse_source = None
        requested_source = reuse_from if reuse_from is not None else reuse_baselines_from
        include_proposed = reuse_from is not None
        if requested_source is not None:
            from .reuse import resolve_source
            reuse_source = resolve_source(requested_source, path, config, inputs, spec, sources, include_proposed)
        elif any((path/name).exists() for name in ('reuse_baselines.json', 'reuse_results.json')):
            raise ValueError('Resume this study with the same reuse option and source.')
        print(f'Study: {path}', flush=True)
        pilot_tasks = tasks(config, 'pilot')
        write_json(path/'pilot_tasks.json', pilot_tasks)
        if reuse_source is not None:
            from .reuse import import_results
            import_results(reuse_source, path, pilot_tasks, include_proposed)
        pilot = run_stage(path, data_path, config, pilot_tasks, list(devices), retry)
        selection = select(config, pilot)
        write_json(path/'selection.json', dict(criterion=config['selection_metric'],
                    data='independent simulated pilot series', profiles=selection))
        main_tasks = tasks(config, 'main', selection)
        write_json(path/'main_tasks.json', main_tasks)
        if reuse_source is not None:
            import_results(reuse_source, path, main_tasks, include_proposed)
        run_stage(path, data_path, config, main_tasks, list(devices), retry)
        from .report import aggregate
        aggregate(path)
    return path


def bundle(project, destination, download=True):
    """Portable source + verified input data; omit previous fits and unrelated artifacts."""
    project, destination = Path(project).resolve(), Path(destination).resolve()
    prepare(project, configuration('full'), download=download)
    members = []
    for directory in ('gse_var', 'experiments'):
        members.extend(p for p in (project/directory).rglob('*')
                       if p.is_file() and (p.suffix in ('.py', '.md', '.json', '.ipynb') or p.name.startswith('LICENSE')))
    members.extend(project/p for p in ('README.md', 'pyproject.toml'))
    members.extend(p for p in (project/'data/lotka_volterra').rglob('*') if p.is_file() and p.suffix in ('.csv', '.npz'))
    destination.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(members)):
            name = path.relative_to(project).as_posix()
            contents = path.read_bytes()
            hashes[name] = hashlib.sha256(contents).hexdigest()
            archive.writestr(name, contents)
        archive.writestr('BUNDLE_MANIFEST.json', json.dumps(dict(sha256=hashes,
            upstream_commit=source_manifest()['commit']), indent=2))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=['run', 'prepare', 'plan', 'aggregate', 'bundle'], default='run')
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--mode', choices=['full', 'smoke'], default='full')
    parser.add_argument('--devices', nargs='+', default=['cuda:0', 'cuda:1'])
    parser.add_argument('--output', type=Path, help='Study directory; for bundle, destination ZIP')
    parser.add_argument('--study', type=Path, help='Completed study directory for aggregation')
    parser.add_argument('--reuse-baselines-from', type=Path,
                        help='Previous study or project; import only compatible GVAR/linear-VAR results')
    parser.add_argument('--reuse-from', type=Path,
                        help='Previous study, project or parent directory; import matching completed fits for all methods')
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--offline', action='store_true', help='Require locally verified publication CSVs')
    args = parser.parse_args()
    if len(set(args.devices)) != len(args.devices) and any(d != 'cpu' for d in args.devices):
        parser.error('Assign each GPU to exactly one worker.')
    if args.action == 'plan':
        config = configuration(args.mode)
        from .protocol import profiles
        selection = {m:profiles(config, m)[0] for m in ('GSE-VAR', 'GVAR')}
        pilot, main = tasks(config, 'pilot'), tasks(config, 'main', selection)
        print(json.dumps(dict(config=config, pilot_jobs=len(pilot), main_jobs=len(main),
            total_jobs=len(pilot)+len(main), gvar_fits_per_job=2,
            proposed_pilot_jobs=sum(t['method']=='GSE-VAR' for t in pilot),
            proposed_main_jobs=sum(t['method']=='GSE-VAR' for t in main),
            pilot_fits=sum(2 if t['method']=='GVAR' else 1 for t in pilot),
            main_fits=sum(2 if t['method']=='GVAR' else 1 for t in main),
            devices=args.devices), indent=2))
    elif args.action == 'prepare':
        print(prepare(args.project, configuration(args.mode), download=not args.offline))
    elif args.action == 'aggregate':
        if args.study is None:
            parser.error('aggregate requires --study')
        from .report import aggregate
        aggregate(args.study)
    elif args.action == 'bundle':
        destination = args.output or args.project/'results/_bundles/lotka_volterra/lotka_volterra_selected.zip'
        print(bundle(args.project, destination, download=not args.offline))
    else:
        print(launch(args.project, args.mode, args.devices, args.output, args.retry_failed,
                     not args.offline, args.reuse_baselines_from, args.reuse_from))


if __name__ == '__main__':
    main()
