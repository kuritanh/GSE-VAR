"""Copy compatible completed results without modifying the earlier study."""
from pathlib import Path
import ast
import json
import shutil

import numpy as np

from ..shared import digest, write_json

BASELINES = ('GVAR', 'Linear-VAR')
COMPATIBLE_KEYS = ('mode', 'length', 'p', 'order', 'pilot_seeds', 'main_replicates',
    'gvar_hidden', 'gvar_layers', 'gvar_epochs', 'gvar_check_every', 'gvar_batch', 'gvar_lr',
    'gvar_lambdas', 'gvar_gammas', 'gvar_quantiles', 'preprocessing', 'exclude_self')
EXACT_SOURCES = ('experiments/shared.py', 'experiments/lotka_volterra/data.py',
    'experiments/reference/gvar/epoch.py', 'experiments/reference/gvar/senn.py',
    'experiments/reference/gvar/linvar.py')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _baseline_functions(source):
    # Both GPU-median fixes used the same lower-median statistic. Permit the
    # remote one-line fix with a redundant final .cpu(), as well as the original.
    source = source.replace('coefficients.abs().median(', 'coefficients.cpu().abs().median(')
    source = source.replace('.values.cpu().numpy()', '.values.numpy()')
    tree = ast.parse(source)
    names = {'reference_trgc', 'fit_reference_gvar', 'execute_task', 'JobRun'}
    return {node.name:ast.dump(node, include_attributes=False)
            for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names}


def compatible(source, config, inputs, spec, sources, include_proposed=False):
    old = read_json(source/'manifest.json')
    if old.get('experiment') != spec['experiment']:
        raise ValueError('Different experiment in baseline source.')
    for key in COMPATIBLE_KEYS:
        if old['config'].get(key) != config.get(key):
            raise ValueError(f'Baseline configuration differs: {key}')
    for key in ('software', 'upstream_commit', 'input_files'):
        if old.get(key) != spec.get(key):
            detail = ''
            if key == 'software':
                previous, current = old.get(key, {}), spec.get(key, {})
                detail = '; '.join(f'{name}: saved={previous.get(name)!r}, current={current.get(name)!r}'
                    for name in sorted(previous.keys() | current.keys())
                    if previous.get(name) != current.get(name))
                detail = f' ({detail})'
            raise ValueError(f'Baseline provenance differs: {key}{detail}')
    if read_json(source/'inputs.json')['sha256'] != inputs['sha256']:
        raise ValueError('Baseline input array checksums differ.')
    snapshot = read_json(source/'source_snapshot.json')
    for name in EXACT_SOURCES:
        if snapshot.get(name) != sources[name]:
            raise ValueError(f'Baseline implementation differs: {name}')
    name = 'experiments/lotka_volterra/protocol.py'
    old_functions, new_functions = _baseline_functions(snapshot[name]), _baseline_functions(sources[name])
    if not old_functions or old_functions != new_functions:
        raise ValueError('Baseline training, evaluation or TRGC implementation differs.')
    if include_proposed:
        if old['config'].get('check_every') != config.get('check_every'):
            raise ValueError('Proposed model checkpoint interval differs.')
        for name in sources:
            if name.startswith('gse_var/') and snapshot.get(name) != sources[name]:
                raise ValueError(f'Proposed model implementation differs: {name}')


def resolve_source(requested, destination, config, inputs, spec, sources, include_proposed=False):
    requested, destination = Path(requested).resolve(), Path(destination).resolve()
    if (requested/'manifest.json').is_file():
        candidates = [requested]
    else:
        # Accept both current result trees and earlier remote exports.
        prefixes = ('', 'results/lotka_volterra/', 'results/14_LotkaVolterra/',
                    '*/results/lotka_volterra/', '*/results/14_LotkaVolterra/')
        candidates = [p.parent for prefix in prefixes
                      for p in requested.glob(f"{prefix}{config['mode']}_*/manifest.json")]
    valid, errors = [], []
    for path in candidates:
        if path == destination:
            continue
        try:
            compatible(path, config, inputs, spec, sources, include_proposed)
            stamp = path/'launch.json'
            valid.append((stamp.stat().st_mtime if stamp.exists() else (path/'manifest.json').stat().st_mtime, path))
        except (ValueError, KeyError, FileNotFoundError) as error:
            errors.append(f'{path}: {error}')
    if not valid:
        raise ValueError('No compatible baseline study found. ' + '; '.join(errors))
    # A project directory selects its most recently launched compatible study.
    source = max(valid, key=lambda pair:(pair[0], str(pair[1])))[1]
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Baseline source and destination study directories must be separate.')
    print(f'Reuse source: {source}', flush=True)
    return source


def _copy_cache(source, destination, task):
    dataset = f"{task['phase']}_{task['replicate']}"
    if task['method'] == 'GVAR':
        keys = [dict(method='GVAR', profile=task['profile'], seed=task['training_seed'],
                     reverse=reverse, dataset=dataset) for reverse in (False, True)]
    elif task['method'] == 'Linear-VAR':
        keys = [dict(method='Linear-VAR', dataset=dataset, profile=task['profile'])]
    else:
        keys = [dict(method=task['method'], dataset=dataset, profile=task['profile'],
                     seed=task['training_seed'])]
    imported = []
    for key in keys:
        relative = Path('fits')/(digest(key)+'.npz')
        old, new = source/relative, destination/relative
        if not old.exists() or new.exists():
            continue
        with np.load(old, allow_pickle=False) as saved:
            if json.loads(str(saved['fit_spec'])) != key:
                raise ValueError(f'Baseline cached fit specification mismatch: {old}')
        new.parent.mkdir(parents=True, exist_ok=True)
        temporary = new.with_suffix('.pending')
        shutil.copy2(old, temporary)
        temporary.replace(new)
        imported.append(str(relative))
    return imported


def import_results(source, destination, stage_tasks, include_proposed=False):
    from .run import completed
    source, destination = Path(source), Path(destination)
    log_path = destination/('reuse_results.json' if include_proposed else 'reuse_baselines.json')
    log = read_json(log_path) if log_path.exists() else dict(source=str(source), jobs={})
    if log['source'] != str(source):
        raise ValueError('The resumed study must use the same baseline source.')
    count, fits = 0, 0
    for task in stage_tasks:
        if (not include_proposed and task['method'] not in BASELINES) or completed(destination, task) is not None:
            continue
        old, new = source/'jobs'/task['id'], destination/'jobs'/task['id']
        record = completed(source, task)
        new.mkdir(parents=True, exist_ok=True)
        copied = _copy_cache(old, new, task)
        fits += len(copied)
        if record is not None:
            shutil.copy2(old/'evaluation.npz', new/'evaluation.npz')
            # Histories are small; checkpoint arrays are unnecessary for reuse.
            if (old/'tables').is_dir():
                shutil.copytree(old/'tables', new/'tables', dirs_exist_ok=True)
            write_json(new/'task.json', task)
            write_json(new/'metrics.json', record)
            count += 1
        if copied or record is not None:
            previous = log['jobs'].get(task['id'], {}).get('cached_fits', [])
            log['jobs'][task['id']] = dict(method=task['method'], phase=task['phase'],
                complete=record is not None, cached_fits=sorted(set(previous+copied)),
                evaluation_sha256=record.get('evaluation_sha256') if record else None)
    write_json(log_path, log)
    print(f'Imported {count} completed jobs and {fits} cached fits.', flush=True)
    return count, fits
