"""Partition the cMLP validation grid across explicitly selected GPUs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')


def partitions(count, devices):
    """Assign each candidate to exactly one worker."""
    return [(device, list(range(index, count, len(devices))))
            for index, device in enumerate(devices) if index < count]


def run(argv=None):
    from .cmlp import parser as cmlp_parser
    from .seeds import check_environment, study_lock
    from .data import save_json
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--device', '--devices', nargs='+', default=['cuda:0'], dest='devices')
    parser.add_argument('--check-environment', action='store_true')
    options, remaining = parser.parse_known_args(argv)
    args = cmlp_parser().parse_args(remaining)
    check_environment(options.devices)
    if options.check_environment:
        return
    root = Path(__file__).resolve().parents[2]

    def environment(device):
        env = os.environ.copy()
        env['PYTHONPATH'] = str(root)
        env['CUDA_VISIBLE_DEVICES'] = '' if device == 'cpu' else device.split(':')[1]
        return env

    base = [sys.executable, '-u', '-m', 'experiments.favorita.cmlp', *remaining]
    if args.check_data:
        subprocess.run([*base, '--device', 'cpu'], env=environment('cpu'), cwd=root, check=True)
        return
    result = subprocess.run([*base, '--device', 'cpu', '--prepare-only'],
                            env=environment('cpu'), cwd=root, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    print(result.stdout, end='', flush=True)
    result.check_returncode()
    out = Path(next(line[7:] for line in result.stdout.splitlines() if line.startswith('OUTPUT ')))
    count = 2 if args.smoke else len(args.lrs) * len(args.lambdas)
    allocation = partitions(count, options.devices)
    save_json(out/'worker_assignment.json', [dict(worker=i, physical_device=device, candidates=ids)
                                            for i, (device, ids) in enumerate(allocation)])
    print(f'cMLP fits: {count}; epochs: {3 if args.smoke else args.epochs}', flush=True)
    print('Worker assignments:', allocation, flush=True)
    processes = []
    with study_lock(out):
        try:
            for index, (device, ids) in enumerate(allocation):
                local = 'cpu' if device == 'cpu' else 'cuda:0'
                log = (out/f'worker_{index}.log').open('a', encoding='utf-8')
                process = subprocess.Popen([*base, '--device', local, '--search-only',
                                             '--candidate-ids', *map(str, ids)],
                    env=environment(device), cwd=root, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                processes.append((process, log))
            last_count = -1
            while any(process.poll() is None for process, _ in processes):
                completed = len(list((out/'candidates').glob('*/selection.json')))
                if completed != last_count:
                    print(f'Completed candidates: {completed}/{count}; logs: {out}/worker_*.log', flush=True)
                    last_count = completed
                time.sleep(1)
            if any(process.returncode != 0 for process, _ in processes):
                raise RuntimeError(f'A cMLP worker failed. Inspect {out}/worker_*.log and rerun to resume.')
        finally:
            for process, log in processes:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
        device = allocation[0][0]
        subprocess.run([*base, '--device', 'cpu' if device == 'cpu' else 'cuda:0', '--finalize'],
                       env=environment(device), cwd=root, check=True)
    return out


if __name__ == '__main__':
    run()
