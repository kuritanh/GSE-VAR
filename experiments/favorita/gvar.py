"""Tune GVAR on Favorita, then evaluate the fixed setting on independent seeds."""
import argparse
from contextlib import ExitStack
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

from .seeds import check_environment, study_lock, validation_epochs
from .data import fingerprint, identity, load_npz, save_json, save_npz

import numpy as np
import torch
from ..reference.gvar.senn import SENNGC
from ..shared import write_csv

ROOT = Path(__file__).resolve().parents[2]


def configuration(mode):
    shared = json.loads(Path(__file__).with_name('seeds_config.json').read_text(encoding='utf-8'))
    config = {k: shared[k] for k in ('order', 'tuning_seed', 'seeds', 'check_every',
                                    'early_check_every', 'early_check_until', 'checkpoint_selection')}
    config.update(mode=mode, GVAR=dict(hidden=50, layers=2, epochs=3000, alpha=0.5,
                                      optimizer='Adam', batch_size=228),
                  learning_rates=[0.0001, 0.001], lambdas=[0., 0.01, 0.1, 1., 3.],
                  gammas=[0., 0.01, 0.025])
    if mode == 'smoke':
        config.update(learning_rates=[0.001], lambdas=[0., 0.1], gammas=[0., 0.01],
                      seeds=shared['seeds'][:2])
        config['GVAR']['epochs'] = 3
    return config


def candidates(config):
    grid = itertools.product(config['learning_rates'], config['lambdas'], config['gammas'])
    return [dict(candidate=i, lr=lr, lam=lam, gamma=gamma)
            for i, (lr, lam, gamma) in enumerate(grid)]


def inputs(path, config):
    from .cmlp import prepare
    meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if fingerprint(path) != meta['input_sha256'] or meta['order'] != config['order']:
        raise ValueError('Frozen input checksum or lag order mismatch.')
    data = load_npz(path)
    _, cases = prepare(data, meta)
    for name, n in [('train', 228), ('validation', 61), ('test', 107)]:
        if cases[name]['x'].shape != (n, 7, 12) or cases[name]['y'].shape != (n, 12):
            raise ValueError(f'Unexpected {name} dimensions.')
    return cases, data['names'], meta


def loss_terms(pred, y, coeff, adjacent, alpha):
    # Match the reference lag penalties and unsquared L2 smoothness norm.
    mse = (pred - y).square().mean()
    penalty = ((1 - alpha) * coeff.norm(p=2, dim=1).mean()
               + alpha * coeff.norm(p=1, dim=1).mean())
    smooth = torch.linalg.vector_norm((coeff[1:] - coeff[:-1])[adjacent])
    return mse, penalty, smooth


def fit(folder, profile, seed, config, tensors, adjacent, device, test=None):
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / 'completed.json'
    weights = folder / 'best.npz'
    if done.exists():
        row = json.loads(done.read_text(encoding='utf-8'))
        if (row['seed'] != seed or any(row[k] != v for k, v in profile.items())
                or row['weights_sha256'] != fingerprint(weights)
                or (test is not None and row['evaluation_sha256'] != fingerprint(folder/'evaluation.npz'))):
            raise ValueError(f'Incompatible completed fit: {folder}')
        print('Reused', folder.name, flush=True)
        return row

    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = config['GVAR']
    model = SENNGC(12, config['order'], cfg['hidden'], cfg['layers'], device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=profile['lr'])
    x, y, vx, vy = tensors
    checks = set(validation_epochs(config, 'GVAR'))
    best, history = float('inf'), []
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred, coeff = model(x)
        mse, penalty, smooth = loss_terms(pred, y, coeff, adjacent, cfg['alpha'])
        loss = mse + profile['lam'] * penalty + profile['gamma'] * smooth
        loss.backward()
        optimizer.step()
        if epoch not in checks:
            continue
        model.eval()
        with torch.no_grad():
            val = float((model(vx)[0] - vy).square().mean())
        if not np.isfinite([float(loss.detach()), val]).all():
            raise FloatingPointError(f'Nonfinite loss in {folder}, epoch {epoch}')
        if val < best:
            best, best_epoch = val, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(dict(epoch=epoch, validation_mse=val, best_epoch=best_epoch))
        write_csv(folder/'history.csv', history)
        if epoch == 1 or epoch % 500 == 0 or epoch == cfg['epochs']:
            print(f'{folder.name} epoch={epoch} val={val:.7f} best={best:.7f}', flush=True)

    save_npz(weights, **{k: v.numpy() for k, v in state.items()})
    row = dict(**profile, seed=seed, selected_epoch=best_epoch, validation_mse=best,
               weights_sha256=fingerprint(weights))
    if test is not None:
        model.load_state_dict(state)
        with torch.no_grad():
            preds = model(torch.as_tensor(test['x'], device=device, dtype=torch.float32))[0].cpu().numpy()
        errors = np.square(preds - test['y'])
        save_npz(folder/'evaluation.npz', predictions=preds, observed=test['y'],
                 dates=test['dates'], target_mse=errors.mean(axis=0))
        row.update(test_mse=float(errors.mean()), evaluation_sha256=fingerprint(folder/'evaluation.npz'))
    save_json(done, row)
    return row


def worker(study, phase, jobs, config, cases, device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(device)
    tensors = [torch.as_tensor(cases[part][k], device=device, dtype=torch.float32)
               for part in ('train', 'validation') for k in ('x', 'y')]
    days = cases['train']['dates'].astype('datetime64[D]').astype(np.int64)
    adjacent = torch.as_tensor(np.diff(days) == 1, device=device)
    print('Device:', torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
          'Adjacent pairs:', int(adjacent.sum()), flush=True)
    for job in jobs:
        fit(study/phase/job['folder'], job['profile'], job['seed'], config,
            tensors, adjacent, device, cases['test'] if phase == 'evaluation' else None)


def run_phase(study, phase, jobs, devices, mode, path):
    active = devices[:len(jobs)]
    plan = [jobs[i::len(active)] for i in range(len(active))]
    save_json(study/f'{phase}_workers.json', dict(devices=active, jobs=plan))
    print(phase, len(jobs), 'fits on', active, flush=True)
    processes = []
    with ExitStack() as stack:
        try:
            for i, dev in enumerate(active):
                log = stack.enter_context((study/f'{phase}_{i}.log').open('a', encoding='utf-8'))
                env = dict(os.environ, PYTHONPATH=str(ROOT),
                           CUDA_VISIBLE_DEVICES='' if dev == 'cpu' else dev.split(':')[1])
                cmd = [sys.executable, '-u', '-m', 'experiments.favorita.gvar',
                       '--mode', mode, '--data', str(path), '--study', str(study),
                       '--phase', phase, '--worker', str(i), '--devices',
                       'cpu' if dev == 'cpu' else 'cuda:0']
                processes.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                                  stderr=subprocess.STDOUT))
            for i, process in enumerate(processes):
                if process.wait():
                    raise RuntimeError(f'See {study}/{phase}_{i}.log, then rerun to resume.')
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
    return [json.loads((study/phase/job['folder']/'completed.json').read_text(encoding='utf-8'))
            for job in jobs]


def launch(config, path, meta, names, devices):
    files = [Path(__file__), *[Path(__file__).with_name(n) for n in
                              ('seeds.py', 'cmlp.py', 'data.py')],
             ROOT/'experiments/reference/gvar/senn.py', ROOT/'experiments/shared.py']
    sources = {f.relative_to(ROOT).as_posix(): f.read_text(encoding='utf-8') for f in files}
    spec = dict(config=config, inputs=meta, source_sha256=identity(sources),
                python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                device_type=devices[0].split(':')[0], validation_epochs=validation_epochs(config, 'GVAR'))
    study = ROOT/'results/favorita/gvar'/f"{config['mode']}_{identity(spec)[:16]}"
    study.mkdir(parents=True, exist_ok=True)
    print('Study:', study, flush=True)
    with study_lock(study):
        save_json(study/'manifest.json', spec)
        save_json(study/'source_snapshot.json', sources)
        search = [dict(folder=f"candidate_{p['candidate']:02d}", profile=p, seed=config['tuning_seed'])
                  for p in candidates(config)]
        rows = run_phase(study, 'search', search, devices, config['mode'], path)
        write_csv(study/'validation_candidates.csv', rows)
        best = min(rows, key=lambda r: (r['validation_mse'], r['selected_epoch'], r['candidate']))
        save_json(study/'selection.json', best)
        profile = search[best['candidate']]['profile']
        print('Selected:', profile, flush=True)
        jobs = [dict(folder=f'seed_{s}', profile=profile, seed=s) for s in config['seeds']]
        rows = run_phase(study, 'evaluation', jobs, devices, config['mode'], path)
        write_csv(study/'per_seed_metrics.csv', rows)
        targets = []
        for job in jobs:
            scores = load_npz(study/'evaluation'/job['folder']/'evaluation.npz')['target_mse']
            targets.extend(dict(seed=job['seed'], target=str(n), test_mse=float(v))
                           for n, v in zip(names, scores))
        write_csv(study/'target_metrics.csv', targets)
        values = [r['test_mse'] for r in rows]
        summary = dict(method='GVAR', n_seeds=len(rows), test_mse_mean=float(np.mean(values)),
                       test_mse_sd=float(np.std(values, ddof=0)), standard_deviation_ddof=0)
        write_csv(study/'summary.csv', [summary])
        save_json(study/'completed.json', summary)
        print(summary, flush=True)
        archive = study.with_suffix('.zip')
        pending = archive.with_suffix('.zip.pending')
        with zipfile.ZipFile(pending, 'w', zipfile.ZIP_DEFLATED) as bundle:
            for file in sorted(study.rglob('*')):
                if file.is_file() and file.name != 'RUNNING.lock':
                    bundle.write(file, file.relative_to(study))
        pending.replace(archive)
        print('RESULT_ZIP', archive, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices', nargs='+', default=['cuda:0'])
    parser.add_argument('--mode', choices=['full', 'smoke'], default='full')
    parser.add_argument('--data', type=Path, default=ROOT/'data/favorita/gvar_inputs.npz')
    parser.add_argument('--check-environment', action='store_true')
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--study', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--phase', choices=['search', 'evaluation'], help=argparse.SUPPRESS)
    parser.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = configuration(args.mode)
    if args.check_environment:
        check_environment(args.devices)
        return
    cases, names, meta = inputs(args.data, config)
    if args.check_data:
        print('Samples:', {k: len(v['y']) for k, v in cases.items()},
              'Candidates:', len(candidates(config)), 'Evaluation seeds:', config['seeds'])
    elif args.worker is not None:
        plan = json.loads((args.study/f'{args.phase}_workers.json').read_text(encoding='utf-8'))
        worker(args.study, args.phase, plan['jobs'][args.worker], config, cases, args.devices[0])
    else:
        check_environment(args.devices)
        launch(config, args.data.resolve(), meta, names, args.devices)


if __name__ == '__main__':
    main()

