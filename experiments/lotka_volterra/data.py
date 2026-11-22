"""Verified publication inputs and independent pilot simulations."""
from pathlib import Path
import hashlib
import json
import urllib.request

import numpy as np

from ..reference.gvar.multiple_lotka_volterra import MultiLotkaVolterra
from ..shared import digest, read_npz, write_npz


def source_manifest():
    return json.loads(Path(__file__).with_name('source_manifest.json').read_text(encoding='utf-8'))


def signed_structure(truth):
    """Matrices are [target, source]; prey precede predators."""
    truth = np.asarray(truth, dtype=np.int8)
    p = len(truth) // 2
    signed = truth.copy()
    signed[:p, p:] *= -1
    signed[p:, p:] *= -1
    return signed


def published(project, download=True):
    manifest = source_manifest()
    folder = Path(project) / 'data/lotka_volterra/published'
    folder.mkdir(parents=True, exist_ok=True)
    for name, entry in manifest['files'].items():
        path = folder / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f'{path}; run the prepare command first.')
            url = f"https://raw.githubusercontent.com/i6092467/GVAR/{manifest['commit']}/{entry['path']}"
            with urllib.request.urlopen(url, timeout=90) as response:
                contents = response.read()
            if hashlib.sha256(contents).hexdigest() != entry['sha256']:
                raise ValueError(f'Publication download checksum mismatch: {name}')
            temporary = path.with_suffix('.pending')
            temporary.write_bytes(contents)
            temporary.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Publication file checksum mismatch: {path}')
    cases = []
    for replicate in range(5):
        z = np.loadtxt(folder / f'lotka-volterra_data_r_{replicate}.csv')
        truth = np.loadtxt(folder / f'lotka-volterra_struct_r_{replicate}.csv').astype(np.int8)
        if z.shape != (2000, 20) or truth.shape != (20, 20) or not np.isfinite(z).all():
            raise ValueError('Unexpected publication array shape or nonfinite observations.')
        if not np.isin(truth, [0, 1]).all() or (truth.sum() != 60):
            raise ValueError('Unexpected publication support: expected 40 cross-species and 20 self edges.')
        np.testing.assert_allclose(z.mean(0), 0, atol=1e-12)
        np.testing.assert_allclose(z.std(0), 1, atol=1e-12)
        cases.append(dict(train=z, truth=truth, truth_signed=signed_structure(truth)))
    return cases


def generate(seed, length=2000):
    """Fixed author RK4 generator; normalize exactly as run_grid_search.py."""
    generator = MultiLotkaVolterra(p=10, d=2, alpha=1.1, beta=.2, gamma=1.1, delta=.2, sigma=.1)
    series, truth, signed = generator.simulate(t=10*length, dt=.01, downsample_factor=10, seed=seed)
    raw = series[0]
    z = raw.copy()
    for j in range(z.shape[1]):
        z[:, j] = (z[:, j] - np.mean(z[:, j])) / np.std(z[:, j])
    if not np.isfinite(z).all():
        raise FloatingPointError(f'Nonfinite pilot series: seed={seed}')
    return dict(train=z, raw=raw, truth=truth.astype(np.int8), truth_signed=signed.astype(np.int8))


def prepare(project, config, download=True):
    """Cache immutable inputs independently of training devices and workers."""
    published_cases = published(project, download=download)
    generator_sha = hashlib.sha256(Path(__file__).parents[1].joinpath(
        'reference/gvar/multiple_lotka_volterra.py').read_bytes()).hexdigest()
    identity = digest(dict(mode=config['mode'], pilot_seeds=config['pilot_seeds'],
                           length=config['length'], generator_sha=generator_sha,
                           published=source_manifest()['files']))[:16]
    folder = Path(project) / 'data/lotka_volterra/prepared' / identity
    folder.mkdir(parents=True, exist_ok=True)
    for replicate in config['main_replicates']:
        path = folder / f'main_{replicate}.npz'
        if not path.exists():
            case = published_cases[replicate]
            z = case['train'][:config['length']].copy()
            write_npz(path, **dict(case, train=z))
    for seed in config['pilot_seeds']:
        path = folder / f'pilot_{seed}.npz'
        if not path.exists():
            write_npz(path, **generate(seed, config['length']))
    # Reading the cache also checks that no object arrays were serialized.
    for path in folder.glob('*.npz'):
        read_npz(path)
    return folder
