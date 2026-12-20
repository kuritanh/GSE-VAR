"""Package the Favorita GVAR prediction experiment for remote execution."""
import argparse
from pathlib import Path

from .bundle import pack
from .data import fingerprint, save_json, save_npz
from .seeds import configuration, load_inputs


def build(project, output):
    project = Path(project).resolve()
    source = project/'data/favorita/fixed_seed_inputs.npz'
    if not source.exists():
        from .seed_bundle import prepare
        source = prepare(project)
    config = configuration()
    arrays, meta, _, cases = load_inputs(source, config)
    dest = source.with_name('gvar_inputs.npz')
    keys = ('z', 'known', 'train', 'training_samples', 'validation_indices', 'test_indices',
            'dates', 'names')
    save_npz(dest, **{k: arrays[k] for k in keys})
    save_json(dest.with_suffix('.json'), dict(order=config['order'], input_sha256=fingerprint(dest),
              source_sha256=meta['input_sha256'], samples={k: len(v['y']) for k, v in cases.items()}))
    return pack(project, Path(output).resolve(), dest, 'gvar', 'gvar',
                extra_files=['experiments/reference/__init__.py', 'experiments/reference/README.md',
                             'experiments/reference/gvar/__init__.py', 'experiments/reference/gvar/senn.py'],
                methods=['GVAR'], search_fits=30, evaluation_fits=5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(build(args.project, args.output or args.project/'results/_bundles/favorita/favorita_gvar_remote.zip'))

