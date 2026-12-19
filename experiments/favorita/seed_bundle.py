"""Freeze publication inputs and package the fixed-setting seed evaluation."""

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from .bundle import pack
from .data import fingerprint, save_json, save_npz


def read_arrays(archive, name):
    """Read a named NPZ without extracting archive paths."""
    with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as values:
        return {key: values[key].copy() for key in values.files}


def prepare(project, cmlp_results=None):
    """Freeze the published input arrays and the deterministic linear reference."""
    project = Path(project)
    original = project / 'results/favorita/base/11_Favorita.zip'
    cmlp = Path(cmlp_results) if cmlp_results else project / (
        'results/favorita/cmlp/full_03557bfa19021050.zip')
    config = json.loads(Path(__file__).with_name('seeds_config.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(original) as archive:
        arrays = read_arrays(archive, 'original_runs/GSE-DisARM/data.npz')
        linear = read_arrays(archive, 'Linear-SGL_evaluation.npz')
        selected = json.loads(archive.read('GSE-DisARM_selection.json'))
        linear_selection = json.loads(archive.read('Linear-SGL_selection.json'))
    with zipfile.ZipFile(cmlp) as archive:
        cmlp_selection = json.loads(archive.read('selection.json'))
        cmlp_manifest = json.loads(archive.read('manifest.json'))
        cmlp_data = read_arrays(archive, 'data.npz')
    for key in ('z', 'raw', 'dates', 'names', 'train', 'known', 'validation_indices', 'test_indices'):
        np.testing.assert_array_equal(arrays[key], cmlp_data[key])
    profile = config['GSE-VAR']
    assert selected['epoch'] <= profile['epochs']
    for key in ('hidden', 'layers', 'lr', 'gate_lr', 'budget', 'smooth', 'decay', 'probability_init'):
        assert selected['profile'][key] == profile[key], key
    assert cmlp_manifest['config']['epochs'] == config['cMLP']['epochs']
    for key, published in [('hidden', 'hidden'), ('lr', 'learning_rate'),
                           ('lambda_ngc', 'lambda_ngc'), ('ridge', 'ridge'), ('order', 'order')]:
        value = config[key] if key == 'order' else config['cMLP'][key]
        assert value == cmlp_selection[published], key
    test = arrays['test_indices']
    np.testing.assert_array_equal(linear['observed'], arrays['z'][test])
    np.testing.assert_array_equal(linear['dates'], arrays['dates'][test])
    for key in ('predictions', 'observed', 'gate', 'dates'):
        arrays['linear__' + key] = linear[key]
    metadata = dict(schema=1, order=config['order'],
                    sources={original.name: fingerprint(original), cmlp.name: fingerprint(cmlp)},
                    hyperparameter_selections={'GSE-VAR': selected, 'cMLP': cmlp_selection,
                                            'Linear-SGL': linear_selection})
    destination = project / 'data/favorita/fixed_seed_inputs.npz'
    save_npz(destination, **arrays)
    save_json(destination.with_suffix('.json'), dict(metadata, input_sha256=fingerprint(destination)))
    return destination


def build(project, destination, cmlp_results=None):
    """Build a self-contained source bundle with compact, checksum-verified inputs."""
    project, destination = Path(project).resolve(), Path(destination).resolve()
    data = prepare(project, cmlp_results)
    return pack(project, destination, data, 'seeds', 'seeds')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cmlp-results', type=Path, help='Completed cMLP search result ZIP.')
    args = parser.parse_args()
    print(build(args.project, args.output or args.project / 'results/_bundles/favorita/favorita_seeds_remote.zip', args.cmlp_results))


if __name__ == '__main__':
    main()
