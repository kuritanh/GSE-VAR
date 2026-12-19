"""Package the full cMLP search with frozen publication data."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from .bundle import pack


def build(project, output):
    """Create a portable cMLP-only bundle with the original input bytes."""
    project, output = Path(project).resolve(), Path(output).resolve()
    source = project / 'results/favorita/cmlp/full_756d4410363d9050.zip'
    with zipfile.ZipFile(source) as archive:
        data = archive.read('data.npz')
        metadata = archive.read('data_metadata.json')
    if hashlib.sha256(data).hexdigest() != json.loads(metadata)['input_sha256']:
        raise ValueError('Publication input checksum mismatch.')
    inputs = project / 'data/favorita/cmlp_recheck_inputs.npz'
    inputs.parent.mkdir(parents=True, exist_ok=True)
    inputs.write_bytes(data)
    inputs.with_suffix('.json').write_bytes(metadata)
    return pack(project, output, inputs, 'cmlp', 'cmlp_parallel',
                epochs=10000, seed=42, fits=20, methods=['cMLP'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(build(args.project, args.output or args.project / 'results/_bundles/favorita/favorita_cmlp_remote.zip'))


if __name__ == '__main__':
    main()
