"""Shared packaging for Favorita remote experiments."""

import hashlib
import json
import zipfile


def pack(project, output, inputs, launcher, entrypoint, *, extra_files=(), **metadata):
    """Write source, frozen data and a checksum manifest as one portable ZIP."""
    files = [*sorted((project / 'gse_var').glob('*.py')),
             project / 'experiments/__init__.py', project / 'experiments/shared.py',
             *sorted((project / 'experiments/favorita').glob('*.py')),
             project / 'experiments/favorita/config.json',
             project / 'experiments/favorita/seeds_config.json',
             project / 'pyproject.toml', project / 'README.md', inputs, inputs.with_suffix('.json'),
             *[project / name for name in extra_files]]
    members = {path.relative_to(project).as_posix(): path.read_bytes() for path in files}
    members['run_tmux.sh'] = (project / f'experiments/favorita/run_{launcher}_tmux.sh').read_bytes().replace(b'\r\n', b'\n')
    members['REMOTE_README.md'] = (project / 'experiments/favorita/README.md').read_bytes()
    manifest = dict(entrypoint=f'python -m experiments.favorita.{entrypoint}', **metadata,
                    files={name: hashlib.sha256(value).hexdigest() for name, value in members.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.zip.pending')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, value in sorted(members.items()):
            archive.writestr(name, value)
        archive.writestr('bundle_manifest.json', json.dumps(manifest, indent=2))
    temporary.replace(output)
    return output
