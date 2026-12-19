"""Package source and compact frozen inputs for offline remote execution."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from .data import prepare, load
from .run import configuration
from experiments.favorita.data import fingerprint


def build(project, destination):
    project, destination = Path(project).resolve(), Path(destination).resolve()
    config = configuration()
    data = prepare(project, config)
    _, metadata, _ = load(data, config)
    files = list((project/'gse_var').glob('*.py'))
    files += [project/'experiments/__init__.py', project/'experiments/shared.py']
    files += list((project/'experiments/favorita').glob('*.py'))
    files += list((project/'experiments/favorita_varx').glob('*.py'))
    files += [project/'experiments/favorita_varx/config.json',
              project/'experiments/favorita_varx/README.md',
              project/'experiments/favorita_varx/run_tmux.sh',
              project/'pyproject.toml', project/'README.md', data]
    members = {path.relative_to(project).as_posix(): path for path in files}
    members['run_tmux.sh'] = project/'experiments/favorita_varx/run_tmux.sh'
    members['REMOTE_README.md'] = project/'experiments/favorita_varx/README.md'
    payloads = {name: path.read_bytes().replace(b'\r\n', b'\n') if name.endswith('.sh')
                else path.read_bytes() for name, path in members.items()}
    manifest = dict(files={name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()},
                    data=metadata, entrypoint='python -m experiments.favorita_varx.run')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.zip.pending')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, payload in sorted(payloads.items()):
            archive.writestr(name, payload)
        archive.writestr('bundle_manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    temporary.replace(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(build(args.project, args.output or args.project/'results/_bundles/favorita_varx/favorita_varx_remote.zip'))


if __name__ == '__main__':
    main()
