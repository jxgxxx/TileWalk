"""Download verified release assets. Use the release page for a browser download."""
import argparse
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = 'pvldb-v20-20270101'
BASE = f'https://github.com/jxgxxx/TileWalk/releases/download/{TAG}/'


def fetch(cache, dest, name, expected):
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / name
    if not file.exists():
        print('Downloading', name, flush=True)
        temp = file.with_suffix('.partial')
        with urllib.request.urlopen(BASE + name, timeout=180) as response, temp.open('wb') as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
        file = temp
    with file.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch: {file}')
    if file.name != name:
        file = file.replace(cache / name)
    dest.mkdir(exist_ok=True, parents=True)
    with tarfile.open(file) as tar:
        for member in tar:
            path = Path(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts:
                raise ValueError(member.name)
            if path.parts[0] not in ('graphs', 'records', 'inputs'):
                raise ValueError(member.name)
            output = dest / path
            if not output.resolve().is_relative_to(dest.resolve()):
                raise ValueError(member.name)
            output.parent.mkdir(exist_ok=True, parents=True)
            partial = output.with_name(output.name + '.extracting')
            with tar.extractfile(member) as stream, partial.open('wb') as target:
                shutil.copyfileobj(stream, target, 1024 * 1024)
            partial.replace(output)
    print('Verified and extracted', name, flush=True)


def main():
    entries = (ROOT / 'SHA256SUMS').read_text().splitlines()
    files = {name.removesuffix('.tar.gz'): (name, sha) for sha, name in map(str.split, entries)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundles', nargs='+', choices=['all', *files])
    parser.add_argument('--cache', type=Path, default=ROOT / 'cache')
    parser.add_argument('--dest', type=Path, default=ROOT)
    args = parser.parse_args()
    for key in (files if 'all' in args.bundles else args.bundles):
        fetch(args.cache, args.dest, *files[key])


if __name__ == '__main__':
    main()
