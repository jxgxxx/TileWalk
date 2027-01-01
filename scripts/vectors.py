"""Convert source vectors to the little-endian fvecs prefixes consumed by the K3 programs."""
import argparse
import hashlib
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Input dimension, stored dimension, number of base vectors, query count
SHAPES = {'sift': (128, 128, 1_000_000, 10_000), 'deep': (96, 96, 1_000_000, 10_000),
          'turing': (100, 128, 2_000_000, 10_000), 'gist': (960, 960, 1_000_000, 1000)}


def digest(file):
    h = hashlib.sha256()
    with file.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check(dataset, key, file):
    lines = (ROOT / 'k3/INPUTS.sha256').read_text().splitlines()
    hashes = {name: value for value, name in map(str.split, lines)}
    if dataset == 'gist':
        lines = (ROOT / 'measurements/final/gist1m/assets.sha256').read_text().splitlines()
        hashes['gist/graph.faiss'] = dict((name, val) for val, name in map(str.split, lines))['fp32.faiss']
    expected = hashes.get(f'{dataset}/{key}')
    actual = digest(file)
    print(actual, file)
    if expected and expected != actual:
        raise ValueError(f'{dataset}/{key} differs from the measured data')


def convert(source, target, count, d, width):
    temporary = target.with_suffix('.partial')
    binary = source.suffix == '.fbin'
    with source.open('rb') as f, temporary.open('xb') as out:
        if binary:
            total, dim = struct.unpack('<II', f.read(8))
            if total < count or dim != d:
                raise ValueError('Unexpected fbin header')
        prefix = struct.pack('<I', width)
        for row in range(count):
            dim = d if binary else struct.unpack('<I', f.read(4))[0]
            if dim not in (d, width):
                raise ValueError(f'Dimension mismatch at row {row}')
            vec = f.read(4 * dim)
            if len(vec) != 4 * dim:
                raise ValueError(f'Truncated vector {row}')
            out.write(prefix + vec + bytes(4 * (width - dim)))
    temporary.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=SHAPES)
    parser.add_argument('base', type=Path)
    parser.add_argument('query', type=Path)
    args = parser.parse_args()
    dest = ROOT / 'work' / args.dataset
    dest.mkdir(exist_ok=True, parents=True)
    d, width, n, queries = SHAPES[args.dataset]
    convert(args.base, dest / 'base.fvecs', n, d, width)
    convert(args.query, dest / 'query.fvecs', queries, d, width)
    check(args.dataset, 'query.fvecs', dest / 'query.fvecs')
