"""Verify placements, request counts, raw-file links and the original paired protocols."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import struct
import sys
from pathlib import Path
from reproduce import read, save, require, ROOT, DATA

STUDY = Path('ime-study-20261223/TileWalk_results')
LAYOUT = STUDY / 'layout_order_20261229'


def verify_links(records):
    paths = defaultdict(list)
    for file in records.rglob('*.csv'):
        paths[file.name].append(file)
    seen = set()
    for file in DATA.rglob('*.csv'):
        for row in read(file):
            if 'raw_sha256' not in row or row['raw_sha256'] in seen:
                continue
            name = Path(row['raw']).name
            require(any(hashlib.sha256(f.read_bytes()).hexdigest() == row['raw_sha256']
                        for f in paths[name]), (file, name))
            seen.add(row['raw_sha256'])
    print('Distinct linked raw CSV hashes verified:', len(seen))


def allocation(degree, ranking, rows):
    whole = bytearray(len(degree))
    same = bytearray(len(degree))
    compact = bytearray(len(degree))
    whole_left = compact_left = rows
    for v in ranking:
        d = degree[v]
        aligned = ((d + 7) // 8) * 8
        if aligned <= whole_left:
            whole[v] = aligned
            same[v] = d
            whole_left -= aligned
        if d <= compact_left:
            compact[v] = d
            compact_left -= d
    return whole, same, compact


def placements(records, plans):
    require(sys.byteorder == 'little', 'Use a little-endian host for binary traces')
    changes = []
    for ds, dim in [('sift', 128), ('deep', 96), ('turing', 128)]:
        prefix = ds + '-16-'
        folder = records / STUDY / 'plan'
        stats = memoryview((folder / (prefix + 'vertices.bin')).read_bytes()).cast('I')
        order = memoryview((folder / (prefix + 'eligible.ranking')).read_bytes()).cast('I')
        degree = bytes(stats[::4].tolist())
        weight = stats[2::4]
        positive = [v for v in order if weight[v]]
        zero = sorted((v for v, d in enumerate(degree) if d and not weight[v]),
                      key=lambda v: (-degree[v], v))
        base = int(read(records / LAYOUT / 'checks' / (ds + '-plan.csv'))[0]['base_bytes'])
        room = (3 * base - 4 * (len(degree) + 1) - 256) // (dim + 16)
        for ranking, suffix, directory in [(order, '', folder), (positive + zero, 'd', plans)]:
            for tag, result in zip('WSC', allocation(degree, ranking, room)):
                file = directory / f'{prefix}4-{tag}{suffix}.widths'
                require(result == file.read_bytes(), file)
        car = (folder / (prefix + '4-C.widths')).read_bytes()
        by_degree = (folder / (prefix + '4-degree.widths')).read_bytes()
        trace = records / STUDY / 'trace' / (prefix + '3072-trace-C-4.bin')
        total = positive_change = zero_change = 0
        for query, v, mask in struct.iter_unpack('<IIQ', trace.read_bytes()):
            require(3200 <= query < 3584, trace)
            count = mask.bit_count()
            total += count
            diff = count * (bool(by_degree[v]) - bool(car[v]))
            if weight[v]:
                positive_change += diff
            else:
                zero_change += diff
        changes.append(dict(graph=ds + '-16', positive=positive_change, zero=zero_change,
                            coverage_pp=100 * (positive_change + zero_change) / total))
    save('table3_from_masks.csv', changes)
    from reproduce import table3, OUT
    table3()
    require(read(OUT / 'table3_from_masks.csv') == read(OUT / 'table3.csv'), 'Table 3 mismatch')
    print('Verified 18 width arrays and Table 3 from slot masks.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Directory containing records/ and inputs/')
    root = parser.parse_args().root
    records = root / 'records'
    verify_links(records)
    placements(records, root / 'inputs/plan')
    script = ROOT / 'k3' / LAYOUT / 'final_validate.py'
    spec = importlib.util.spec_from_file_location('protocol', script)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    protocol.ROOT = records / LAYOUT
    protocol.validate_triplet()
    protocol.validate_width(False)
    print('The historical width validation above uses the first two timing rounds.')
    print('For all five rounds use scripts/reproduce.py --records records')


if __name__ == '__main__':
    main()
