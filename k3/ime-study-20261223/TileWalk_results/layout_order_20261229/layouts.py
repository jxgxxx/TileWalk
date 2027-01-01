"""4B layout-by-admission experiment. Run only in a new sibling of supplement_20261228 on K3."""
import csv
import fcntl
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent
BASE = WORK.parent
PREVIOUS = BASE / 'supplement_20261228'
sys.path.insert(0, str(PREVIOUS))
import run_supplement as hw

hw.WORK = WORK
BLOCKS = (3456, 3072, 4608)
TAGS = ('W', 'S', 'C', 'Wd', 'Sd', 'Cd')
# The reverse order in each block cancels first/last bias. Each column visits all six positions.
ORDERS = [('W', 'Sd', 'C', 'Wd', 'S', 'Cd'),
          ('Sd', 'C', 'W', 'Cd', 'Wd', 'S'),
          ('C', 'W', 'Sd', 'S', 'Cd', 'Wd')]


def check(condition, *details):
    if not condition:
        raise RuntimeError(str(details))


def freeze(path, data):
    if path.exists():
        check(path.read_bytes() == data, 'existing file differs', path)
    else:
        temp = path.with_suffix(path.suffix + '.new')
        temp.write_bytes(data)
        temp.replace(path)


def get_lock():
    check(platform.machine() == 'riscv64' and hw.BASE == BASE, 'requires the original K3 work tree')
    check('SpacemiT K3' in Path('/proc/device-tree/model').read_text(), 'wrong device')
    handle = hw.LOCK.open('a')
    fcntl.flock(handle, fcntl.LOCK_EX)
    for folder in ['plan', 'assets', 'raw', 'logs', 'trace', 'tables', 'checks']:
        (WORK / folder).mkdir(exist_ok=True)
    return handle


def allocate(degree, order, capacity):
    whole = bytearray(len(degree))
    same = bytearray(len(degree))
    compact = bytearray(len(degree))
    free_w = free_c = capacity
    for node in order:
        d = degree[node]
        if not d:
            continue
        group = ((d + 7) // 8) * 8
        if group <= free_w:
            whole[node] = group
            same[node] = d
            free_w -= group
        if d <= free_c:
            compact[node] = d
            free_c -= d
        if not free_w and not free_c:
            break
    return whole, same, compact


def prepare(dataset):
    graph = dataset + '-16'
    dim, ef = hw.DATASETS[dataset]
    prefix = graph + '-4-'
    for start in BLOCKS:
        assets = (PREVIOUS if start == 3456 else BASE) / 'assets' / f'{graph}-{start}'
        for name in ('query.fvecs', 'graph.faiss', 'rerank.fp16', 'rows', 'truth.ids'):
            check((assets / name).is_file(), assets, name)
        hw.link_file(assets, WORK / 'assets' / assets.name)
    with (BASE / 'admission.csv').open() as src:
        base_size = int(next(row['base_bytes'] for row in csv.DictReader(src)
                             if row['graph'] == graph and row['budget'] == '4' and row['variant'] == 'C'))
    stats_path = BASE / 'plan' / (graph + '-vertices.bin')
    rank_path = BASE / 'plan' / (graph + '-eligible.ranking')
    stats = memoryview(stats_path.read_bytes()).cast('I')
    rank = memoryview(rank_path.read_bytes()).cast('I')
    n = len(rank)
    check(len(stats) == 4*n and n == (2000000 if dataset == 'turing' else 1000000), dataset, n)
    degree = bytes(stats[::4].tolist())
    weights = stats[2::4]
    positive = [i for i in rank if weights[i] > 0]
    zeros = sorted((i for i in range(n) if degree[i] and not weights[i]), key=lambda i: (-degree[i], i))
    check(all(rank[i] == x for i, x in enumerate(positive)), 'positive prefix', graph)
    capacity = (3 * base_size - 4 * (n + 1) - 256) // (dim + 16)
    original = allocate(degree, rank, capacity)
    revised = allocate(degree, positive + zeros, capacity)
    for before, after in zip(original, revised):
        check(all(before[i] == after[i] for i in positive), graph, 'positive membership changed')
    rows = []
    for variant, widths in zip(TAGS, original + revised):
        target = WORK / 'plan' / (prefix + variant)
        expected = base_size + 4 * (n + 1) + 128 * (1 + (sum(widths) * (dim + 16) + 127) // 128)
        check(expected <= base_size * 4, 'cap', graph, variant)
        saved = None
        if variant in ('W', 'S', 'C'):
            saved = BASE / 'plan' / (prefix + variant)
        elif variant == 'Cd':
            saved = PREVIOUS / 'plan' / (prefix + 'Zdegree')
        elif widths == original[TAGS.index(variant) - 3]:
            saved = BASE / 'plan' / (prefix + variant[0])
        if saved:
            check(saved.with_suffix('.widths').read_bytes() == widths, 'reconstruction mismatch', graph, variant)
            for suffix in ['.widths', '.payload']:
                hw.link_file(saved.with_suffix(suffix), target.with_suffix(suffix))
        else:
            freeze(target.with_suffix('.widths'), widths)
            check(not target.with_suffix('.payload').is_symlink(), 'unsafe build target', target)
            _, built = hw.benchmark(dataset, 4, variant, 3072, 'build', 419, f'{dataset}-build-{variant}')
            check(built['index_bytes'] == expected, 'build size', variant)
        payload = target.with_suffix('.payload')
        check(payload.stat().st_size == expected - base_size - 4*(n+1), 'payload length', variant)
        members = n - widths.count(0)
        positives = sum(bool(widths[i]) for i in positive)
        rows.append(dict(dataset=dataset, variant=variant, ef=ef, base_bytes=base_size, index_bytes=expected,
                         cap_bytes=4*base_size, capacity_rows=capacity, stored_rows=sum(widths), members=members,
                         all_positive=len(positive), positive=positives, zero=members-positives,
                         padding_rows=sum(widths)-sum(d for d, w in zip(degree,widths) if w),
                         width_sha256=hashlib.sha256(widths).hexdigest(), payload=str(payload.resolve()),
                         payload_mtime=payload.stat().st_mtime_ns, payload_inode=payload.stat().st_ino))
        print(hw.utc_now(), dataset, variant, members, 'members', positives, 'positive', expected, 'bytes', flush=True)
    hw.save_csv(WORK / 'checks' / f'{dataset}-plan.csv', rows)


def main():
    with get_lock():
        fingerprint = {str(p): hw.sha256(p) for p in [Path(__file__), BASE / 'build/bench', BASE / 'scripts/study.inc', Path(hw.__file__)]}
        check(fingerprint[str(BASE / 'build/bench')] == '7dd7aa96a8a97f9b2833e9e5aacee43216e6063ac1d8714750bc46725c14ee34', 'bench version')
        config = dict(files=fingerprint, training=[0,2047], dataset_parameters=hw.DATASETS, starts=BLOCKS,
                      rounds_per_block=2, orders=ORDERS, cap_B=4, baseline_seed=42, primary='Cd vs Wd',
                      block_usage='recheck previously measured query ranges; 384 queries per block')
        freeze(WORK / 'design.json', json.dumps(config, indent=2).encode())
        for dataset in hw.DATASETS:
            prepare(dataset)
        (WORK / 'PREPARED').write_text(hw.utc_now())


if __name__ == '__main__':
    main()