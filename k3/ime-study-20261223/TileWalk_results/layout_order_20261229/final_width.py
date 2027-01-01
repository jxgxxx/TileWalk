"""K3 only: local efSearch sweep at one Faiss FP32 index budget.

Run `python3 -B final_width.py` next to a completed budget_ladder.py run.
`--phase scan` stops after fixing each winner. `--phase confirm` requires
that frozen selection and measures it twice in opposite orders. Re-running
any stage validates and reuses each completed raw file. No rebuild required.
"""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import budget_ladder as ladder
import equal_cap as cap
from cap_prefetch import sha
from equal_cap import require

OUT = Path(__file__).resolve().parent / 'final_width'
RAW = OUT / 'raw'
BACKENDS = ('faiss', 'row', 'rvv', 'ime')
# All four implementations receive the same grid for a given query block.
# Include both earlier operating widths; Turing has much larger efSearch.
GRIDS = {
    ('sift', 5632): (54, 55, 56, 57),
    ('sift', 6656): (62, 63, 64, 65),
    ('deep', 5632): (58, 59, 60, 61),
    ('deep', 6656): (72, 73, 74, 75, 76, 77),
    ('turing', 9216): (480, 512, 544, 576, 608),
}
PATH_FIELDS = ('base_bytes', 'hits', 'eligible', 'trace_digest', 'answer_digest')
REPLICA_FIELDS = ('membership', 'index_bytes', 'packed_nodes', 'served', 'local_digest')
REPEAT_FIELDS = PATH_FIELDS + REPLICA_FIELDS + ('matrix_rows', 'cap_bytes')


def freeze_design():
    require((ladder.OUT / 'COMPLETE').is_file(), 'need completed budget_ladder')
    require(sha(ladder.PROBE) == (ladder.BUILD / 'probe.sha256').read_text().strip(), 'probe changed')
    manifests = [cap.OUT / 'design.json', ladder.OUT / 'design.json']
    for manifest in manifests:
        original = json.loads(manifest.read_text())
        for name, info in original.get('files', {}).items():
            path = Path(name)
            stat = path.stat()
            require([str(path.resolve()), stat.st_size, stat.st_mtime_ns] == info, 'input changed', name)
        for name, expected in original['sha256'].items():
            require(sha(Path(name)) == expected, 'driver changed', name)
    files = manifests + [Path(__file__).resolve(), ladder.PROBE, cap.EXTERNAL / 'standard', ladder.OUT / 'runs.csv']
    design = dict(grids=[(ds, start + 128, widths) for (ds, start), widths in GRIDS.items()],
                  backends=BACKENDS, scan_seed=cap.SEEDS[0], confirm_seeds=cap.SEEDS[1:],
                  cpu=8, queries=384, targets_pct={'sift': 96, 'deep': 96, 'turing': 95},
                  selection='Maximize QPS among tested widths meeting the target. Break exact ties by lower ef.',
                  reporting='Paired confirmation timing only. Same queries with new permutations; no reselection.',
                  sha256={str(f): sha(f) for f in files})
    ladder.freeze(OUT / 'design.json', json.dumps(design, indent=2, sort_keys=True).encode())
    with (ladder.OUT / 'runs.csv').open(newline='') as stream:
        return {(r['dataset'], int(r['first']), r['backend']): r for r in csv.DictReader(stream)
                if r['variant'] in ('faiss', 'row', 'rvv10', 'ime10') and int(r['seed']) == cap.SEEDS[0]}


def check_fields(a, b, fields):
    for key in fields:
        require(str(a[key]) == str(b[key]), 'workload mismatch', a['raw'], b['raw'], key)


def measure(controls, point, backend, ef, trial, position, reference):
    ds, start, encoding, rerank = point[:4]
    inputs = controls.replay / 'inputs' / ds
    graph = inputs / 'graph.faiss'
    limit = graph.stat().st_size
    seed = cap.SEEDS[trial - 1]
    path = RAW / f'{ds}-{start + 128}-{backend}-ef{ef}-seed{seed}.csv'
    temp = path.with_suffix('.part')
    if backend == 'faiss':
        encoding, rerank = 'faiss', 0
    if not path.exists():
        marker = OUT / ('SCANNED' if trial == 1 else 'COMPLETE')
        require(not marker.exists(), 'missing raw file from completed phase', path)
        if backend == 'faiss':
            driver, method = cap.EXTERNAL / 'standard', 'faiss_fp32'
            env = dict(controls.configured, LABEL=backend, SLAB='0')
        else:
            driver = ladder.PROBE
            method = 'rvv_row_inline' + (f'@{rerank}' if rerank else '')
            env = dict(controls.configured, ENCODING=encoding, LABEL=backend, SLAB='1', FAISS_TENTHS='10')
        args = [controls.root / 'build/ai_exec', driver, 'serve', controls.external.settings[ds][0],
                graph, inputs / 'query.fvecs', cap.EXTERNAL / f'{ds}-{start}', start, method, seed, 'measure', ef]
        with temp.open('w') as out, path.with_suffix('.err').open('w') as err:
            subprocess.run(list(map(str, args)), stdout=out, stderr=err, env=env, check=True)
    source = path if path.exists() else temp
    # The original parser validates all three latency passes and the trace separately.
    with source.open(newline='') as stream:
        hits = sum(int(r[6]) for r in csv.reader(stream) if r[0] == 'lat' and r[2] == '0')
    protocol = (ds, start, encoding, rerank, ef, hits)
    record = cap.read_process(source, protocol, backend, limit, trial, position)
    if int(reference['ef']) == ef:
        check_fields(record, reference, REPEAT_FIELDS)
    target = 95 if ds == 'turing' else 96
    minimum = (target * 3840 + 99) // 100
    record.update(raw=path.name, target_pct=target, minimum_hits=minimum, meets_target=int(hits >= minimum))
    if source == temp:
        temp.replace(path)
    return record


def scan(controls, references):
    runs, selected = [], []
    total = len(BACKENDS) * sum(map(len, GRIDS.values()))
    for i, point in enumerate(cap.POINTS):
        ds, start = point[:2]
        grid = GRIDS[ds, start]
        require(point[4] in grid and cap.REFERENCES[ds, start]['faiss'][0] in grid, 'missing original width')
        candidates = {b: [] for b in BACKENDS}
        for j, ef in enumerate(grid):
            offset = (i + j) % len(BACKENDS)
            order = BACKENDS[offset:] + BACKENDS[:offset]
            records = {}
            for pos, backend in enumerate(order, 1):
                ref = references[ds, start + 128, backend]
                row = measure(controls, point, backend, ef, 1, pos, ref)
                records[backend] = row
                runs.append(row)
                if row['meets_target']:
                    candidates[backend].append(row)
                print(time.ctime(), 'scan', len(runs), '/', total, row['raw'], row['hits'], round(row['qps'], 2), flush=True)
            for backend in ('rvv', 'ime'):
                check_fields(records['row'], records[backend], PATH_FIELDS)
            check_fields(records['rvv'], records['ime'], REPLICA_FIELDS)
            if not (OUT / 'SCANNED').exists():
                cap.save_csv(OUT / 'scan.csv', runs)
        for backend, valid in candidates.items():
            require(valid, 'no qualifying width', ds, start, backend)
            selected.append(max(valid, key=lambda r: (r['qps'], -r['ef'])))
    require(len(runs) == total and len(selected) == 20, 'incomplete scan')
    if (OUT / 'SCANNED').exists():
        with (OUT / 'selected.csv').open(newline='') as stream:
            saved = list(csv.DictReader(stream))
        require(saved == [{k: str(v) for k, v in r.items()} for r in selected], 'frozen selection changed')
    else:
        cap.save_csv(OUT / 'selected.csv', selected)
    ladder.freeze(OUT / 'SCANNED', f'{total} scan processes, 20 choices, seed 17\n'.encode())
    print('SCANNED', [(r['dataset'], r['first'], r['backend'], r['ef']) for r in selected], flush=True)
    return {(r['dataset'], r['first'], r['backend']): r for r in selected}


def compare(group):
    for left, right in itertools.combinations(BACKENDS, 2):
        a, b = group[left], group[right]
        same_width = a['ef'] == b['ef']
        if left != 'faiss' and same_width:
            check_fields(a, b, PATH_FIELDS)
        if left == 'rvv':
            check_fields(a, b, ('membership', 'index_bytes', 'packed_nodes'))
        result = {k: b[k] for k in ('dataset', 'first', 'last', 'trial', 'seed', 'target_pct', 'cap_bytes')}
        result.update(baseline=left, variant=right, same_width=int(same_width),
                      matched_trace=int(left != 'faiss' and same_width),
                      qps_gain_pct=100 * (b['qps'] / a['qps'] - 1),
                      p95_drop_pct=100 * (1 - b['p95_us'] / a['p95_us']))
        for key in ('ef', 'qps', 'p95_us', 'recall_pct', 'hits', 'index_bytes', 'rss_kib'):
            result['baseline_' + key] = a[key]
            result['variant_' + key] = b[key]
        yield result


def confirm(controls, selected):
    runs, pairs = [], []
    for trial in (2, 3):
        for i, point in enumerate(cap.POINTS):
            ds, start = point[:2]
            order = BACKENDS if (i + trial) % 2 == 0 else BACKENDS[::-1]
            group = {}
            for pos, backend in enumerate(order, 1):
                choice = selected[ds, start + 128, backend]
                row = measure(controls, point, backend, choice['ef'], trial, pos, choice)
                group[backend] = row
                runs.append(row)
                print(time.ctime(), 'confirm', len(runs), '/ 40', row['raw'], round(row['qps'], 2), flush=True)
            pairs.extend(compare(group))
            if not (OUT / 'COMPLETE').exists():
                cap.save_csv(OUT / 'runs.csv', runs)
                cap.save_csv(OUT / 'pairs.csv', pairs)
                cap.save_csv(OUT / 'summary.csv', list(cap.summarize(pairs)))
    require(len(runs) == 40 and len(pairs) == 60, 'incomplete confirmation')
    ladder.freeze(OUT / 'COMPLETE', b'40 confirmation runs, seeds 29 and 43, 60 paired contrasts\n')
    print('COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('scan', 'confirm', 'all'), default='all')
    args = parser.parse_args()
    require(platform.machine() == 'riscv64' and 'SpacemiT K3' in Path('/proc/device-tree/model').read_text(), 'K3 only')
    import fcntl
    sys.path.insert(0, str(cap.EXTERNAL))
    import controls
    require(controls.work == cap.EXTERNAL, 'unexpected external driver')
    print('Waiting for CPU 8', flush=True)
    with (controls.study / 'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        RAW.mkdir(parents=True, exist_ok=True)
        if args.phase == 'confirm':
            require((OUT / 'SCANNED').exists(), 'run --phase scan first')
        references = freeze_design()
        selected = scan(controls, references)
        if args.phase != 'scan':
            confirm(controls, selected)


if __name__ == '__main__':
    main()
