"""Audit downloaded K3 measurements without importing or running either benchmark.

Run `python -B final_validate.py triplet`, `... scan`, `... width`, or `... all`.
The scan check only requires the selection stage. The width check also requires
both confirmation trials. All input paths are relative to this file.
"""
import argparse
import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
N = 384
TRIALS = range(3)
FIRST = (3584, 3200, 4736, 5760, 6784, 9344)
LAYOUTS = ('Wd', 'Sd', 'Cd')
SYSTEMS = ('faiss', 'row', 'rvv', 'ime')
DATASETS = {'sift': (128, 64), 'deep': (96, 80), 'turing': (128, 640)}
FAISS_BYTES = {'sift': 656258362, 'deep': 528258362, 'turing': 1312553914}
GRID = {
    ('sift', 5760): [54, 55, 56, 57], ('sift', 6784): [62, 63, 64, 65],
    ('deep', 5760): [58, 59, 60, 61], ('deep', 6784): [72, 73, 74, 75, 76, 77],
    ('turing', 9344): [480, 512, 544, 576, 608],
}


def check(valid, *details):
    if not valid:
        raise ValueError(' '.join(map(str, details)))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), path, 'header')
        return list(reader)


def compare_csv(path, expected):
    actual = rows(path)
    check(len(actual) == len(expected), path, 'row count', len(actual), 'expected', len(expected))
    for i, (got, want) in enumerate(zip(actual, expected), 2):
        check(got.keys() == want.keys(), path, i, 'columns', got.keys() ^ want.keys())
        for key, value in want.items():
            if isinstance(value, float):
                ok = math.isclose(float(got[key]), value, rel_tol=1e-11, abs_tol=1e-9)
            elif isinstance(value, int):
                # In particular, preserve the low bits of unsigned 64-bit membership hashes.
                ok = Decimal(got[key]) == value
            else:
                ok = got[key] == value
            check(ok, path.name, 'line', i, key, got[key], 'expected', value)


def verify_inventory(folder, runs):
    names = {r['raw'] for r in runs}
    actual = {p.name for p in (folder/'raw').glob('*.csv')}
    check(len(names) == len(runs) == len({r['raw_sha256'] for r in runs}), folder, 'repeated raw input')
    check(names == actual, folder, 'missing/unexpected raw CSVs', sorted(names ^ actual)[:5])
    for pattern in ('*.tmp', '*.part'):
        check(not any((folder/'raw').glob(pattern)), folder, 'unfinished raw files')


def raw_data(path, first, width=None):
    """Decode one process and recompute both timing measures from individual passes."""
    content = path.read_bytes()
    lines = list(csv.reader(content.decode('utf-8-sig').splitlines()))
    if width is None:
        check(lines.pop(0) == ['prefetch', '1'], path, 'prefetch disabled')
    check(lines[0][0] == 'meta' and lines[-1] == ['done', 'time' if width is None else str(width)],
          path, 'incomplete run')
    meta = tuple(map(int, lines[0][1:]))
    samples, answers, trace, batches = {}, {}, {}, {}
    ids = range(first, first + N)
    for kind, *fields in lines[1:-1]:
        if width is not None:
            check(int(fields.pop(0)) == width, path, 'unexpected width')
        values = tuple(map(int, fields))
        if kind == 'batch':
            repeat, elapsed, *other = values
            check(repeat in TRIALS and repeat not in batches and elapsed > 0, path, 'batch', repeat)
            check(len(other) == (2 if width is None else 1), path, 'batch fields')
            batches[repeat] = (elapsed, *other)
        elif kind == 'lat':
            repeat, q, elapsed, key, hits = values
            check(q in ids and repeat in TRIALS and (q, repeat) not in samples, path, 'sample', q, repeat)
            check(elapsed > 0 and 0 <= hits <= 10 and answers.setdefault(q, (key, hits)) == (key, hits),
                  path, 'latency, returned IDs or hits', q)
            samples[q, repeat] = elapsed
        elif kind == 'trace':
            q, *work = values
            check(q in ids and q not in trace, path, 'trace', q)
            trace[q] = tuple(work)
        else:
            raise ValueError(f'{path}: unexpected record {kind}')
    check(len(samples) == 3*N and len(batches) == 3, path, 'missing samples or passes')
    times = sorted(median(samples[q, i] for i in TRIALS) for q in ids)
    elapsed = median(b[0] for b in batches.values())
    stats = dict(raw=path.name, raw_sha256=sha256(content).hexdigest(), qps=N*1e9/elapsed,
                 p95_us=times[math.ceil(N*0.95)-1]/1000)
    return stats, meta, batches, answers, trace


def triplet_process(path, dataset, first, repeat, seed, position, layout, plan, reference):
    stats, meta, batches, answers, trace = raw_data(path, first)
    _, cpu, base, size, _, _, _, queue, end, mask = meta
    dim, ef = DATASETS[dataset]
    check(cpu == 8 and queue % 16384 == 0 and end-queue == 4096, path, 'CPU/queue')
    check(base == int(plan['base_bytes']) and size == int(plan['index_bytes']) <= 4*base, path, '4B cap')
    check(mask == int(plan['width_hash']), path, 'layout identity')
    sidecar = path.with_suffix('.json')
    if sidecar.exists():
        info = json.loads(sidecar.read_text(encoding='utf-8'))
        args = info['command']
        check(info['raw_sha256'] == stats['raw_sha256'] and args[3] == str(dim), path, 'run metadata')
        check(args[7:] == [str(first-128), 'rvv_row_inline@20', str(seed), 'measure', str(ef),
                            dataset+'-16', 'time', layout], path, 'run command')
    check(list(trace) == list(range(first, first+N)) and trace == reference, path, 'prior K3 trace')
    for q, record in trace.items():
        key, _, _, _, total, covered, executed, expansions, hits = record
        check(answers[q] == (key, hits), path, 'trace vs. timed answers', q)
        check(0 <= covered <= total and executed >= covered and executed % 8 == 0 and expansions >= 0,
              path, 'candidate/matrix counts', q)
    for i, label in enumerate(('answer_hash', 'expansion_hash', 'scored_hash')):
        stats[label] = sha256('|'.join(str(t[i]) for t in trace.values()).encode()).hexdigest()
    for i, label in enumerate(('eligible_neighbors', 'locally_served_neighbors', 'matrix_rows', 'local_expansions'), 4):
        stats[label] = sum(t[i] for t in trace.values())
    stats.update(dataset=dataset, first=first, repeat=repeat, seed=seed, position=position, layout=layout,
                 index_bytes=size, mean_us=median(t[0] for t in batches.values())/(N*1000),
                 recall_at_10_pct=sum(t[1] for t in answers.values())*100/(N*10))
    return stats, tuple(batches[i][1:] for i in TRIALS)


def triplet_pair(group):
    w, s, c = (group[tag] for tag in LAYOUTS)
    check(s['index_bytes'] < w['index_bytes'] and s['index_bytes'] < c['index_bytes'], w['raw'], 'spacing')
    total = w['mean_us'] - c['mean_us']
    extra = s['mean_us'] - c['mean_us']
    return dict(dataset=w['dataset'], first=w['first'], repeat=w['repeat'], seed=w['seed'],
                whole_us=w['mean_us'], same_us=s['mean_us'], compact_us=c['mean_us'],
                spacing_us=w['mean_us']-s['mean_us'], reallocation_us=extra, saved_us=total,
                reallocation_pct=100*extra/total if total else '',
                gain_pct=100*(w['mean_us']/c['mean_us']-1), drop_pct=100*(1-c['p95_us']/w['p95_us']),
                extra_served=(c['locally_served_neighbors']-w['locally_served_neighbors'])/N,
                extra_rows=(c['matrix_rows']-w['matrix_rows'])/N)


def validate_triplet():
    folder = ROOT/'final_triplet'
    runs, pairs = [], []
    for ds in DATASETS:
        plan = {r['tag']: r for r in rows(ROOT/'checks'/f'{ds}-3456-traces.csv')}
        base = {r['variant']: r for r in rows(ROOT/'checks'/f'{ds}-plan.csv')}
        for layout in LAYOUTS:
            plan[layout]['base_bytes'] = base[layout]['base_bytes']
            check(plan[layout]['index_bytes'] == base[layout]['index_bytes'], ds, layout, 'plan')
        for i, first in enumerate(FIRST):
            refs = {}
            for tag in ('Wd', 'Cd'):
                path = ROOT/'expanded'/'raw'/f'{ds}-{first-128}-{tag}1.csv'
                refs[tag] = raw_data(path, first)[4]
            check(all(r[:5] == refs['Cd'][q][:5] and r[-1] == refs['Cd'][q][-1] for q, r in refs['Wd'].items()),
                  ds, first, 'search path, candidate or answer mismatch')
            refs['Sd'] = refs['Wd']
            order = LAYOUTS[i % 3:] + LAYOUTS[:i % 3]
            for rep, tags in enumerate([order, order[::-1]]):
                group, signatures = {}, set()
                seed = 2310 + 2*i + rep
                for pos, tag in enumerate(tags):
                    path = folder/'raw'/f'{ds}-{first-128}-{rep}-{tag}.csv'
                    row, signature = triplet_process(path, ds, first, rep, seed, pos, tag, plan[tag], refs[tag])
                    signatures.add(signature)
                    runs.append(row)
                    group[tag] = row
                check(len(signatures) == 1, ds, first, rep, 'batch order or answers changed')
                pairs.append(triplet_pair(group))
    verify_inventory(folder, runs)
    compare_csv(folder/'runs.csv', runs)
    compare_csv(folder/'pairs.csv', pairs)
    print('PASS triplet: 108 runs, 36 matched triplets, 6,912 unique (dataset,query) IDs, 124,416 latencies')
    for ds in DATASETS:
        current = [p for p in pairs if p['dataset'] == ds]
        metrics = []
        for key in ('gain_pct', 'drop_pct', 'spacing_us', 'reallocation_us', 'reallocation_pct'):
            values = [p[key] for p in current if p[key] != '']
            if values:
                metrics.append(f'{key}={median(values):.3f}')
        wins = [sum(p[key] > 0 for p in current) for key in ('gain_pct', 'drop_pct')]
        print(ds, 'paired medians over 12 trials:', *metrics, 'QPS/p95 wins', *wins)


def digest(mapping):
    return sha256(repr(sorted(mapping.items())).encode()).hexdigest()


def width_process(path, dataset, first, backend, width, trial, position):
    stats, meta, batches, answers, trace = raw_data(path, first, width)
    base, size, count, membership, peak, load_ns = meta
    cap = FAISS_BYTES[dataset]
    check(0 <= base <= size <= cap and peak > 0 and load_ns > 0, path, 'index cap or load')
    check(all(b[1] > 0 for b in batches.values()), path, 'RSS')
    check(len(trace) == (0 if backend == 'faiss' else N), path, 'incomplete trace')
    traversal, local, matrix_rows = {}, {}, 0
    for q, work in trace.items():
        key, total, covered, executed, seen, kept, before, lost, gained, ndis = work
        check(0 <= covered <= total and executed >= 0 and executed % 8 == 0, path, 'work', q)
        check(0 <= lost <= before <= kept <= seen <= 10 and 0 <= gained <= kept-before,
              path, 'shortlist counts', q)
        check(before-lost+gained == answers[q][1], path, 'hit count', q)
        check(executed >= covered if backend == 'ime' else executed == 0, path, 'kernel', q)
        traversal[q] = key, total, ndis
        local[q] = covered
        matrix_rows += executed
    encoding = 'shift' if dataset == 'sift' else 'residual'
    if backend == 'faiss':
        encoding = 'faiss'
        check(size == cap and base == count == membership == 0, path, 'Faiss size')
    elif backend == 'row':
        check(base == size > 0 and count == membership == sum(local.values()) == 0, path, 'single copy')
    else:
        check(0 < base < size and count > 0 and sum(local.values()) > 0, path, 'replicas')
    target = 95 if dataset == 'turing' else 96
    hits = sum(v[1] for v in answers.values())
    needed = math.ceil(target*N*10/100)
    stats.update(dataset=dataset, first=first, last=first+N-1, encoding=encoding,
                 rerank=20 if encoding == 'residual' else 0, ef=width, trial=trial,
                 seed=(17, 29, 43)[trial-1], position=position, backend=backend,
                 recall_pct=100*hits/(N*10), hits=hits, cap_bytes=cap, base_bytes=base, index_bytes=size,
                 rss_kib=median(b[1] for b in batches.values()), peak_kib=peak, load_s=load_ns/1e9,
                 packed_nodes=count, membership=membership, served=sum(local.values()),
                 eligible=sum(v[1] for v in traversal.values()), matrix_rows=matrix_rows,
                 answer_digest=digest(answers), trace_digest=digest(traversal), local_digest=digest(local),
                 target_pct=target, minimum_hits=needed, meets_target=int(hits >= needed))
    return stats


def width_replay(folder, point, backend, width, trial, position, prior):
    dataset, first = point
    seed = (17, 29, 43)[trial-1]
    path = folder/'raw'/f'{dataset}-{first}-{backend}-ef{width}-seed{seed}.csv'
    record = width_process(path, dataset, first, backend, width, trial, position)
    fields = ['index_bytes', 'base_bytes', 'cap_bytes', 'membership', 'packed_nodes']
    if int(prior['ef']) == width:
        fields += ['answer_digest', 'trace_digest', 'local_digest', 'matrix_rows', 'hits', 'eligible', 'served']
    for name in fields:
        check(str(record[name]) == str(prior[name]), path, 'inconsistent repeated work', name)
    return record


def width_contrasts(group):
    for left, right in combinations(SYSTEMS, 2):
        a, b = group[left], group[right]
        equal = a['ef'] == b['ef']
        matched = equal and left != 'faiss'
        if matched:
            for name in ('answer_digest', 'trace_digest', 'eligible', 'hits', 'base_bytes'):
                check(a[name] == b[name], a['raw'], b['raw'], name)
        if left == 'rvv':
            fields = ['membership', 'packed_nodes', 'index_bytes']
            if equal:
                fields += ['local_digest', 'served']
            for name in fields:
                check(a[name] == b[name], a['raw'], b['raw'], name)
        row = {k: a[k] for k in ('dataset', 'first', 'last', 'trial', 'seed', 'target_pct', 'cap_bytes')}
        row.update(baseline=left, variant=right, same_width=int(equal), matched_trace=int(matched),
                   qps_gain_pct=(b['qps']-a['qps'])*100/a['qps'],
                   p95_drop_pct=(a['p95_us']-b['p95_us'])*100/a['p95_us'])
        for metric in ('ef', 'qps', 'p95_us', 'recall_pct', 'hits', 'index_bytes', 'rss_kib'):
            row['baseline_'+metric] = a[metric]
            row['variant_'+metric] = b[metric]
        yield row


def width_summary(pairs):
    groups = defaultdict(list)
    for p in pairs:
        groups[p['dataset'], p['first'], p['baseline'], p['variant']].append(p)
    for point, group in groups.items():
        check(len(group) == 2 and {r['seed'] for r in group} == {29, 43}, point, 'confirmation rounds')
        summary = {k: v for k, v in group[0].items() if k not in ('trial', 'seed')}
        summary['rounds'] = len(group)
        for name in summary:
            if name.startswith(('baseline_', 'variant_')):
                summary[name] = median(r[name] for r in group)
        for key in ('qps_gain_pct', 'p95_drop_pct'):
            values = [r[key] for r in group]
            summary[key] = median(values)
            summary['min_'+key] = min(values)
            summary['max_'+key] = max(values)
            summary[key[:3]+'_wins'] = sum(v > 0 for v in values)
        yield summary


def validate_width(scan_only):
    folder = ROOT/'final_width'
    prior = {(r['dataset'], int(r['first']), r['backend']): r for r in rows(ROOT/'budget_ladder'/'runs.csv')
             if r['variant'] in ('faiss','row','rvv10','ime10') and r['seed'] == '17'}
    scan, selected = [], {}
    for i, (point, grid) in enumerate(GRID.items()):
        qualifying = defaultdict(list)
        for j, width in enumerate(grid):
            group = {}
            for k in range(4):
                backend = SYSTEMS[(i+j+k) % 4]
                ref = prior[(*point, backend)]
                record = width_replay(folder, point, backend, width, 1, k+1, ref)
                scan.append(record)
                group[backend] = record
                if record['meets_target']:
                    qualifying[backend].append(record)
            # Consume all six contrasts to check equal-width path and replica invariants.
            list(width_contrasts(group))
        for backend in SYSTEMS:
            check(qualifying[backend], point, backend, 'no feasible grid point')
            selected[(*point, backend)] = min(qualifying[backend], key=lambda r: (-r['qps'], r['ef']))
    compare_csv(folder/'scan.csv', scan)
    compare_csv(folder/'selected.csv', list(selected.values()))
    check(len({r['raw_sha256'] for r in scan}) == len(scan), 'repeated scan input')
    print(f'PASS scan: {len(scan)} runs, {len(selected)} frozen selections (Faiss, row, RVV, IME)')
    for point in GRID:
        choices = [selected[(*point, backend)] for backend in SYSTEMS]
        print(*point, 'ef / hits:', *(f"{r['ef']}/{r['hits']}" for r in choices))
    if scan_only:
        return
    runs, pairs = [], []
    for trial in (2, 3):
        for i, point in enumerate(GRID):
            group = {}
            order = SYSTEMS if (trial+i) % 2 == 0 else SYSTEMS[::-1]
            for pos, backend in enumerate(order, 1):
                ref = selected[(*point, backend)]
                record = width_replay(folder, point, backend, ref['ef'], trial, pos, ref)
                check(record['meets_target'], record['raw'], 'below target on confirmation')
                runs.append(record)
                group[backend] = record
            pairs.extend(width_contrasts(group))
    verify_inventory(folder, scan+runs)
    compare_csv(folder/'runs.csv', runs)
    compare_csv(folder/'pairs.csv', pairs)
    summary = list(width_summary(pairs))
    compare_csv(folder/'summary.csv', summary)
    print(f'PASS width: {len(runs)} confirmations, {len(pairs)} contrasts, {len(summary)} summaries')
    for p in summary:
        if p['baseline'] == 'faiss' and p['variant'] == 'ime':
            print(p['dataset'], p['first'], f"IME vs Faiss QPS {p['qps_gain_pct']:+.3f}%",
                  f"p95 drop {p['p95_drop_pct']:+.3f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', nargs='?', choices=('triplet','scan','width','all'), default='all')
    stage = parser.parse_args().stage
    if stage in ('triplet','all'):
        validate_triplet()
    if stage in ('scan','width','all'):
        validate_width(stage == 'scan')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, InvalidOperation, csv.Error) as exc:
        print('FAIL:', exc, file=sys.stderr)
        raise SystemExit(1)
