"""Recompute the five paper tables. Optionally verify the individual K3 outputs."""
import argparse
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'measurements'
OUT = ROOT / 'recomputed'


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows), 'rows')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def groups(rows, *keys):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def med(rows, field):
    return median(float(r[field]) for r in rows)


def check_numbers(row, expected, fields):
    for field in fields:
        require(math.isclose(float(row[field]), float(expected[field]), abs_tol=1e-7),
                f'{field}: {row[field]} vs {expected[field]}')


def verify_raw(path, row):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == row['raw_sha256'], path)
    shift = 0 if 'layout' in row else 1
    batch = []
    latency = defaultdict(list)
    answers = {}
    with path.open(newline='') as f:
        for r in csv.reader(f):
            if r[0] == 'batch':
                batch.append(int(r[2 + shift]))
            if r[0] == 'lat':
                query = int(r[2 + shift])
                latency[query].append(int(r[3 + shift]))
                answer = r[4 + shift:6 + shift]
                require(answers.setdefault(query, answer) == answer, path)
    start = int(row['first'])
    require(len(batch) == 3 and set(latency) == set(range(start, start + 384)), path)
    require(all(len(v) == 3 for v in latency.values()), path)
    result = dict(qps=384e9 / median(batch),
                  p95_us=sorted(median(v) for v in latency.values())[364] / 1000)
    check_numbers(result, row, result.keys())
    hits = sum(int(a[1]) for a in answers.values())
    expected = float(row['recall_at_10_pct' if 'layout' in row else 'recall_pct'])
    require(math.isclose(hits / 38.4, expected, abs_tol=1e-7), path)


def table1():
    output = []
    for (ds, ef), rows in groups(read(DATA / 'fixed/metadata.csv'), 'dataset', 'ef').items():
        methods = groups(rows, 'method')
        table = methods['ime_tile_same_stride',]
        local = methods['ime_full_tile_inline',]
        require([r['pair'] for r in table] == [r['pair'] for r in local] == ['1', '2', '3'], ds)
        drops = [100 * (1 - float(b['p95_us']) / float(a['p95_us'])) for a, b in zip(table, local)]
        output.append(dict(dataset=ds, ef=ef, table_us=med(table, 'recovery_us'),
                           local_us=med(local, 'recovery_us'), table_p95=med(table, 'p95_us'),
                           local_p95=med(local, 'p95_us'), paired_drop_pct=median(drops)))
    save('table1.csv', output)


def table2(rows):
    output = []
    reference = read(DATA / 'layouts/final_triplet/summary.csv')
    for (ds,), runs in groups(rows, 'dataset').items():
        result = dict(dataset=ds)
        gains, drops, shares = [], [], []
        for triplet in groups(runs, 'first', 'seed').values():
            require(len(triplet) == 3, ds)
            for field in ('answer_hash', 'expansion_hash', 'scored_hash', 'eligible_neighbors'):
                require(len({r[field] for r in triplet}) == 1, (ds, field))
            paths = {r['layout']: r for r in triplet}
            w, s, c = (paths[tag] for tag in ('Wd', 'Sd', 'Cd'))
            require(w['locally_served_neighbors'] == s['locally_served_neighbors'], ds)
            gains.append(100 * (float(c['qps']) / float(w['qps']) - 1))
            drops.append(100 * (1 - float(c['p95_us']) / float(w['p95_us'])))
            whole, same, compact = (float(r['mean_us']) for r in (w, s, c))
            shares.append(100 * (same - compact) / (whole - compact))
        require(len(shares) == 12, ds)
        for (layout,), values in groups(runs, 'layout').items():
            result[layout + '_qps'] = med(values, 'qps')
            result[layout + '_p95_us'] = med(values, 'p95_us')
            result[layout + '_coverage_pct'] = 100 * sum(int(r['locally_served_neighbors']) for r in values) / sum(int(r['eligible_neighbors']) for r in values)
        result.update(recall_pct=mean_field(runs, 'recall_at_10_pct'), gain_pct=median(gains),
                      drop_pct=median(drops), reallocation_pct=median(shares))
        check_numbers(result, next(r for r in reference if r['dataset'] == ds),
                      ['gain_pct', 'drop_pct', 'reallocation_pct'])
        output.append(result)
    save('table2.csv', output)


def mean_field(rows, field):
    return sum(float(r[field]) for r in rows) / len(rows)


def table3():
    rows = read(DATA / 'policies/tables/coverage_split.csv')
    output = []
    for (graph,), values in groups(rows, 'graph').items():
        policies = {r['variant']: r for r in values if r['budget'] == '4' and r['block'] == 'test'}
        if 'degree' not in policies:
            continue
        car, degree = policies['C'], policies['degree']
        require(car['all_candidates'] == degree['all_candidates'], graph)
        positive = int(degree['served_trained']) - int(car['served_trained'])
        zero = int(degree['served_other']) - int(car['served_other'])
        output.append(dict(graph=graph, positive=positive, zero=zero,
                           coverage_pp=100 * (positive + zero) / int(car['all_candidates'])))
    require(len(output) == 3, 'Table 3')
    save('table3.csv', output)


def external(rows, holdout):
    output = []
    name = 'table5.csv' if holdout else 'table4.csv'
    reference = read(DATA / ('training/W2_summary.csv' if holdout else 'final/table4.csv'))
    field = 'path' if holdout else 'backend'
    names = ('Faiss', 'One', 'RVV', 'IME') if holdout else ('faiss', 'row', 'rvv', 'ime')
    for (ds, first), values in groups(rows, 'dataset', 'first').items():
        result = dict(dataset=ds, first=first)
        expected = next(r for r in reference if (r['dataset'], r['first']) == (ds, first))
        gains, drops = [], []
        for pair in groups(values, 'seed').values():
            require(len(pair) == 4, first)
            paths = {r[field]: r for r in pair}
            a, one, rvv, b = (paths[k] for k in names)
            require(one['hits'] == rvv['hits'] == b['hits'], first)
            require(rvv['membership'] == b['membership'], first)
            require(all(int(r['index_bytes']) <= int(r['cap_bytes']) for r in pair), first)
            gains.append(100 * (float(b['qps']) / float(a['qps']) - 1))
            drops.append(100 * (1 - float(b['p95_us']) / float(a['p95_us'])))
        require(len(gains) == 5, first)
        for method in names:
            method_rows = [r for r in values if r[field] == method]
            for metric in ('ef', 'qps', 'p95_us', 'recall_pct'):
                key = method + '_' + metric
                result[key] = med(method_rows, metric)
                check_numbers(result, expected, [key])
        matched = all(int(r['hits']) >= int(r['minimum_hits']) for r in values)
        result.update(matched=matched, gain_pct=median(gains) if matched else '',
                      drop_pct=median(drops) if matched else '')
        if not holdout:
            require(matched, first)
            check_numbers(result, {'gain_pct': expected['faiss_qps_gain_median'],
                                   'drop_pct': expected['faiss_p95_us_gain_median']}, ['gain_pct', 'drop_pct'])
        output.append(result)
    require(len(output) == 5 and sum(r['matched'] for r in output) == (2 if holdout else 5), name)
    save(name, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, help='Extracted records directory from paper-runs.tar.gz')
    args = parser.parse_args()
    triplet = read(DATA / 'layouts/final_triplet/runs.csv')
    selection = read(DATA / 'final/table4_runs.csv')
    heldout = read(DATA / 'training/W2_runs.csv')
    table1()
    table2(triplet)
    table3()
    external(selection, False)
    external(heldout, True)
    if args.records:
        root = args.records / 'ime-study-20261223/TileWalk_results'
        layout = root / 'layout_order_20261229'
        for row in triplet:
            verify_raw(layout / 'final_triplet/raw' / row['raw'], row)
        for row in selection + read(DATA / 'layouts/final_width/scan.csv'):
            folder = layout / 'final_width' if int(row['seed']) in (17, 29, 43) else root / 'check_20270101'
            verify_raw(folder / 'raw' / row['raw'], row)
        for row in heldout:
            verify_raw(root / 'w2_w1_20261231/W2/raw' / row['raw'], row)
        print('Verified batch times, p95, recall and file hashes for 400 K3 runs.')


if __name__ == '__main__':
    main()
