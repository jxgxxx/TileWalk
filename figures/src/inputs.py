"""Recompute all plotted values using the archived K3 process summaries."""
from collections import defaultdict
from dataclasses import dataclass
from statistics import median
import csv

from style import ROOT
import numpy as np

DATASET_NAMES = {'sift': 'SIFT1M', 'deep': 'Deep1M', 'turing': 'Turing2M'}
PREFETCH = ROOT / 'layouts'


@dataclass(frozen=True)
class Saving:
    graph: str
    offset: int
    first: float
    second: float

    share: float


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def fixed_stride():
    records = read_rows(PREFETCH / 'strong32/runs.csv')
    results = []
    for graph in ('sift', 'deep'):
        for start in (5760, 6784):
            first, second, fractions = [], [], []
            for seed in ('1', '2', '3'):
                group = {r['variant']: r for r in records if r['dataset'] == graph
                         and int(r['first']) == start and r['seed'] == seed}
                methods = ('prefetch', 'fullrvv', 'fullime')
                for key in ['recall_pct', 'digest', 'order_digest']:
                    assert len({group[m][key] for m in methods}) == 1
                a, b, c = [float(group[m]['mean_us']) for m in methods]
                first.append(a - b)
                second.append(b - c)
                fractions.append(100 * (a - b) / (a - c))
            results.append(Saving(graph, start, median(first), median(second), median(fractions)))
    return results


def tie_effects():
    """Change only zero-weight order within each layout, holding round and query set fixed."""
    records = read_rows(PREFETCH / 'runs.csv')
    results = []
    for dataset in DATASET_NAMES:
        groups = defaultdict(dict)
        for row in records:
            if row['dataset'] == dataset:
                groups[row['first'], row['round']][row['variant']] = float(row['qps'])
        assert len(groups) == 6 and all(len(g) == 6 for g in groups.values())
        results.append([[100 * (g[tag+'d'] / g[tag] - 1) for g in groups.values()]
                        for tag in ('W', 'C')])
    return np.array(results)


STUDY = ROOT
GEN = STUDY / 'graphs'
DATASETS = ['sift', 'deep', 'turing']
LABELS = ['SIFT1M', 'Deep1M', 'Turing2M']
LIMITS = np.arange(2, 7)
WIDTHS = [2, 4, 8, 16, 32]
GRAPHS = [8, 16, 24, 32]
FRACTIONS = [0, 5, 15, 35, 100]
DOSES = ['same', 'p05', 'p15', 'p35', 'p100']


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def budgets():
    raw = read(STUDY / 'unified/summary.csv')
    series = np.zeros((2, 3, 5))
    for i, ds in enumerate(DATASETS[:2]):
        for j, method in enumerate(['exact', 'round', 'fixedime']):
            for k, budget in enumerate(LIMITS):
                record, = [r for r in raw if r['ds'] == ds and int(r['first']) == 5760
                           and r['workers'] == '1' and int(r['budget']) == budget
                           and r['method'] == method]
                series[i, j, k] = float(record['qps'])
    ends = (series[:, 0] / series[:, 1] - 1) * 100
    assert np.allclose(ends[:, [0, 4]].round(2), [[1, 9.19], [1.19, 7.72]])
    return series


def graph_sweep():
    model = read(GEN / 'sensitivity.csv')
    records = read(GEN / 'runs.csv')
    projected = np.zeros((3, 5))
    measured = np.zeros((2, 3, 4))
    for i, ds in enumerate(DATASETS):
        for k, g in enumerate(WIDTHS):
            entries = [r for r in model if r['graph'] == ds + '-16' and r['budget'] == '0'
                       and int(r['g']) == g]
            # Full index size is independent of the query block.
            saving, = {float(r['index_saving_pct']) for r in entries}
            for row in entries:
                check = 100 * (1 - int(row['compact_bytes']) / int(row['aligned_bytes']))
                assert abs(check - saving) < 1e-8
            projected[i, k] = saving
        if i < 2:
            for k, m in enumerate(GRAPHS):
                same_graph = [r for r in records if r['dataset'] == ds and int(r['M']) == m
                              and int(r['budget']) == 4]
                rates = {tag: {r['repeat']: r for r in same_graph if r['method'] == tag}
                         for tag in ('round', 'exact')}
                assert set(rates['round']) == set(rates['exact']) and len(rates['exact']) == 4
                changes = []
                for rep, ref in rates['round'].items():
                    test = rates['exact'][rep]
                    assert test['recall_pct'] == ref['recall_pct'] and test['ef'] == ref['ef']
                    assert float(test['p95_us']) < float(ref['p95_us'])
                    changes.append(100 * (float(test['qps']) / float(ref['qps']) - 1))
                assert min(changes) > 0
                measured[i, :, k] = [median(changes), min(changes), max(changes)]
    assert np.allclose(projected[[0, 2], -1].round(2), [27.20, 14.04])
    assert np.allclose(np.percentile(measured[:, 0], [0, 100]).round(2), [2.51, 4.21])
    return projected, measured


def reinvestment():
    """Use the median paired gain after cross-checking the archived summaries."""
    records = read(GEN / 'boundary.csv')
    summary = np.zeros((2, 3, 5))
    for i, ds in enumerate(DATASETS[:2]):
        batches = read(GEN / f'{ds}-8-batches.csv')
        rates = {}
        for method in ['round'] + DOSES:
            rates[method] = []
            for rep in range(6):
                ns = [int(r['time_ns']) for r in batches if r['method'] == method and int(r['repeat']) == rep]
                assert len(ns) == 3
                rates[method].append(384e9 / median(ns))
        for k, method in enumerate(DOSES):
            r, = [r for r in records if r['dataset'] == ds and r['M'] == '8'
                  and r['budget'] == '4' and r['method'] == method]
            summary[i, :, k] = [float(r[f]) for f in ('gain_pct', 'min_pct', 'max_pct')]
            paired = 100 * (np.array(rates[method]) / rates['round'] - 1)
            gain = 100 * (median(rates[method]) / median(rates['round']) - 1)
            assert np.allclose(summary[i, :, k], [gain, min(paired), max(paired)], atol=1e-9, rtol=0)
            summary[i, 0, k] = median(paired)
    assert (summary[:, 2, 1] < 0).all() and (summary[:, 0, 2] > 0).all()
    return summary


ARCHIVE = ROOT / 'unified'
SETS = [('sift', 5760), ('sift', 7808), ('deep', 5760), ('deep', 7808), ('turing', 9344)]
NAMES = ['S1', 'S2', 'D1', 'D2', 'T']
METRICS = [('fallback_per_q', 'Individual fetches'), ('ime_rows_per_q', 'IME rows'),
           ('l1_misses', 'L1D read misses'), ('backend', 'Back-end stall cycles')]
COMPARISONS = [('round', 'same', 'Whole → Same'), ('same', 'exact', 'Same → Compact')]
WORKERS = [1, 2, 4]


def records(filename):
    with (ARCHIVE / filename).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def key(row):
    return (row['ds'], int(row['first']), int(row['budget']), int(row['workers']))


def measurements():
    runs = defaultdict(dict)
    for r in records('runs.csv'):
        group = runs[key(r), r['method']]
        assert r['seed'] not in group
        group[r['seed']] = r

    def change(setting, before, after, field):
        reference = runs[setting, before]
        trial = runs[setting, after]
        assert trial and trial.keys() == reference.keys()
        paired = []
        for seed, a in reference.items():
            b = trial[seed]
            for name in ('ef', 'recall_pct', 'answer_digest', 'trace_digest'):
                assert a[name] == b[name]
            if before == 'rvv':
                assert a['index_bytes'] == b['index_bytes']
            paired.append(100 * (float(b[field]) / float(a[field]) - 1))
        return median(paired)

    effects = np.empty((len(COMPARISONS), len(METRICS), len(SETS)))
    for i, (base, new, _) in enumerate(COMPARISONS):
        for j, (field, _) in enumerate(METRICS):
            for k, (ds, first) in enumerate(SETS):
                effects[i, j, k] = change((ds, first, 4, 1), base, new, field)
    assert np.all(effects[0, :2, :] == 0)
    gains = np.empty((2, 2, 2, 3))
    for i, ds in enumerate(('sift', 'deep')):
        for j, limit in enumerate((0, 4)):
            for k, workers in enumerate(WORKERS):
                setting = ds, 5760, limit, workers
                gains[i, j, 0, k] = change(setting, 'rvv', 'exact', 'qps')
                gains[i, j, 1, k] = -change(setting, 'rvv', 'exact', 'p95_us')
    assert gains[0, 1, 1, 2] < 0 < gains[0, 1, 0, 2]
    return effects, gains
