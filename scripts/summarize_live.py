"""Summarize completed live K3 runs without mixing them into published measurements."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
from reproduce import ROOT, DATA, read, require

SCHEDULE = {'table2': 'layouts/final_triplet/runs.csv', 'table4': 'final/table4_runs.csv',
            'table5': 'training/W2_runs.csv', 'scan': 'layouts/final_width/scan.csv',
            'sq8': 'final/sq8_fine_runs.csv'}


def measurements(path, experiment, row):
    shift = 0 if experiment == 'table2' else 1
    batch, latency, hits = [], defaultdict(list), {}
    with path.open() as f:
        for r in csv.reader(f):
            if r[0] == 'batch':
                batch.append(int(r[2 + shift]))
            if r[0] == 'lat':
                q = int(r[2 + shift])
                latency[q].append(int(r[3 + shift]))
                hits[q] = int(r[5 + shift])
    first = int(row['first'])
    require(len(batch) == 3 and set(latency) == set(range(first, first + 384)), path)
    require(all(len(samples) == 3 for samples in latency.values()), path)
    tail = sorted(median(samples) for samples in latency.values())[364] / 1000
    return dict(study=experiment, dataset=row['dataset'], first=first, seed=row['seed'],
                method=row.get('layout') or row.get('backend') or row['path'],
                recall_pct=sum(hits.values()) / 38.4, qps=384e9 / median(batch), p95_us=tail,
                raw=path.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'work')
    root = parser.parse_args().work
    live = []
    for experiment, file in SCHEDULE.items():
        for row in read(DATA / file):
            path = root / row['dataset'] / experiment / row['raw']
            if path.is_file():
                live.append(measurements(path, experiment, row))
    if not live:
        raise SystemExit('No completed table2, table4, table5, scan or sq8 outputs found.')
    with (root / 'live.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=live[0])
        writer.writeheader()
        writer.writerows(live)
    print(len(live), 'completed K3 processes in', root / 'live.csv')
