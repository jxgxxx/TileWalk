"""K3 only. Compare one copy with replicas at 1.0 and 1.5 Faiss sizes.

Use a single custom executable, software prefetch for all scattered candidate
rows, and the original Faiss FP32 baseline in each round. No re-tuning.
"""
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import equal_cap as cap
from cap_prefetch import patch_scorer, replace_one, sha
from equal_cap import require

WORK = Path(__file__).resolve().parent
OUT = WORK / 'budget_ladder'
RAW = OUT / 'raw'
BUILD = OUT / 'build'
PROBE = BUILD / 'probe'
BASE = WORK / 'cap_prefetch'
# Labels 10 and 15 indicate tenths of the FP32 external index size, not of B.
LABELS = ('faiss', 'row', 'rvv10', 'ime10', 'rvv15', 'ime15')
ORDERS = (LABELS, LABELS[::-1], ('ime15', 'row', 'rvv10', 'faiss', 'ime10', 'rvv15'))
PAIRS = (('faiss', 'row'), ('faiss', 'rvv10'), ('faiss', 'ime10'),
         ('row', 'rvv10'), ('row', 'ime10'), ('rvv10', 'ime10'),
         ('row', 'rvv15'), ('row', 'ime15'), ('rvv15', 'ime15'),
         ('rvv10', 'rvv15'), ('ime10', 'ime15'))


def freeze(path, data):
    if path.exists():
        require(path.read_bytes() == data, 'frozen input changed', path)
    else:
        temp = path.with_suffix(path.suffix + '.new')
        temp.write_bytes(data)
        temp.replace(path)


def build():
    require((BASE / 'COMPLETE').is_file(), 'prefetch check not complete')
    prior = json.loads((BASE / 'design.json').read_text())
    for name, wanted in prior['sha256'].items():
        require(sha(Path(name)) == wanted, 'input changed', name)
    src = cap.EXTERNAL
    prepared = BASE / 'build'
    require((prepared / 'probe.inc').read_text() == patch_scorer((src / 'probe.inc').read_text()), 'scorer')
    stage = replace_one((src / 'probe_measure.inc').read_text(), 'const unsigned limit=std::atoi(slab_mode);', '''
const unsigned limit=std::atoi(slab_mode);
const char* ratio=std::getenv("FAISS_TENTHS");
require(custom && method=="rvv_row_inline" && argc==11 && limit==1 && ratio &&
        (std::string_view(ratio)=="10" || std::string_view(ratio)=="15"),"budget trial");
scorer.prefetch_rows=true;''')
    stage = replace_one(stage, 'const size_t cap=fs::file_size(argv[3]);',
                        'const size_t cap=fs::file_size(argv[3])*std::atoi(ratio)/10;')
    linker = (prepared / 'link.py').read_text()
    require(linker.count(str(prepared)) == 2, 'unexpected link paths')
    BUILD.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(exist_ok=True)
    code = {'probe.cpp': (src / 'probe.cpp').read_text(), 'probe.inc': (prepared / 'probe.inc').read_text(),
            'probe_measure.inc': stage, 'link.py': linker.replace(str(prepared), str(BUILD))}
    for name, text in code.items():
        freeze(BUILD / name, text.encode())
    files = [Path(__file__).resolve(), WORK / 'cap_prefetch.py', BASE / 'design.json', src / 'standard']
    files.extend(BUILD / name for name in code)
    design = dict(orders=ORDERS, seeds=cap.SEEDS, points=cap.POINTS, comparisons=PAIRS, cpu=8,
                  prefetch='all custom paths, scattered reads only, offsets 0/64/D',
                  budgets='10/10 or 15/10 times FP32 Faiss file size; single-copy index spends less',
                  sha256={str(f): sha(f) for f in files})
    freeze(OUT / 'design.json', json.dumps(design, sort_keys=True, indent=2).encode())
    if not PROBE.exists():
        with (BUILD / 'compile.log').open('w') as log:
            subprocess.run([sys.executable, '-B', BUILD / 'link.py'], cwd=src, env=dict(os.environ, PYTHONPATH=str(src)),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        (BUILD / 'probe.new').replace(PROBE)
    freeze(BUILD / 'probe.sha256', sha(PROBE).encode())


def run(controls, point, label, trial, position, references):
    ds, start, encoding, rr, ef, hits = point
    inputs = controls.replay / 'inputs' / ds
    fp32 = (inputs / 'graph.faiss').stat().st_size
    ratio = 15 if label.endswith('15') else 10
    limit = fp32 * ratio // 10
    seed = cap.SEEDS[trial - 1]
    backend = label[:3] if label != 'faiss' else label
    path = RAW / f'{ds}-{start}-{label}-{seed}.csv'
    if backend == 'faiss':
        ef, hits = cap.REFERENCES[ds, start]['faiss']
        point = (ds, start, backend, 0, ef, hits)
        path = RAW / f'{ds}-{start}-faiss-0-0-{seed}.csv'
    if not path.exists():
        require(not (OUT / 'COMPLETE').exists(), 'missing completed run', path)
        if backend == 'faiss':
            controls.external.run(ds, start, backend, 0, 0, seed, [ef])
        else:
            method = 'rvv_row_inline' + (f'@{rr}' if rr else '')
            args = [controls.root / 'build/ai_exec', PROBE, 'serve', controls.external.settings[ds][0],
                    inputs / 'graph.faiss', inputs / 'query.fvecs', cap.EXTERNAL / f'{ds}-{start}', start,
                    method, seed, 'measure', ef]
            env = dict(controls.configured, ENCODING=encoding, LABEL=backend, SLAB='1', FAISS_TENTHS=str(ratio))
            tmp = path.with_suffix('.part')
            with tmp.open('w') as out, path.with_suffix('.err').open('w') as err:
                subprocess.run(list(map(str, args)), env=env, stdout=out, stderr=err, check=True)
            tmp.replace(path)
    record = cap.read_process(path, point, backend, limit, trial, position)
    ref = references[ds, start + 128, backend, seed]
    fields = ['answer_digest', 'trace_digest', 'base_bytes', 'hits', 'eligible', 'ef']
    if ratio == 10:
        fields += ['membership', 'local_digest', 'matrix_rows', 'index_bytes', 'served']
    else:
        require(int(ref['index_bytes']) < record['index_bytes'] <= limit, 'index size', path)
    for key in fields:
        require(str(record[key]) == ref[key], 'mismatch with original controls', path, key)
    record.update(variant=label, faiss_bytes=fp32, coverage_pct=(100 * record['served'] / record['eligible']
                                                              if record['eligible'] else 0))
    return record


def comparisons(group):
    for left, right in PAIRS:
        a, b = group[left], group[right]
        if left != 'faiss':
            for key in ('ef', 'answer_digest', 'trace_digest', 'eligible', 'hits', 'base_bytes'):
                require(a[key] == b[key], 'paired trace mismatch', key)
        if left.startswith('rvv') and left[-2:] == right[-2:]:
            for key in ('membership', 'index_bytes', 'packed_nodes', 'served', 'local_digest'):
                require(a[key] == b[key], 'matched replicas', key)
        result = {k: b[k] for k in ('dataset', 'first', 'last', 'seed', 'trial', 'faiss_bytes')}
        result.update(baseline=left, variant=right, qps_gain_pct=100*(b['qps']/a['qps']-1),
                      p95_drop_pct=100*(1-b['p95_us']/a['p95_us']))
        for key in ('ef', 'qps', 'p95_us', 'recall_pct', 'index_bytes', 'rss_kib', 'coverage_pct'):
            result['baseline_' + key] = a[key]
            result['variant_' + key] = b[key]
        yield result


def main():
    require(platform.machine() == 'riscv64' and 'SpacemiT K3' in Path('/proc/device-tree/model').read_text(), 'K3 only')
    import fcntl
    sys.path.insert(0, str(cap.EXTERNAL))
    import controls
    require(controls.work == cap.EXTERNAL and __debug__, 'original driver required')
    print('Waiting for CPU 8', flush=True)
    with (controls.study / 'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build()
        controls.external.out = RAW
        with (cap.OUT / 'runs.csv').open() as stream:
            references = {(r['dataset'], int(r['first']), r['backend'], int(r['seed'])): r for r in csv.DictReader(stream)}
        runs, pairs = [], []
        for trial, order in enumerate(ORDERS, 1):
            for i, point in enumerate(cap.POINTS):
                labels = order if i % 2 == 0 else order[::-1]
                group = {}
                for pos, label in enumerate(labels, 1):
                    row = run(controls, point, label, trial, pos, references)
                    group[label] = row
                    print(time.ctime(), len(runs) + pos, 'of 90', row['dataset'], row['first'], label,
                          round(row['qps'], 1), flush=True)
                pairs.extend(comparisons(group))
                runs.extend(group.values())
                cap.save_csv(OUT / 'runs.csv', runs)
                cap.save_csv(OUT / 'pairs.csv', pairs)
                cap.save_csv(OUT / 'summary.csv', list(cap.summarize(pairs)))
        require(len(runs) == 90 and len(pairs) == 165, 'incomplete schedule')
        freeze(OUT / 'COMPLETE', b'90 processes, 15 matched groups, 165 paired contrasts\n')
        print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
