"""Run the complete 4B prefetch triplet on K3 beside expanded_test.py."""
import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess

from layouts import BASE, WORK, check, freeze, get_lock, hw
from expanded_inputs import ALL_STARTS, DIR as SOURCE
from timing import input_plan

OUT = WORK / 'final_triplet'
BUILD = OUT / 'build'
BIN = BUILD / 'bench'
TAGS = ('Wd', 'Sd', 'Cd')
ORDERS = [TAGS[i:] + TAGS[:i] for i in range(3)]


def prepare():
    BUILD.mkdir(parents=True, exist_ok=True)
    (OUT / 'raw').mkdir(exist_ok=True)
    check((SOURCE / 'COMPLETE').exists(), 'missing original K3 protocol')
    design = json.loads((SOURCE / 'design.json').read_text())
    for name, sha in design['sha256'].items():
        check(hw.sha256(Path(name)) == sha, name, 'input changed')
    check(json.loads((SOURCE / 'PREPARED').read_text())['queries'] == hw.sha256(SOURCE / 'queries.csv'), 'changed queries')
    # Extend only the list of accepted layout labels. Keep the timed code identical.
    for name in ['bench.cpp', 'trial.inc', 'study.inc', 'options.h']:
        text = (SOURCE / 'build' / name).read_text()
        if name == 'study.inc':
            old = '(tag=="Wd" || tag=="Cd")'
            check(text.count(old) == 1, 'layout guard')
            text = text.replace(old, '(tag=="Wd" || tag=="Sd" || tag=="Cd")')
        freeze(BUILD / name, text.encode())
    command = [s.replace(str(SOURCE / 'build'), str(BUILD)) for s in design['command']]
    check(command[-1] == str(BUILD / 'bench.new') and str(BUILD / 'bench.cpp') in command, 'compile paths')
    manifest = dict(orders=ORDERS, reverse_second=True, datasets=hw.DATASETS, starts=ALL_STARTS,
                    row_prefetch=1, cpu=8, seed_base=2310, command=command,
                    source_sha256=hw.sha256(SOURCE / 'design.json'), script_sha256=hw.sha256(Path(__file__)),
                    study_sha256=hw.sha256(BUILD / 'study.inc'))
    freeze(OUT / 'design.json', json.dumps(manifest, indent=2, sort_keys=True).encode())
    if not BIN.exists():
        with (BUILD / 'compile.log').open('w') as log:
            subprocess.run(command, cwd=BASE, stdout=log, stderr=subprocess.STDOUT, check=True)
        (BUILD / 'bench.new').replace(BIN)
    freeze(OUT / 'binary.sha256', hw.sha256(BIN).encode())


def measure(dataset, start, seed, repeat, pos, tag, plan):
    dim, ef = hw.DATASETS[dataset]
    asset = SOURCE / 'assets' / f'{dataset}-16-{start}'
    path = OUT / 'raw' / f'{dataset}-{start}-{repeat}-{tag}.csv'
    cmd = list(map(str, [hw.LAUNCHER, BIN, 'serve', dim, asset / 'graph.faiss', asset / 'query.fvecs', asset,
                        start, 'rvv_row_inline@20', seed, 'measure', ef, dataset + '-16', 'time', tag]))
    if not path.exists():
        check(not (OUT / 'COMPLETE').exists(), path, 'missing completed row')
        env = dict(os.environ, SLAB='4', ROW_PREFETCH='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        check(not any(v in env for v in ('FUSE', 'NATIVE32', 'PAIR_FILE', 'MASK_FILE', 'RANK')), 'unexpected flags')
        info = dict(utc=hw.utc_now(), command=cmd, before=hw.readings())
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as out, path.with_suffix('.err').open('wb') as err:
            subprocess.run(cmd, cwd=WORK, env=env, stdout=out, stderr=err, check=True)
        info.update(end=hw.utc_now(), after=hw.readings(), raw_sha256=hw.sha256(tmp))
        path.with_suffix('.json').write_text(json.dumps(info, indent=2))
        tmp.replace(path)
    info = json.loads(path.with_suffix('.json').read_text())
    check(info['command'] == cmd and info['raw_sha256'] == hw.sha256(path), path, 'record mismatch')
    records = {}
    with path.open() as f:
        for kind, *fields in csv.reader(f):
            records.setdefault(kind, []).append(fields)
    check(records['done'] == [['time']] and records['prefetch'] == [['1']], path, 'settings')
    meta = records['meta'][0]
    check(int(meta[1]) == 8 and int(meta[3]) == int(plan[tag]['index_bytes']) <= 4*int(meta[2]), path, 'budget')
    reference = WORK / 'raw' / f'{dataset}-3456-trace-0-{TAGS.index(tag)+3}-{tag}.csv'
    check(meta[9] == hw.parse_rows(reference, 'meta')[0][9], path, 'layout mismatch')
    check(int(meta[7]) % 16384 == 0 and int(meta[8])-int(meta[7]) == 4096, path, 'queue')
    trace = records['trace']
    ids = range(start + 128, start + 512)
    check([int(t[0]) for t in trace] == list(ids), path, 'test queries')
    previous = 'Cd' if tag == 'Cd' else 'Wd'
    expected = SOURCE / 'raw' / f'{dataset}-{start}-{previous}1.csv'
    check(trace == hw.parse_rows(expected, 'trace'), path, 'work or answers changed')
    latency = {}
    for r, q, elapsed, answer, hits in records['lat']:
        q = int(q)
        t = trace[q-start-128]
        check(q in ids and (r, q) not in latency and r in ('0','1','2') and int(elapsed)>0, path, 'timing')
        check(t[1] == answer and t[9] == hits, path, q, 'answer')
        latency[r,q] = int(elapsed)
    batch = records['batch']
    check(len(latency) == 1152 and [r[0] for r in batch] == ['0','1','2'], path, 'repeats')
    p95 = sorted(median(latency[r,q] for r in ('0','1','2')) for q in ids)[364] / 1000
    elapsed = median(int(r[1]) for r in batch)
    sig = hw.trace_signature(trace)
    row = dict(dataset=dataset, first=start+128, repeat=repeat, seed=seed, position=pos, layout=tag,
               index_bytes=meta[3], qps=384e9/elapsed, mean_us=elapsed/384000, p95_us=p95,
               raw=path.name, raw_sha256=info['raw_sha256'], **sig)
    return row, trace, [r[2:] for r in batch]


def paired(group):
    whole, same, compact = (group[k][0] for k in TAGS)
    for tag in TAGS:
        check(group[tag][2] == group['Wd'][2], 'batch and query order', tag)
        check(all(a[:6] == b[:6] and a[9] == b[9] for a,b in zip(group[tag][1], group['Wd'][1])), 'trace', tag)
    check(group['Sd'][1] == group['Wd'][1], 'same membership')
    total = whole['mean_us'] - compact['mean_us']
    realloc = same['mean_us'] - compact['mean_us']
    return dict(dataset=whole['dataset'], first=whole['first'], repeat=whole['repeat'], seed=whole['seed'],
                whole_us=whole['mean_us'], same_us=same['mean_us'], compact_us=compact['mean_us'],
                spacing_us=whole['mean_us']-same['mean_us'], reallocation_us=realloc, saved_us=total,
                reallocation_pct=100*realloc/total if total else '',
                gain_pct=100*(compact['qps']/whole['qps']-1), drop_pct=100*(1-compact['p95_us']/whole['p95_us']),
                extra_served=(compact['locally_served_neighbors']-whole['locally_served_neighbors'])/384,
                extra_rows=(compact['matrix_rows']-whole['matrix_rows'])/384)


def main():
    with get_lock():
        print(hw.utc_now(), 'building triplet', flush=True)
        prepare()
        runs, pairs = [], []
        for dataset in hw.DATASETS:
            plan = input_plan(dataset)
            for idx, start in enumerate(ALL_STARTS):
                order = ORDERS[idx % 3]
                for repeat, tags in enumerate([order, order[::-1]]):
                    seed = 2310 + 2*idx + repeat
                    group = {tag: measure(dataset, start, seed, repeat, pos, tag, plan) for pos,tag in enumerate(tags)}
                    runs.extend(group[tag][0] for tag in tags)
                    result = paired(group)
                    pairs.append(result)
                    hw.save_csv(OUT / 'runs.csv', runs)
                    hw.save_csv(OUT / 'pairs.csv', pairs)
                    print(hw.utc_now(), len(runs), 'of 108', dataset, start+128, repeat, tags,
                          'gain, drop, spacing us, realloc us',
                          [round(result[k], 3) for k in ('gain_pct','drop_pct','spacing_us','reallocation_us')], flush=True)
        check(len(runs) == 108 and len(pairs) == 36, 'missing triplets')
        freeze(OUT / 'COMPLETE', b'18 blocks, two reversed triplets per block, prefetch enabled\n')
        print(hw.utc_now(), 'COMPLETE', flush=True)


if __name__ == '__main__':
    main()
