"""K3 only. Repeat Table 4 operating points using a single probe and three layouts.

Run `python3 -B equal_cap.py` after copying this file to layout_order_20261229.
The byte limit is the same for all paths. The single-copy row path spends less.
Each block reuses the original queries and width. Replicates measure timing noise.
"""
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from statistics import median

BASE = Path('/opt/tilewalk/ime-study-20261223')
EXTERNAL = BASE / 'external'
OUT = BASE / 'TileWalk_results/layout_order_20261229/equal_cap'
# Dataset, asset offset, encoding, final shortlist, efSearch, exact hits in Table 4.
POINTS = (
    ('sift', 5632, 'shift', 0, 56, 3691),
    ('sift', 6656, 'shift', 0, 64, 3693),
    ('deep', 5632, 'residual', 20, 60, 3688),
    ('deep', 6656, 'residual', 20, 76, 3694),
    ('turing', 9216, 'residual', 20, 576, 3657),
)
# Fixed (search width, top-10 hits) at the previously measured common recall targets.
REFERENCES = {
    ('sift', 5632): {'faiss': (55, 3687), 'sq8': (68, 3699)},
    ('sift', 6656): {'faiss': (63, 3690), 'sq8': (72, 3697)},
    ('deep', 5632): {'faiss': (59, 3689), 'sq8': (88, 3691)},
    ('deep', 6656): {'faiss': (73, 3687), 'sq8': (112, 3697)},
    ('turing', 9216): {'faiss': (512, 3649)},
}
SEEDS = (17, 29, 43)
BACKENDS = ('row', 'rvv', 'ime')
PAIRS = (('row', 'rvv'), ('rvv', 'ime'), ('row', 'ime'))


def require(valid, *context):
    if not valid:
        raise RuntimeError(str(context))


def digest(mapping):
    # Match the archived external/audit.py digests for per-query comparisons.
    return hashlib.sha256(repr(sorted(mapping.items())).encode()).hexdigest()


def save_csv(name, records):
    path = OUT / name
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def freeze_inputs(controls):
    inputs = set()
    for ds, start, encoding, *_ in POINTS:
        assets = EXTERNAL / f'{ds}-{start}'
        replay = controls.replay / 'inputs' / ds
        inputs.update([replay / 'graph.faiss', replay / 'query.fvecs', assets / 'graph.faiss',
                       assets / 'truth.ids', assets / 'order.bin', assets / f'{encoding}.rows'])
        if 'sq8' in REFERENCES[ds,start]:
            inputs.add(assets / 'sq8.faiss')
        if encoding == 'residual':
            inputs.add(assets / 'rows')
    stats = {}
    for path in sorted(inputs):
        stat = path.stat()
        require(stat.st_size > 0, path)
        stats[str(path)] = [str(path.resolve()), stat.st_size, stat.st_mtime_ns]
    tools = [EXTERNAL / filename for filename in ('probe', 'standard', 'controls.py', 'assets.py', 'run.py', 'budget_probe.py')]
    tools += [Path(__file__).resolve(), controls.root / 'build/ai_exec']
    checksums = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tools}
    config = dict(references=[(ds, start, refs) for (ds, start), refs in REFERENCES.items()], points=POINTS, seeds=SEEDS, layouts=BACKENDS, order='rotate left by round, starting at zero',
                  queries_per_block=384, cpu=8, files=stats, sha256=checksums)
    path = OUT / 'design.json'
    text = json.dumps(config, indent=2, sort_keys=True) + '\n'
    if path.exists():
        require(path.read_text() == text, 'inputs or design changed since previous run', path)
    else:
        temp = path.with_suffix('.tmp')
        temp.write_text(text)
        temp.replace(path)


def read_process(path, point, backend, cap, trial, position):
    ds, start, encoding, rerank, ef, expected_hits = point
    queries = range(start + 128, start + 512)
    batches, latency, answers, traces, local = {}, {}, {}, {}, {}
    meta = None
    done = False
    matrix_rows = 0
    with path.open(newline='') as stream:
        for kind, *values in csv.reader(stream):
            require(not done, path, 'records after done')
            numbers = list(map(int, values))
            if kind == 'meta':
                require(meta is None and len(numbers) == 6, path, 'meta')
                meta = numbers
                continue
            width, *fields = numbers
            require(width == ef, path, 'width')
            if kind == 'batch':
                repeat, ns, rss = fields
                require(repeat not in batches and ns > 0 and rss > 0, path, 'batch')
                batches[repeat] = ns, rss
            elif kind == 'lat':
                repeat, q, ns, answer, hits = fields
                require(q in queries and repeat in range(3) and (repeat, q) not in latency,
                        path, 'unexpected timing', repeat, q)
                require(ns > 0 and 0 <= hits <= 10 and answers.setdefault(q, (answer, hits)) == (answer, hits),
                        path, 'answer mismatch', q)
                latency[repeat, q] = ns
            elif kind == 'trace':
                q, key, total, served, rows, seen, kept, before, lost, gained, ndis = fields
                require(q in queries and q not in traces and 0 <= served <= total and rows >= 0,
                        path, 'trace', q)
                require(0 <= before <= kept <= seen <= 10 and before - lost + gained == answers[q][1] <= kept,
                        path, 'inconsistent hits', q)
                traces[q] = key, total, ndis
                local[q] = served
                matrix_rows += rows
            elif kind == 'done':
                done = True
            else:
                raise ValueError((path, kind))
    reference = backend in ('faiss', 'sq8')
    require(done and meta and set(batches) == {0, 1, 2} and len(latency) == 1152
            and len(traces) == (0 if reference else 384),
            path, 'incomplete timing or traces')
    base, size, copies, members, peak, load_ns = meta
    hits = sum(v[1] for v in answers.values())
    require(hits == expected_hits and 0 <= base <= size <= cap and size > 0, path, 'Table 4 hits or cap', hits, size, cap)
    if reference:
        require(base == copies == members == 0 and (size == cap if backend == 'faiss' else size < cap), path)
    elif backend == 'row':
        require(base > 0, path)
        require(base == size and copies == members == sum(local.values()) == 0, path, 'unexpected replicas')
    else:
        require(size > base and copies > 0 and sum(local.values()) > 0, path, 'no replicas')
    require((matrix_rows > 0) == (backend == 'ime'), path, 'matrix execution')
    times = sorted(median(latency[r, q] for r in range(3)) for q in queries)
    return dict(dataset=ds, first=queries.start, last=queries.stop - 1, encoding=encoding, rerank=rerank,
                ef=ef, trial=trial, seed=SEEDS[trial-1], position=position, backend=backend,
                qps=384e9 / median(t for t, _ in batches.values()), p95_us=times[364] / 1000,
                recall_pct=hits * 100 / 3840, hits=hits, cap_bytes=cap, base_bytes=base, index_bytes=size,
                rss_kib=median(rss for _, rss in batches.values()), peak_kib=peak, load_s=load_ns / 1e9,
                packed_nodes=copies, membership=members, served=sum(local.values()),
                eligible=sum(v[1] for v in traces.values()), matrix_rows=matrix_rows,
                answer_digest=digest(answers), trace_digest=digest(traces), local_digest=digest(local),
                raw=path.name, raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def compare(group, previous):
    row, rvv, ime = [group[backend] for backend in BACKENDS]
    for key in ('base_bytes', 'hits', 'trace_digest', 'answer_digest', 'eligible'):
        require(row[key] == rvv[key] == ime[key], row['raw'], 'path or answer mismatch', key)
    for key in ('index_bytes', 'packed_nodes', 'membership', 'local_digest'):
        require(rvv[key] == ime[key], row['raw'], 'replica mismatch', key)
    for backend, current in group.items():
        original = previous.setdefault((current['dataset'], current['first'], backend), current)
        for key in ('answer_digest', 'trace_digest', 'local_digest', 'membership', 'index_bytes', 'matrix_rows'):
            require(current[key] == original[key], current['raw'], 'different repeated workload', key)
    comparisons = PAIRS + (('faiss', 'row'), ('faiss','ime'))
    if 'sq8' in group:
        comparisons += (('sq8','row'),('sq8','ime'))
    for ref, variant in comparisons:
        before, after = group[ref], group[variant]
        pair = {k: row[k] for k in ('dataset', 'first', 'last', 'ef', 'cap_bytes', 'hits', 'recall_pct')}
        pair.update(baseline=ref, variant=variant, trial=row['trial'], seed=row['seed'],
                    qps_gain_pct=100 * (after['qps'] / before['qps'] - 1),
                    p95_drop_pct=100 * (1 - after['p95_us'] / before['p95_us']),
                    trace_equal=1 if ref in BACKENDS else '', answers_equal=int(before['answer_digest']==after['answer_digest']),
                    baseline_ef=before['ef'], variant_ef=after['ef'], baseline_recall_pct=before['recall_pct'],
                    variant_recall_pct=after['recall_pct'], replicas_matched=int(ref == 'rvv'))
        for metric in ('qps', 'p95_us', 'index_bytes', 'rss_kib', 'packed_nodes', 'served', 'eligible'):
            pair['baseline_' + metric] = before[metric]
            pair['variant_' + metric] = after[metric]
        yield pair


def summarize(pairs):
    groups = {}
    for pair in pairs:
        key = tuple(pair[k] for k in ('dataset', 'first', 'baseline', 'variant'))
        groups.setdefault(key, []).append(pair)
    for group in groups.values():
        summary = {k: v for k, v in group[0].items() if k not in ('trial', 'seed')}
        summary['rounds'] = len(group)
        for name in summary:
            if name.startswith(('baseline_', 'variant_')):
                summary[name] = median(r[name] for r in group)
        for metric, prefix in [('qps_gain_pct', 'qps'), ('p95_drop_pct', 'p95')]:
            values = [r[metric] for r in group]
            summary[metric] = median(values)
            summary['min_' + metric] = min(values)
            summary['max_' + metric] = max(values)
            summary[prefix + '_wins'] = sum(value > 0 for value in values)
        yield summary


def main():
    require(platform.machine() == 'riscv64' and 'SpacemiT K3' in Path('/proc/device-tree/model').read_text(),
            'Only run on the original K3')
    require(__debug__, 'controls.measure requires assertions')
    import fcntl
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(EXTERNAL))
    import controls
    require(controls.work == EXTERNAL, 'unexpected external driver', controls.work)
    print('Waiting for CPU 8', flush=True)
    with (controls.study / 'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        controls.output = OUT / 'raw'
        controls.output.mkdir(parents=True, exist_ok=True)
        controls.external.out = controls.output
        freeze_inputs(controls)
        complete = OUT / 'COMPLETE'
        rechecking = complete.exists()
        records, pairs, previous = [], [], {}
        for offset, seed in enumerate(SEEDS):
            order = BACKENDS[offset:] + BACKENDS[:offset]
            for point in POINTS:
                ds, start, encoding, rr, ef, _ = point
                cap = (controls.replay / 'inputs' / ds / 'graph.faiss').stat().st_size
                group = {}
                refs = REFERENCES[ds,start]
                schedule = list(order)
                schedule.insert((0, 3, 1)[offset], 'faiss')
                if 'sq8' in refs:
                    schedule.insert((4, 0, 3)[offset], 'sq8')
                for pos, backend in enumerate(schedule, 1):
                    if backend in refs:
                        ref_width, expected_hits = refs[backend]
                        job = (ds, start, backend, 0, 0, seed, [ref_width])
                        protocol = (ds, start, backend, 0, ref_width, expected_hits)
                    else:
                        job = (ds, start, encoding + backend, 1, rr, seed, [ef])
                        protocol = point
                    path = controls.output / ('-'.join(map(str, job[:6])) + '.csv')
                    require(not rechecking or path.is_file(), 'completed archive missing a run', path)
                    if backend in refs:
                        controls.external.run(*job)
                    else:
                        controls.measure(job)
                    group[backend] = read_process(path, protocol, backend, cap, offset + 1, pos)
                pairs.extend(compare(group, previous))
                records.extend(group.values())
                if not rechecking or len(records) == 72:
                    save_csv('runs.csv', records)
                    save_csv('pairs.csv', pairs)
                    save_csv('summary.csv', list(summarize(pairs)))
                print(f'Validated {len(records)}/72 processes: {ds} {start+128} seed {seed}', flush=True)
        if not rechecking:
            temp = complete.with_suffix('.tmp')
            temp.write_text('72 processes, 15 validated triples, 99 paired contrasts\n')
            temp.replace(complete)
        print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()