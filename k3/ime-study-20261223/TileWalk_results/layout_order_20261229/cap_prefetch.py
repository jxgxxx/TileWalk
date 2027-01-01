"""K3 CPU 8. Run `python3 -B cap_prefetch.py` beside equal_cap.py after equal_cap.

Two sweeps reverse both backend and prefetch order. Each process measures both
settings against one loaded index. Each setting starts with a fresh query RNG,
32 warm-ups, three throughput and latency batches, and a separate trace pass.
"""
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import equal_cap as cap
from equal_cap import require

ORIGINAL = cap.OUT
OUT = ORIGINAL.parent / 'cap_prefetch'
BUILD = OUT / 'build'
RAW = OUT / 'raw'
BINARY = BUILD / 'probe'
SEEDS = cap.SEEDS[:2]
FLAGS = ('01', '10')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def replace_one(text, anchor, value):
    require(text.count(anchor) == 1, 'probe source changed', anchor)
    return text.replace(anchor, value)


def patch_scorer(text):
    field = '    std::vector<uint64_t> inline_data;'
    text = replace_one(text, field, field + '\n    bool prefetch_rows = false;')
    anchor = '            rvv_scores(query.row(0), rows.data(), count, base.dimension, dot.data(), true);'
    # Packed RVV and IME hits return before this point. Only scattered eligible rows remain.
    return replace_one(text, anchor, r'''            if (prefetch_rows) {
                for (size_t i = 0; i < count; ++i) {
                    const int8_t* row = rows[i];
                    asm volatile("prefetch.r 0(%0)\n\t"
                                 "prefetch.r 64(%0)\n\t"
                                 "prefetch.r 0(%1)"
                                 :: "r"(row), "r"(row + base.dimension));
                }
            }
''' + anchor)


def patch_measure(text):
    anchor = 'for (int i=10; i<argc; ++i) {'
    return replace_one(text, anchor, r'''const char* flags=std::getenv("ROW_PREFETCH");
require(argc==12 && flags && (std::string_view(flags)=="01" || std::string_view(flags)=="10") &&
        std::string_view(argv[10])==argv[11] && custom && method=="rvv_row_inline" &&
        (dim==96 || dim==128) && (label=="row" || label=="rvv" || label=="ime"), "prefetch protocol");
for (int i=10; i<argc; ++i) {
    scorer.prefetch_rows=(flags[i-10]=='1');
    std::cout << "prefetch," << int(scorer.prefetch_rows) << std::endl;''')


def patch_linker(text):
    # assets.py enters external/. Use its existing queue.o, and redirect source and output.
    guard = "if not Path('queue.o').exists():"
    require(text.count(guard) == text.count('objects=') == 1, 'unexpected linker')
    text = text.split(guard)[0] + 'objects=' + text.split('objects=')[1]
    text = replace_one(text, "Path('probe.new').replace('probe')", '')
    text = replace_one(text, "'-march=rv64gcv_zvfhmin'", "'-iquote',str(work),'-march=rv64gcv_zvfhmin_zicbop'")
    for name in ('probe.cpp', 'probe.new'):
        text = replace_one(text, repr(name), repr(str(BUILD / name)))
    return text


def build(controls):
    require((ORIGINAL / 'COMPLETE').is_file(), 'equal_cap must finish first')
    prior = json.loads((ORIGINAL / 'design.json').read_text())
    for file, expected in prior['files'].items():
        path = Path(file)
        stat = path.stat()
        require([str(path.resolve()), stat.st_size, stat.st_mtime_ns] == expected, 'input changed', path)
    for file, expected in prior['sha256'].items():
        require(sha(Path(file)) == expected, 'equal_cap driver changed', file)
    src = cap.EXTERNAL
    scripts = {'probe.cpp': (src / 'probe.cpp').read_text(),
               'probe.inc': patch_scorer((src / 'probe.inc').read_text()),
               'probe_measure.inc': patch_measure((src / 'probe_measure.inc').read_text()),
               'link.py': patch_linker((src / 'link_probe.py').read_text())}
    files = [src / name for name in ('probe.cpp', 'probe.inc', 'probe_measure.inc', 'link_probe.py',
                                    'timing.inc', 'queue.o', 'residual.inc', 'options.h', 'replay_prepare.cpp')]
    files += [controls.study / 'supplement-20261216/supplement_assets.inc']
    files += [controls.replay / 'build2' / (name + '.o') for name in
              ('compact_ime', 'replay_scalar', 'ime_kernel', 'MinimaxHeap.novec')]
    files += [Path(__file__).resolve(), ORIGINAL / 'design.json', ORIGINAL / 'runs.csv', src.parent / 'native.o',
              Path('/opt/faiss/build-rvv/faiss/libfaiss.a')]
    design = dict(seeds=SEEDS, prefetch_order=FLAGS, backends=[cap.BACKENDS, cap.BACKENDS[::-1]],
                  points=cap.POINTS, cpu=8, offsets=[0, 64, 'dimension'], sha256={str(p): sha(p) for p in files})
    manifest = OUT / 'design.json'
    BUILD.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        require(saved.pop('binary_sha256') == sha(BINARY) and saved == json.loads(json.dumps(design)),
                'binary or design changed')
        for name, text in scripts.items():
            require((BUILD / name).read_text() == text, 'patched source changed', name)
        return
    for name, text in scripts.items():
        (BUILD / name).write_text(text)
    with (BUILD / 'compile.log').open('w') as log:
        subprocess.run([sys.executable, '-B', BUILD / 'link.py'], cwd=src, env=dict(os.environ, PYTHONPATH=str(src)),
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    (BUILD / 'probe.new').replace(BINARY)
    design['binary_sha256'] = sha(BINARY)
    temp = manifest.with_suffix('.tmp')
    temp.write_text(json.dumps(design, indent=2, sort_keys=True) + '\n')
    temp.replace(manifest)


def identities(path):
    # Preserve every trace column and all three answers per query, dropping only time.
    with path.open(newline='') as stream:
        for row in csv.reader(stream):
            if row[0] == 'trace':
                yield row
            elif row[0] == 'lat':
                yield row[:4] + row[5:]


def validate(path, original, point, backend, limit, trial, position):
    record = cap.read_process(path, point, backend, limit, trial, position)
    for key in ('dataset', 'first', 'last', 'encoding', 'rerank', 'ef', 'seed', 'backend', 'hits', 'cap_bytes',
                'base_bytes', 'index_bytes', 'packed_nodes', 'membership', 'served', 'eligible', 'matrix_rows',
                'answer_digest', 'trace_digest', 'local_digest'):
        require(str(record[key]) == original[key], 'equal_cap mismatch', path, key)
    prior = ORIGINAL / 'raw' / original['raw']
    require(sha(prior) == original['raw_sha256'], 'original raw changed', prior)
    for actual, expected in zip(identities(path), identities(prior), strict=True):
        require(actual == expected, 'query mismatch', path, actual, expected)
    return record


def measure(controls, point, backend, trial, offset, original):
    ds, start, encoding, rr, ef, _ = point
    flags, seed = FLAGS[trial - 1], SEEDS[trial - 1]
    inputs = controls.replay / 'inputs' / ds
    limit = (inputs / 'graph.faiss').stat().st_size
    stem = f'{ds}-{start}-{backend}-{seed}'
    archive = RAW / (stem + '.out')
    pending = archive.with_suffix('.part')
    if not archive.exists():
        require(not (OUT / 'COMPLETE').exists(), 'missing completed pair', archive)
        method = 'rvv_row_inline' + (f'@{rr}' if rr else '')
        args = [controls.root / 'build/ai_exec', BINARY, 'serve', controls.external.settings[ds][0],
                inputs / 'graph.faiss', inputs / 'query.fvecs', cap.EXTERNAL / f'{ds}-{start}', start,
                method, seed, 'measure', ef, ef]
        env = dict(controls.configured, ENCODING=encoding, LABEL=backend, SLAB='1', ROW_PREFETCH=flags)
        with pending.open('w') as out, archive.with_suffix('.err').open('w') as err:
            subprocess.run(list(map(str, args)), env=env, stdout=out, stderr=err, check=True)
    source = archive if archive.exists() else pending
    blocks = source.read_text().split('prefetch,')
    require(len(blocks) == 3 and blocks[0].startswith('meta,') and blocks[0].count('\n') == 1, source)
    records = {}
    for i, flag in enumerate(flags):
        status, body = blocks[i + 1].split('\n', 1)
        require(status == flag, 'prefetch order mismatch', source)
        label = backend + ('_on' if flag == '1' else '_off')
        path = RAW / f'{stem}-{flag}.csv'
        temp = path.with_suffix('.tmp')
        temp.write_text(blocks[0] + body)
        record = validate(temp, original, point, backend, limit, trial, offset + i + 1)
        temp.replace(path)
        record.update(raw=path.name, prefetch=int(flag), variant=label, original=original['raw'])
        records[label] = record
    if source == pending:
        pending.replace(archive)
    return records


def contrasts(records):
    pairs = [(b + '_off', b + '_on') for b in cap.BACKENDS]
    pairs += [(a + tag, b + tag) for tag in ('_off', '_on') for a, b in cap.PAIRS]
    for baseline, variant in pairs:
        before, after = records[baseline], records[variant]
        for name in ('hits', 'base_bytes', 'eligible', 'trace_digest', 'answer_digest'):
            require(before[name] == after[name], 'traversal mismatch', baseline, variant, name)
        if before['backend'] == after['backend'] or before['backend'] != 'row':
            for name in ('index_bytes', 'packed_nodes', 'membership', 'local_digest'):
                require(before[name] == after[name], 'replica mismatch', baseline, variant, name)
        pair = {k: before[k] for k in ('dataset', 'first', 'last', 'ef', 'cap_bytes', 'hits', 'recall_pct', 'trial', 'seed')}
        pair.update(baseline=baseline, variant=variant, qps_gain_pct=100 * (after['qps'] / before['qps'] - 1),
                    p95_drop_pct=100 * (1 - after['p95_us'] / before['p95_us']))
        for metric in ('qps', 'p95_us', 'index_bytes', 'rss_kib', 'packed_nodes', 'served', 'eligible'):
            pair['baseline_' + metric] = before[metric]
            pair['variant_' + metric] = after[metric]
        yield pair


def main():
    require(platform.machine() == 'riscv64' and 'SpacemiT K3' in Path('/proc/device-tree/model').read_text(),
            'Only run on the original K3')
    import fcntl
    sys.path.insert(0, str(cap.EXTERNAL))
    import controls
    require(controls.work == cap.EXTERNAL, 'unexpected external driver')
    print('Waiting for CPU 8', flush=True)
    with (controls.study / 'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(controls)
        RAW.mkdir(exist_ok=True)
        with (ORIGINAL / 'runs.csv').open(newline='') as stream:
            references = {(r['dataset'], int(r['first']), r['backend'], int(r['seed'])): r for r in csv.DictReader(stream)}
        runs, pairs = [], []
        for trial, seed in enumerate(SEEDS, 1):
            order = cap.BACKENDS if trial == 1 else cap.BACKENDS[::-1]
            for point in cap.POINTS:
                ds, start = point[:2]
                group = {}
                for backend in order:
                    ref = references[ds, start + 128, backend, seed]
                    group.update(measure(controls, point, backend, trial, len(group), ref))
                    print(f'Validated {len(runs)+len(group)}/60: {ds} {start+128} {backend} {seed}', flush=True)
                pairs.extend(contrasts(group))
                runs.extend(group.values())
                cap.save_csv(OUT / 'runs.csv', runs)
                cap.save_csv(OUT / 'pairs.csv', pairs)
                cap.save_csv(OUT / 'summary.csv', list(cap.summarize(pairs)))
        require(len(runs) == 60 and len(pairs) == 90, 'incomplete schedule')
        temp = OUT / 'COMPLETE.tmp'
        temp.write_text('30 paired processes, 60 validated measurements, 90 paired contrasts\n')
        temp.replace(OUT / 'COMPLETE')
        print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()