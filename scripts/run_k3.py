"""Run the archived query sets in separate K3 processes, preserving the recorded order."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import subprocess
from statistics import median
from vectors import ROOT, SHAPES, check

SCHEDULE = {'sq8': 'final/sq8_fine_runs.csv', 'table2': 'layouts/final_triplet/runs.csv', 'table4': 'final/table4_runs.csv',
            'table5': 'training/W2_runs.csv', 'scan': 'layouts/final_width/scan.csv',
            'workers': 'final/workers_runs.csv', 'gist': 'final/high_runs.csv'}
EF = {'sift': 64, 'deep': 80, 'turing': 640, 'gist': 640}
BIN = ROOT / 'build'


def run(program, args, output, **options):
    if output.is_file():
        return
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', FAISS_SIMD_LEVEL='RISCV_RVV')
    for flag in ('FUSE', 'NATIVE32', 'PAIR_FILE', 'MASK_FILE', 'RANK', 'SLAB', 'ROW_BFS', 'ROW_PREFETCH', 'ENCODING', 'LABEL'):
        env.pop(flag, None)
    env.update(options)
    cmd = [BIN / 'k3_worker', BIN / program, *args]
    print(' '.join(map(str, cmd)), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix('.partial')
    with temp.open('wb') as f, output.with_suffix('.err').open('wb') as err:
        gate = b'G\n' if program in ('graphs', 'boundary') else None
        subprocess.run(list(map(str, cmd)), input=gate, env=env, stdout=f, stderr=err, check=True)
    temp.replace(output)


def prepare(ds, folder, graph):
    check(ds, 'query.fvecs', folder / 'query.fvecs')
    run('prepare', ['restore', graph, folder], folder / 'restore.log')
    index = folder / 'fp32.faiss'
    check(ds, 'graph.faiss', index)
    if ds == 'gist':
        return
    encoding = 'shift' if ds == 'sift' else 'residual'
    for name, target in [('order', 'order.bin'), (encoding, encoding + '.rows')]:
        args = [index, folder / 'rows', name, folder / target]
        if name == 'order':
            args.append(ROOT / 'inputs/training' / (ds + '.csv'))
        run('encode', args, folder / (name + '.log'))


def assets(ds, start, folder, graph, m=16):
    dest = folder / (str(start) if m == 16 else f'{start}-M{m}')
    dest.mkdir(exist_ok=True)
    truth = 'gist640.ids' if ds == 'gist' else f'{ds}-{start}.ids'
    files = {'graph.faiss': graph, 'truth.ids': ROOT / 'inputs/truth' / truth}
    if start in (3584, 8960):
        files['truth.ids'] = ROOT / 'k3/truth' / truth
    if start == 7680:
        files['truth.ids'] = ROOT / 'records/ime-study-20261223/unified' / f'{ds}-7680/truth.ids'
    for name in ['rows', 'rerank.fp16', 'order.bin', 'shift.rows', 'residual.rows', 'sq8.faiss']:
        if (folder / name).exists():
            files[name] = folder / name
    if ds != 'gist':
        files['train.csv'] = ROOT / 'inputs/training' / (ds + '.csv')
    if m != 16:
        files['train.csv'] = ROOT / 'records/ime-study-20261223/generalization' / f'{ds}-{m}/train.csv'
    for name, target in files.items():
        current = dest / name
        if not current.exists():
            current.symlink_to(target.resolve(strict=True))
        if not current.samefile(target):
            raise ValueError(f'Unexpected input {current}')
    return dest


def check_answers(file, row, triplet):
    shift = 0 if triplet else 1
    with file.open() as stream:
        records = list(csv.reader(stream))
    batch = [int(r[2 + shift]) for r in records if r[0] == 'batch']
    hits = [int(r[5 + shift]) for r in records if r[0] == 'lat' and r[1 + shift] == '0']
    expected = float(row['recall_at_10_pct' if triplet else 'recall_pct'])
    if len(batch) != 3 or len(hits) != 384 or abs(sum(hits) / 38.4 - expected) > 1e-6:
        raise ValueError(f'Unexpected recall or missing measurements: {file}')
    print(f'{file.name}  Recall@10 {expected:.4f}%  {384e9 / median(batch):.2f} QPS', flush=True)


def replay(ds, experiment, folder, graph, limit):
    with (ROOT / 'measurements' / SCHEDULE[experiment]).open(encoding='utf-8-sig') as stream:
        rows = [r for r in csv.DictReader(stream) if r['dataset'] == ('GIST1M' if ds == 'gist' else ds)]
    if not rows:
        raise ValueError(f'{experiment} has no measurements for {ds}')
    if experiment == 'workers':
        rows = [r for r in rows if r['workers'] == '1']  # One invocation emits 1, 2 and 4 workers.
    dest = folder / experiment
    dest.mkdir(exist_ok=True)
    os.chdir(dest)
    dim = SHAPES[ds][1]
    if experiment == 'sq8':
        run('sq8', [folder / 'fp32.faiss', folder / 'sq8.faiss'], folder / 'sq8.log')
    for row in rows[:limit]:
        start = int(row['first']) - 128
        path = assets(ds, start, folder, graph)
        index = path / 'graph.faiss' if experiment == 'table2' else folder / 'fp32.faiss'
        args = ['serve', dim, index, folder / 'query.fvecs', path, start]
        seed = row['seed']
        if experiment == 'table2':
            plan = Path('plan')
            plan.mkdir(exist_ok=True)
            tag = row['layout']
            key = f'{ds}-16-4-{tag}'
            widths = plan / (key + '.widths')
            if not widths.exists():
                widths.symlink_to((ROOT / 'inputs' / widths).resolve(strict=True))
            args.extend(['rvv_row_inline@20', seed, 'measure', EF[ds], ds + '-16'])
            options = dict(SLAB='4', ROW_PREFETCH='1')
            if not (plan / (key + '.payload')).exists():
                run('bench', args + ['build', tag], plan / (key + '.log'), **options)
            run('bench', args + ['time', tag], Path(row['raw']), **options)
        elif experiment in ('gist', 'workers'):
            tag = {'One': 'one', 'RVV': 'rvv', 'IME': 'exact'}[row['backend']]
            budget = '1' if ds == 'gist' else ('0' if row['budget'] == 'Full' else '4')
            if ds == 'gist':
                run('gist', args[:-1] + [0, 'rvv_row_inline@20', 17, 'train', 640], path / 'train.csv', SLAB='1')
            args.extend(['rvv_row_inline@20', seed, 'measure', EF[ds], tag, 1 if ds == 'gist' else 4])
            run('gist' if ds == 'gist' else 'multi', args, Path(f'{budget}-{tag}-{seed}.csv'), SLAB=budget)
            continue
        else:
            label = (row.get('backend') or row['path']).lower().replace('one', 'row')
            method = 'rvv_row_inline' + ('@20' if row['rerank'] == '20' else '')
            if label in ('faiss', 'sq8'):
                method = 'faiss_fp32' if label == 'faiss' else 'faiss_sq8'
                run('standard', args + [method, seed, 'measure', row['ef']],
                    Path(row['raw']), LABEL=label, SLAB='0', OMP_DYNAMIC='FALSE', OMP_THREAD_LIMIT='1')
            else:
                run('probe', args + [method, seed, 'measure', row['ef']], Path(row['raw']),
                    LABEL=label, SLAB='1', FAISS_TENTHS='10', ENCODING=row['encoding'])
        check_answers(Path(row['raw']), row, experiment == 'table2')


def controls(ds, experiment, folder, limit):
    if ds == 'gist' or (experiment == 'graphs' and ds == 'turing'):
        raise ValueError(f'{experiment} is unavailable for {ds}')
    source = 'graphs' if experiment == 'graphs' else 'unified'
    with (ROOT / 'measurements' / source / 'runs.csv').open(encoding='utf-8-sig') as stream:
        rows = [r for r in csv.DictReader(stream) if (r.get('ds') or r.get('dataset')) == ds]
    if experiment == 'graphs':
        jobs = list(dict.fromkeys((int(r['M']), r['budget'], r['ef']) for r in rows))
        for m, budget, ef in jobs[:limit]:
            start = 9216 if ds == 'turing' else 5632
            graph = ROOT / 'graphs' / f'{ds}-{m}/graph.faiss'
            path = assets(ds, start, folder, graph, m)
            args = ['serve', SHAPES[ds][1], graph, folder / 'query.fvecs', path, start,
                    'rvv_row_inline@20', 17, 'measure', ef]
            run('graphs', args, path / f'budget{budget}.csv', SLAB=budget)
            if m == 8 and budget == '4':
                run('boundary', args, path / 'boundary.csv', SLAB=budget)
    else:
        jobs = {}
        for row in rows:
            if row['method'] not in ('round', 'exact', 'same', 'rvv'):
                continue
            key = (int(row['first']) - 128, row['budget'], row['method'], row['seed'])
            jobs[key] = max(jobs.get(key, 0), int(row['workers']))
        for (start, budget, method, seed), workers in list(jobs.items())[:limit]:
            graph = ROOT / 'graphs' / f'{ds}-16/graph.faiss'
            path = assets(ds, start, folder, graph)
            args = ['serve', SHAPES[ds][1], graph, folder / 'query.fvecs', path, start,
                    'rvv_row_inline@20', seed, 'measure', EF[ds], method, workers]
            run('unified', args, folder / 'unified' / f'{start}-{budget}-{method}-{seed}.csv', SLAB=budget)


def fixed(ds, experiment, folder, graph, limit):
    if ds == 'gist' or (experiment == 'online' and ds != 'sift') or (experiment == 'fixed32' and ds == 'turing'):
        raise ValueError(f'{experiment} is unavailable for {ds}')
    dim = SHAPES[ds][1]
    shared = folder / 'fixed-assets'
    shared.mkdir(exist_ok=True)
    index = folder / 'fp32.faiss'
    query = folder / 'query.fvecs'
    if experiment != 'online':
        run('strong', ['prepare-supplement', dim, index, query, shared, 3072, 'large'], shared / 'build.log')
        metadata = shared / 'pair.metadata'
        if not metadata.exists():
            temporary = metadata.with_suffix('.partial')
            with (folder / 'rows').open('rb') as src, temporary.open('wb') as dst:
                while row := src.read(dim + 16):
                    dst.write(row[-16:])
            temporary.replace(metadata)
    if experiment == 'online':
        jobs = [(8960, method, seed, [128], {}) for seed in (1, 2, 3)
                for method in ('rvv_row_inline', 'ime_row_inline')]
        program = 'online'
    elif experiment == 'metadata':
        start, widths = {'sift': (3584, [40, 144]), 'deep': (3072, [44, 104]),
                         'turing': (9216, [768])}[ds]
        jobs = [(start, method, seed, widths, {}) for seed in (1, 2, 3)
                for method in ('ime_tile_same_stride', 'ime_full_tile_inline')]
        program = 'large' if ds == 'turing' else 'metadata'
    else:
        jobs = []
        program = 'strong'
        with (ROOT / 'measurements/layouts/strong32/runs.csv').open() as source:
            for row in csv.DictReader(source):
                if row['dataset'] != ds:
                    continue
                label = row['variant']
                method = {'fullrvv': 'rvv_neighborhood_inline@20', 'fullime': 'ime_full_tile_inline@20'}.get(label, 'rvv_row_inline@20')
                flags = {'FAISS_SIMD_LEVEL': 'RISCV_RVV'}
                if 'prefetch' in label:
                    flags['ROW_PREFETCH'] = '1'
                if 'bfs' in label:
                    flags['ROW_BFS'] = '1'
                jobs.append((int(row['first']) - 128, method, row['seed'], [1000 + int(row['ef'])], flags))
    for start, method, seed, widths, flags in jobs[:limit]:
        dest = assets(ds, start, folder, graph)
        if experiment != 'online':
            for name in ('pair.metadata', 'full.tiles', 'neighborhood.rows'):
                if not (dest / name).exists():
                    (dest / name).symlink_to((shared / name).resolve(strict=True))
        filename = f'{start}-{method}-{seed}-' + '-'.join(sorted(flags)) + '.csv'
        run(program, ['serve', dim, index, query, dest, start, method, seed, 'measure', *widths],
            folder / experiment / filename, **flags)


def policies(ds, folder, graph, limit):
    if ds == 'gist':
        raise ValueError('Use the gist schedule for GIST1M')
    study = ROOT / 'records/ime-study-20261223/TileWalk_results'
    with (ROOT / 'measurements/layouts/runs.csv').open() as source:
        rows = [r for r in csv.DictReader(source) if r['dataset'] == ds]
    dest = folder / 'policies'
    dest.mkdir(exist_ok=True)
    os.chdir(dest)
    Path('plan').mkdir(exist_ok=True)
    for row in rows[:limit]:
        tag = row['variant']
        key = f'{ds}-16-4-{tag}'
        widths = Path('plan') / (key + '.widths')
        if not widths.exists():
            src = ROOT / 'inputs/plan' if tag.endswith('d') else study / 'plan'
            widths.symlink_to((src / widths.name).resolve(strict=True))
        start = int(row['first']) - 128
        path = assets(ds, start, folder, graph)
        args = ['serve', SHAPES[ds][1], graph, folder / 'query.fvecs', path, start,
                'rvv_row_inline@20', row['seed'], 'measure', EF[ds], ds + '-16']
        run('policy', args + ['build', tag], Path('plan') / (key + '.log'), SLAB='4')
        run('policy', args + ['time', tag], Path(row['raw']), SLAB='4')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=SHAPES)
    parser.add_argument('experiment', choices=['prepare', 'graphs', 'unified', 'fixed32', 'metadata', 'online', 'policies', *SCHEDULE])
    parser.add_argument('--limit', type=int, help='Only the first N processes in the schedule')
    args = parser.parse_args()
    if os.uname().machine != 'riscv64' or 'K3' not in Path('/proc/device-tree/model').read_text():
        raise SystemExit('Live measurements require a SpacemiT K3')
    ds = args.dataset
    folder = ROOT / 'work' / ds
    graph = ROOT / 'graphs' / (ds + '-16') / 'graph.faiss'
    with (ROOT / 'work/k3.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.experiment == 'prepare':
            prepare(ds, folder, graph)
        elif args.experiment in ('fixed32', 'metadata', 'online'):
            fixed(ds, args.experiment, folder, graph, args.limit)
        elif args.experiment == 'policies':
            policies(ds, folder, graph, args.limit)
        elif args.experiment in ('graphs', 'unified'):
            controls(ds, args.experiment, folder, args.limit)
        else:
            replay(ds, args.experiment, folder, graph, args.limit)


if __name__ == '__main__':
    main()
