"""K3 only. Hold the packed-node set fixed, then reallocate the freed bytes."""
import fcntl
import json
from pathlib import Path
import subprocess
import time

from assets import root, study, work, replay
import run as external
from budget_probe import configured, sub

output = work / 'controls'


def build_equal():
    measure = Path('probe_measure.inc').read_text()
    measure = sub(measure, 'const size_t cap=fs::file_size(argv[3]);', '''
    const size_t saved = shifted ? 2*n*dim : 3*n*dim/2;
    require(shifted || refine, "expected byte or residual encoding");
    const size_t cap=fs::file_size(argv[3])-saved;''')
    Path('equal_measure.inc').write_text(measure)
    src = sub(Path('probe.cpp').read_text(), '"probe_measure.inc"', '"equal_measure.inc"')
    Path('equal.cpp').write_text(src)
    linker = Path('link_probe.py').read_text()
    for name in ['probe.cpp', 'probe.new', 'probe']:
        assert repr(name) in linker
        linker = linker.replace(repr(name), repr(name.replace('probe', 'equal')))
    Path('link_equal.py').write_text(linker)
    subprocess.run(['python3', 'link_equal.py'], check=True)


def prepare_turing():
    assets = work / 'turing-9216'
    graph = replay / 'inputs/turing/graph.faiss'
    for encoding, filename in [('order', 'order.bin'), ('residual', 'residual.rows')]:
        path = assets / filename
        if path.exists():
            continue
        tmp = path.with_suffix('.tmp')
        args = [root/'build/ai_exec', work/'encode', graph, assets/'rows', encoding, tmp]
        if encoding == 'order':
            args.append(assets/'train.csv')
        subprocess.run(args, env=configured, check=True)
        tmp.replace(path)


def plan():
    for seed in [17, 29]:
        for ds in ['deep', 'sift']:
            for start in [5632, 6656]:
                target = {('deep',5632):60, ('deep',6656):76, ('sift',5632):56, ('sift',6656):64}[ds,start]
                controls = ['holdime', 'baservv']
                if seed == 29:
                    controls.reverse()
                for label in controls:
                    rr = 0 if label == 'holdime' and ds == 'sift' else 20
                    yield ds, start, label, 1, rr, seed, [target]
                # The original SQ8 sweep only covered A. Fill its gap around 96% and add B.
                if ds == 'sift':
                    widths = [68,72,76] if start==5632 else [64,72,80,88,96]
                else:
                    widths = [84,88,92] if start==5632 else [80,88,96,104,112,128]
                yield ds, start, 'sq8', 0, 0, seed, widths if seed==17 else widths[::-1]
    for seed in [17, 29]:
        variants = ['baseime', 'residualime', 'residualrvv']
        widths = [512,576]
        if seed == 29:
            variants.reverse()
            widths.reverse()
        for label in variants:
            yield 'turing', 9216, label, 1, 20, seed, widths


def measure(job):
    ds, start, label, limit, rr, seed, widths = job
    if label == 'sq8':
        external.out = output
        external.run(*job)
        return
    path = output / ('-'.join(map(str, job[:6])) + '.csv')
    if path.exists():
        assert [int(line.split(',')[1]) for line in path.read_text().splitlines() if line.startswith('done,')] == widths
        return
    hold = label == 'holdime'
    driver = 'equal' if hold else 'probe'
    encoding = ('shift' if ds=='sift' else 'residual') if hold else label[:-3]
    env = dict(configured, ENCODING=encoding, LABEL=label[-3:], SLAB=str(limit))
    inputs = replay / 'inputs' / ds
    method = 'rvv_row_inline' + (f'@{rr}' if rr else '')
    args = [root/'build/ai_exec', work/driver, 'serve', external.settings[ds][0], inputs/'graph.faiss',
            inputs/'query.fvecs', work/f'{ds}-{start}', start, method, seed, 'measure', *widths]
    tmp = path.with_suffix('.part')
    with tmp.open('w') as out, path.with_suffix('.err').open('w') as err:
        subprocess.run(list(map(str,args)), stdout=out, stderr=err, check=True, env=env)
    lines = tmp.read_text().splitlines()
    assert [int(s.split(',')[1]) for s in lines if s.startswith('done,')] == widths
    assert sum(s.startswith('trace,') for s in lines)==384*len(widths)
    tmp.replace(path)
    print(time.ctime(), path.name, lines[0], flush=True)


if __name__ == '__main__':
    jobs = list(plan())
    output.mkdir(exist_ok=True)
    (work/'controls.json').write_text(json.dumps(jobs,indent=2))
    with (study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build_equal()
        prepare_turing()
        for job in jobs:
            measure(job)
    print('COMPLETE', flush=True)
