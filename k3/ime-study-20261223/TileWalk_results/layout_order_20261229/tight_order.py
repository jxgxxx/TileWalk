"""K3-only 1.5F tie-order control. Reuse the prefetched budget_ladder probe.

The two orders can differ only when all training-positive neighborhoods fit.
The membership audit must establish this condition before running timings.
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
import budget_ladder as ladder
from equal_cap import require
from cap_prefetch import sha

MEMBERS = ladder.WORK / 'tight_members'
OUT = ladder.WORK / 'tight_order'
RAW = OUT / 'raw'
LABELS = ('row', 'rvv15', 'ime15', 'rvv15d', 'ime15d')
ORDERS = (LABELS, LABELS[::-1], ('ime15d', 'rvv15', 'row', 'ime15', 'rvv15d'))
PAIRS = (('row','rvv15'), ('row','ime15'), ('row','rvv15d'), ('row','ime15d'),
         ('rvv15','rvv15d'), ('ime15','ime15d'), ('rvv15d','ime15d'), ('rvv15','ime15'))


def timing(controls, point, tag, trial, position, ref, plan):
    ds, start, enc, rerank, ef, _ = point
    backend = tag[:3]
    seed = cap.SEEDS[trial-1]
    ratio = 10 if tag == 'row' else 15
    inputs = controls.replay / 'inputs' / ds
    fp32 = (inputs / 'graph.faiss').stat().st_size
    limit = fp32 * ratio // 10
    assets = (MEMBERS if tag.endswith('d') else cap.EXTERNAL) / f'{ds}-{start}'
    path = RAW / f'{ds}-{start}-{tag}-{seed}.csv'
    if not path.exists():
        require(not (OUT / 'COMPLETE').exists(), 'lost archived record', path)
        method = 'rvv_row_inline' + (f'@{rerank}' if rerank else '')
        args = [controls.root / 'build/ai_exec', ladder.PROBE, 'serve', controls.external.settings[ds][0],
                inputs / 'graph.faiss', inputs / 'query.fvecs', assets, start, method, seed, 'measure', ef]
        env = dict(controls.configured, ENCODING=enc, LABEL=backend, SLAB='1', FAISS_TENTHS=str(ratio))
        tmp = path.with_suffix('.part')
        with tmp.open('w') as out, path.with_suffix('.err').open('w') as err:
            subprocess.run(list(map(str, args)), env=env, stdout=out, stderr=err, check=True)
        tmp.replace(path)
    result = cap.read_process(path, point, backend, limit, trial, position)
    fields = ['base_bytes','trace_digest','answer_digest','eligible','hits','ef']
    if not tag.endswith('d'):
        fields.extend(['local_digest', 'index_bytes', 'membership', 'matrix_rows', 'served'])
    for k in fields:
        require(str(result[k]) == ref[k], 'work changed', path, k)
    if tag != 'row':
        layout = 'Cd' if tag.endswith('d') else 'C'
        expected = plan[ds,layout]
        require((result['packed_nodes'], result['index_bytes'], result['membership']) == expected, 'plan', path)
    result.update(variant=tag, faiss_bytes=fp32, coverage_pct=100*result['served']/result['eligible'])
    return result


def main():
    require(platform.machine() == 'riscv64' and 'SpacemiT K3' in Path('/proc/device-tree/model').read_text(), 'K3 only')
    import fcntl
    sys.path.insert(0, str(cap.EXTERNAL))
    import controls
    require(controls.work == cap.EXTERNAL and __debug__, 'original driver required')
    print('Waiting for CPU 8', flush=True)
    with (controls.study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require((ladder.OUT/'COMPLETE').is_file(), 'missing prior budget test')
        require(sha(ladder.PROBE) == (ladder.BUILD/'probe.sha256').read_text(), 'changed executable')
        plan = read_plan()
        points = [p for p in cap.POINTS if p[0] in ('sift', 'deep')]
        with (ladder.OUT/'runs.csv').open() as f:
            original = {(r['dataset'], int(r['first']), r['variant'], int(r['trial'])):r for r in csv.DictReader(f)}
        RAW.mkdir(parents=True, exist_ok=True)
        files = [Path(__file__).resolve(), ladder.PROBE, ladder.OUT/'runs.csv', ladder.WORK/'tight_members.py', MEMBERS/'summary.csv',
                 ladder.WORK/'equal_cap.py', ladder.WORK/'budget_ladder.py']
        for ds, start, encoding, *_ in points:
            original_assets = cap.EXTERNAL / f'{ds}-{start}'
            modified = MEMBERS / f'{ds}-{start}'
            for name in ('graph.faiss','truth.ids',encoding+'.rows') + (('rows',) if encoding=='residual' else ()):
                require((original_assets/name).samefile(modified/name), 'unexpected assets', ds, start, name)
            files.extend([original_assets/'order.bin', modified/'order.bin'])
        design = dict(orders=ORDERS, points=points, pairs=PAIRS, seeds=cap.SEEDS, cpu=8,
                      sha256={str(p):sha(p) for p in files})
        ladder.freeze(OUT/'design.json', json.dumps(design,sort_keys=True,indent=2).encode())
        runs, pairs = [], []
        for trial, order in enumerate(ORDERS, 1):
            for i, point in enumerate(points):
                ds,start = point[:2]
                group = {}
                for pos,tag in enumerate(order if i%2 == 0 else order[::-1],1):
                    ref = original[ds,start+128,tag.removesuffix('d'),trial]
                    group[tag] = timing(controls,point,tag,trial,pos,ref,plan)
                for suffix in ('','d'):
                    a,b = group['rvv15'+suffix],group['ime15'+suffix]
                    for k in ('index_bytes','membership','packed_nodes','local_digest','served'):
                        require(a[k]==b[k], 'unequal membership', ds, start, k)
                runs.extend(group.values())
                for left,right in PAIRS:
                    a,b = group[left],group[right]
                    result = dict(dataset=ds,first=start+128,trial=trial,seed=a['seed'],baseline=left,variant=right,
                                  qps_gain_pct=100*(b['qps']/a['qps']-1),p95_drop_pct=100*(1-b['p95_us']/a['p95_us']))
                    for key in ('qps','p95_us','index_bytes','coverage_pct','packed_nodes','recall_pct'):
                        result['baseline_'+key] = a[key]
                        result['variant_'+key] = b[key]
                    pairs.append(result)
                cap.save_csv(OUT/'runs.csv',runs)
                cap.save_csv(OUT/'pairs.csv',pairs)
                cap.save_csv(OUT/'summary.csv',list(cap.summarize(pairs)))
                print(time.ctime(),len(runs),'of 60',ds,start+128,{k:round(v['qps'],1) for k,v in group.items()},flush=True)
        require(len(runs)==60 and len(pairs)==96,'incomplete schedule')
        ladder.freeze(OUT/'COMPLETE',b'60 processes, 12 matched groups, 96 paired contrasts\n')
        print('COMPLETE',flush=True)


def read_plan():
    require((MEMBERS/'COMPLETE').is_file(), 'missing membership verification')
    with (MEMBERS/'summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 12, 'incomplete membership data')
    selected = {}
    for r in rows:
        if float(r['factor_F']) != 1.5:
            continue
        ds = r['dataset']
        if ds == 'turing':
            # Turing remains below threshold. One short, zero-weight list fills
            # the remaining space in each order. Its identity can differ.
            require(int(r['positive']) < int(r['all_positive']) and r['shared_members'] == r['positive']
                    and r['zero'] == r['unique_members'] == '1', 'unexpected Turing tail', r)
            continue
        require(r['same_members'] == '0' and r['positive'] == r['all_positive'], 'changed trial set')
        selected[ds,r['variant']] = int(r['packed_nodes']), int(r['index_bytes']), int(r['membership'])
    require(len(selected) == 4, 'incomplete trial plan')
    return selected


if __name__ == '__main__':
    main()
